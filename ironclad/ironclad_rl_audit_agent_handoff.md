# Ironclad RL Training Audit & Remediation Handoff

## Scope & Summary

This report audits the RL training pipelines in `ironclad/` from first principles, assuming environment plumbing and engine wiring are correct.

### Verified as Sound
Before making changes, note that the following components are implemented cleanly and should be preserved:
* **Legal-action KL masking** (`fork_update.py`, `analysis.py`): Indexing only legal `(cand_step, cand_slot)` entries avoids `0 * -inf` NaNs from padded logits.
* **RLOO formula** (`analysis.py:group_advantages`): The leave-one-out estimator $(r_i - \bar{r}) \cdot \frac{K}{K - 1}$ is algebraically exact.
* **Common random numbers** (`fork_rollouts.py:continuation`): Seeding exploratory continuations on `(floor, decision, visit)` without `side` properly reduces paired variance.

### Silent Failure Modes Identified
Four high-impact RL issues and three secondary improvements were identified. None of these raise exceptions or NaNs, but together they stall learning, bias updates, or pin the policy to the starting checkpoint.

---

## High-Priority Fixes

### 1. Confident-but-Wrong Vanishing Gradient & Clipping Trap

* **Location:** `fork_update.py` -> `pair_surrogate()`
* **Root Cause:**
  In `fork_rollouts.py`, `actions[0]` is always the greedy `best` action ($w_0 \ge 0.5$, frequently $0.95$ to $0.99$), and `actions[1]` is the forced alternative ($w_1 = 1 - w_0$). Let $\Delta = R_0 - R_1$ and $p = \text{softmax}(\text{new\_pair})$.
  * The unclipped objective simplifies to $(p_0 - w_0)\Delta$. Its gradient with respect to the logit gap $(z_0 - z_1)$ is:
    $$\frac{\partial}{\partial (z_0 - z_1)} (p_0 - w_0)\Delta = p_0(1 - p_0)\Delta$$
    When the policy is confident and wrong ($w_0 = 0.99, \Delta = -1$), the gradient is attenuated by $\approx 100\times$ relative to a $50/50$ decision.
  * Clipping exacerbates this: `probabilities.clamp(min=weights * (1 - clip), max=weights * (1 + clip))` caps $p_1$ at $w_1(1 + \epsilon)$. For $w_1 = 0.01$ and $\epsilon = 0.2$, the positive term $p_1 A_1$ saturates as soon as $p_1$ reaches $0.012$. Beyond that point, only $p_0 A_0$ provides gradient, which scales as $p_0(1 - p_0) w_1 \Delta \propto w_1^2 \approx 10^{-4}$.
* **Impact:** The policy can almost never unlearn high-confidence mistakes discovered by forks.
* **Actionable Fix:**
  Replace the linear-probability surrogate in `pair_surrogate()` with a log-probability / Bradley-Terry preference loss (or DPO-style objective). For example, using a DPO-style pairwise loss on the conditional pair logits:
  $$\mathcal{L}_{\text{pair}} = -|\Delta| \cdot \log \sigma\!\left(\beta \cdot \text{sign}(\Delta) \cdot \left[(z_0 - z_1) - (z_0^{\text{ref}} - z_1^{\text{ref}})\right]\right)$$
  Alternatively, a clipped log-ratio / policy-gradient formulation over the pair using $\log p_i$ instead of $p_i$ ensures the gradient on a low-probability winning alternative scales as $(1 - p_1) \approx 1$ rather than $p_1(1 - p_1)$.
* **Verification:**
  Unit-test `pair_surrogate()` with `old_pair = [4.6, 0.0]` ($w_0 \approx 0.99, w_1 \approx 0.01$) and `returns = [0.0, 1.0]` ($\Delta = -1$). Confirm that the gradient magnitude with respect to `new_pair` is $O(1)$ rather than $O(10^{-2})$ to $O(10^{-4})$, and remains non-vanishing across multiple optimizer steps until the preference flips.

---

### 2. Zero-Advantage Dilution & Anchor KL Pinning

* **Location:** `fork_update.py` -> `fork_fit()`, `train_forks.py` -> `init()`
* **Root Cause:**
  In `fork_fit()`, all verified forks—including the $70\%$ to $90\%$ where `outcomes[:, 0] == outcomes[:, 1]` ($\Delta = 0$)—are mixed into every minibatch:
  ```python
  obj = (
      -advantage.mean()
      + plan["behavior_kl_weight"] * behavior_kl.mean()
      + plan["anchor_kl_weight"] * anchor_kl.mean()
  )
  ```
  Uninformative forks contribute $0$ to `advantage.mean()`, diluting the policy gradient by the informative fraction $f_{\text{inf}}$, while still contributing full `anchor_kl` (`0.15`) and `behavior_kl` (`0.05`). Combined with the gradient attenuation in Issue 1, `anchor_kl` dominates after 1 to 2 rounds and actively pulls weights back to the starting checkpoint.
* **Impact:** Multi-round training stalls early and reverts learned improvements toward `parent`.
* **Actionable Fix:**
  1. Compute the policy-gradient term averaged only over informative groups ($\Delta \ne 0$) within the batch (guarding against empty informative subsets in a minibatch, or sampling minibatches stratified by informative/uninformative groups), **or** scale `-advantage.mean()` by $1 / f_{\text{inf}}$.
  2. Reduce `anchor_kl_weight` in `train_forks.py` (e.g., from `0.15` to `0.01`–`0.03`) so multi-round updates can accumulate while still preventing catastrophic drift.
* **Verification:**
  Log the separate scalar magnitudes of `-advantage.mean()`, `behavior_kl_weight * behavior_kl.mean()`, and `anchor_kl_weight * anchor_kl.mean()` per epoch. Confirm that the preference/advantage gradient norm is not overwhelmed by the anchor KL gradient norm in rounds 1 to 4.

---

### 3. Coupled Epoch Rollback Between `boss_potion` and `cand_mlp_m`

* **Location:** `fork_update.py` -> `fork_fit()`
* **Root Cause:**
  `boss_potion` is a newly initialized adapter trained at `potion_lr = 5e-4`, whereas `cand_mlp_m` is a pretrained head trained at `strategy_lr = 3e-5` ($16.7\times$ smaller). At the end of each epoch, `fork_fit()` checks:
  ```python
  max(by_family.values()) <= plan["max_family_kl"]
  ```
  If any single family exceeds `max_family_kl` (`0.035`), the rollback loop reverts **all** `trainable` parameters and breaks out of training for that round.
* **Impact:** A single aggressive update in the newly initialized `boss_potion` adapter can trip `max_family_kl` and silently abort and revert all `cand_mlp_m` updates for that epoch and all remaining epochs in the round.
* **Actionable Fix:**
  Decouple the optimization and KL acceptance gates for the two heads:
  * Maintain separate snapshots, KL checks (`strategy` families vs. `boss_potion` family), and early-stop flags for `cand_mlp_m` and `boss_potion`.
  * If `boss_potion` trips its KL gate, revert and freeze only `boss_potion` for the remainder of the round while allowing `cand_mlp_m` to accept its epoch and continue.
* **Verification:**
  Record `accepted_epochs_strategy` and `accepted_epochs_boss_potion` separately in the round JSON metadata.

---

### 4. Episode-Length Bias Breaking RLOO's Zero-Mean Baseline (Experiment 1)

* **Location:** `analysis.py` -> `training_set()`, `batch_loss()`
* **Root Cause:**
  In `training_set()`, each run's scalar RLOO advantage is tiled across every strategic decision in that run:
  ```python
  advantages.append(np.tile(credit, (len(action), 1)))
  ```
  `batch_loss()` then takes a uniform `.mean()` over decisions. Because winning runs in Slay the Spire last $\approx 55$ floors ($\approx 120$ strategic decisions) while Act 1 losses last $\approx 10$ floors ($\approx 20$ decisions), a group with $1$ win ($A = +1$, $120$ decisions) and $3$ losses ($A = -1/3$, $40$ decisions each) has a net decision-level advantage sum of $+120 - 40 = +80 \ne 0$.
* **Impact:** Longer trajectories receive $3\times$ to $6\times$ more total gradient weight than short losses, breaking RLOO's unbiased baseline property and systematically upweighting actions correlated with survival length regardless of win rate.
* **Actionable Fix:**
  Store a per-decision weight $w_t = \frac{1}{L_{\text{ep}}}$ (where $L_{\text{ep}} = \text{len(action)}$ for that episode) alongside each trajectory in `training_set()`, and compute a weighted mean of the surrogate loss in `batch_loss()`:
  $$\text{surrogate} = \frac{\sum_{t \in B} w_t \cdot \min(r_t A_t, \text{clip}(r_t) A_t)}{\sum_{t \in B} w_t}$$
* **Verification:**
  Check that within any complete seed group in `training_set()`, the weighted sum of advantages $\sum_{\text{ep} \in g} \sum_{t=1}^{L_{\text{ep}}} w_t A_{\text{ep}}$ equals $0$ (up to floating-point precision).

---

## Secondary Improvements & Sanity Checks

### 5. Fresh Adam Instantiation Every Round
* **Location:** `fork_update.py` -> `fork_fit()`
* **Issue:** `torch.optim.Adam` is re-instantiated from scratch each round and runs for only $\approx 16$ to $64$ minibatch steps, so Adam's first and second moment buffers (`m_t`, `v_t`) reset every round before stabilizing.
* **Recommendation:** Persist optimizer state across rounds (saving/loading it in a sidecar file or checkpoint dict, resetting only when a head's architecture changes) or use SGD with momentum / AdamW with proper state persistence.

### 6. Development Selection Excludes Round 0 (Baseline)
* **Location:** `train_forks.py` -> `run()`
* **Issue:**
  ```python
  selected = max(dev_scores, key=lambda n: (dev_scores[n], -n))
  ```
  `dev_scores` only contains scheduled trained rounds (`4, 8, 12, 16`). If all trained rounds underperform `parent` (`base_wins`) on the dev set, the pipeline still selects and evaluates a regressed checkpoint.
* **Recommendation:** Include `0: base_wins` in the selection candidate set (or log an explicit warning/fallback to `parent` if `max(dev_scores.values()) <= base_wins`).

### 7. Verify `infer_ready()` Does Not Cache Projections During Training
* **Location:** `experiment.py` -> `model_at()`, `fork_update.py` -> `load_policy()`, `sts2rl/model.py`
* **Issue:** Both training loops call `.eval().infer_ready()` on the network and backpropagate through `net.forward_infer(b)`. While `weight_change_l2` confirms gradients reach `cand_mlp_m` parameters, `sts2rl/model.py` was not included in the audit.
* **Recommendation:** Inspect `PolicyValueNet.infer_ready()` and `forward_infer()` in `sts2rl/model.py` to confirm:
  1. No pre-folded weights or cached linear projections bypass `cand_mlp_m` or `boss_potion` parameters during forward/backward.
  2. Any fused/eval-mode normalization layers behave identically during `forward_infer()` training and evaluation.

---

## Suggested Agent Execution Order

1. **Inspect `sts2rl/model.py`** (Item 7) to verify `infer_ready()` / `forward_infer()` gradient paths.
2. **Fix `fork_update.py`** (Items 1, 2, 3, and 5): replace `pair_surrogate()`, eliminate zero-advantage dilution, decouple head rollbacks, and persist optimizer state.
3. **Update `train_forks.py`** (Items 2 and 6): tune `anchor_kl_weight` and include Round 0 in dev selection.
4. **Fix `analysis.py`** (Item 4): add $1 / L_{\text{ep}}$ per-episode weighting to Experiment 1's RLOO surrogate.
5. **Run unit tests** on `pair_surrogate()`, decoupled KL rollbacks, and zero-mean group advantage weighting before launching a full multi-round run.