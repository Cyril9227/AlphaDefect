# Ironclad full-run reward experiment

Does giving Act 1–3 strategy decisions credit for the eventual win produce more Ascension 10 wins than also rewarding progress in runs that end in defeat?

Each training seed starts four independent Ironclad runs at the opening event. All four use the same game seed and sample the released network's out-of-combat actions independently. Combat uses the released policy's highest-scoring action. One corpus trains two copies of the same checkpoint. Evaluation plays complete runs, with greedy actions everywhere and no search.

| Training reward | Whole-run victory | Whole-run defeat |
| --- | --- | --- |
| Terminal | 1 | 0 |
| Milestones | 1 | (0.02 × floors advanced + 0.1 for reaching Act 2 + 0.5 for reaching Act 3 + 1.5 for clearing the first Act 3 boss) / 7.08 |

The milestone weights follow the paper's scale. This control uses the total episode return and omits potion penalties so that the two updates differ only in the credit assigned to a loss. Each sampled strategic decision receives its run's return minus the mean of the other three returns on the same seed. Two clipped policy-gradient passes update the noncombat action scorer, with a KL penalty against the recorded starting policy. Reaching a shop, taking a rare card, or gaining HP earns no separate reward. A group with a technical interruption is excluded from training. Evaluation counts every scheduled seed, including technical interruptions as losses, and reports their number. [Kool et al. on using other rollouts as a baseline](https://wouterkool.github.io/publication/buy-4-samples-free-baseline/)

The local experiment uses the installed v0.111.1 game, its format 22 observations and the published Ironclad EMA v24782. The released network uses the v0.113.1 catalog and was trained on format 28. Every v0.111.1 vocabulary ID matches the corresponding entry in that catalog. The released parser pads missing feature columns. Use the new local baseline when interpreting results. [AlphaDefect paper](https://arxiv.org/html/2611.31076v1) · [Published Ironclad checkpoint](https://github.com/hmty-CHEN/AlphaDefect-Public/releases/tag/weights-v6)

## Local results on November 28, 2026

All 512 training runs finished. They produced 50,441 strategic decisions across the three acts (20,163, 16,860 and 13,418). Victory differed across rollouts on 80 of the 128 training seeds. The milestone score distinguished rollouts on 114 seeds. An independent check of the saved checkpoints found that only the four tensors in the noncombat action scorer changed.

| Policy | Reached Act 3 | Cleared first Act 3 boss | Full-run wins on 512 fresh seeds |
| --- | ---: | ---: | ---: |
| Released Ironclad | 390 | 338 | 227 (44.3%) |
| Win-only reward | 391 | 339 | 239 (46.7%) |
| Milestone reward | 388 | 341 | 237 (46.3%) |

Win-only beat milestones on 10 seeds and lost to it on 8. The difference was +0.39 percentage points (paired 95% interval −1.17 to +1.95, exact p = 0.815). Relative to the released policy, win-only gained 35 wins and lost 23, for +2.34 points (−0.59 to +5.27, p = 0.148). Milestones gained 31 and lost 21, for +1.95 points (−0.78 to +4.69, p = 0.212). All 1,536 evaluation runs finished normally. Both updates improved the observed win count. Sampling uncertainty still allows either to perform slightly worse than the released model. The intervals cover these fixed checkpoints on the installed game build. [Results for every matched seed](../out/experiments/ironclad-full-runs/results.json)

## Running the experiment

From the repository root in PowerShell, use the existing local game runtime and Python environment. The default output folder is `out/experiments/ironclad-full-runs`. For another experiment, pass the same new `--out` folder to every command. A new `--seed` generates fresh game seeds. Use `init` once per experiment.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python ironclad/experiment.py init --groups 128 --holdout 512 --lanes 24
& $python ironclad/experiment.py collect
& $python ironclad/experiment.py fit --arm terminal
& $python ironclad/experiment.py fit --arm milestones
& $python ironclad/experiment.py eval --arm original
& $python ironclad/experiment.py eval --arm terminal
& $python ironclad/experiment.py eval --arm milestones
& $python ironclad/experiment.py report
```

The plan freezes the independent training and evaluation seeds, environment hashes, update settings and primary comparison before play. Each stage can resume from finished runs or a finished checkpoint. Each evaluation produces one result per seed. The report verifies seed and checkpoint identity, counts gains and losses on matching seeds, and gives a paired 95% bootstrap interval in percentage points and an exact two-sided McNemar test. The prespecified primary comparison is terminal versus milestones. Comparisons with the original are secondary. Intervals reflect variation across game seeds for these fixed checkpoints.

## Replaying the 58 different outcomes

Open the [paired replay player](../out/experiments/ironclad-full-runs/decision-replays/index.html) to step through either policy, jump to a shared decision, inspect the deck at each Act 3 boss, or see how the run ended after changing one choice. The [decision study](../out/experiments/ironclad-full-runs/decision-replays/findings.md) includes results by category and a link to every seed.

To rebuild from the locked evaluation, run `decision_replays.py trace --arm original` and repeat for `terminal`. Run `decision_review.py plan` and `decision_review.py matched`. For each policy run `decision_replays.py branches --arm POLICY` and repeat with `--matched`. Finish with `decision_review.py report`. These scripts live in `ironclad/` and use the same Python interpreter as training.

## Learning from the replay findings

The new Ascension 10 run starts from the win-only Ironclad. In each round, the current checkpoint plays 128 fresh seeds from the opening event. A run can supply a route decision, a deck decision, a resource decision (including rest sites and shops), and a potion decision during an Act 3 boss. Sampling rotates the preferred act or boss across seeds and gives extra weight to closely scored alternatives. On half the seeds, a drink-versus-end-turn choice gets four times its usual sampling weight. The 58 seeds from the replay study and the earlier evaluation are excluded.

At each selected state the engine replays the exact action history and verifies the observation and ordered legal actions. It tries the policy's first choice and a plausible alternative. Each gets two continuations to the end of the run. One uses the current policy's top choice everywhere. The other allows some exploration outside combat, with matched random draws across the two alternatives. A potion decision compares drinking immediately with taking another action first. The policy can still use that potion later. Training uses a group only when all four continuations finish and the greedy control reproduces the original outcome and ending floor.

The update compares the two actions' average full-run wins at that decision. Equal returns give no preference. The clipped policy gradient accounts for the two actions being deliberately selected, using the previous policy's probabilities within that pair. Penalties on the full menu limit drift from both the current round and the starting checkpoint. The noncombat action scorer and the Act 3 boss potion adjustment each need at least one decision with different returns to receive an update that round. The reward is one for a full win and zero for a defeat.

The [experiment plan](../out/experiments/ironclad-fork-grpo/plan.json) fixes 16 rounds, 2,048 training seeds, and independent development and final seed sets. Rounds 4, 8, 12 and 16 compete on the same 512 development seeds. The highest win count advances, with the earliest round breaking ties. The selected checkpoint, the starting win-only checkpoint and the released Ironclad each play the same 2,048 final seeds greedily on local game v0.111.1. The primary comparison is against the starting win-only checkpoint. The report includes paired gains and losses, a 95% interval, an exact two-sided McNemar test, and technical interruptions counted as losses.

### Watching or resuming training

From the AlphaDefect repository root, follow the [run log](../out/experiments/ironclad-fork-grpo/run.log) in PowerShell. Closing the log viewer leaves the background worker running.

```powershell
Get-Content .\out\experiments\ironclad-fork-grpo\run.log -Tail 8 -Wait
```

`worlds` counts fresh full runs. `branches` counts continuations from selected decisions. At the end of a round the log shows how many choices had different outcomes, the accepted training passes, loss and policy divergence (KL). Each completed round has a checkpoint and a matching JSON file with detail by decision family. Selection writes `selection.json`. The finished comparison writes `results.json` in the same folder.

For a single status line or to resume after an interruption, use the matching command below. The worker reuses completed games and checkpoints and resumes the interrupted stage.

```powershell
.\.venv\Scripts\python.exe -X utf8 -I .\ironclad\train_forks.py status
.\.venv\Scripts\python.exe -u -X utf8 -I .\ironclad\train_forks.py run
```

## Training audit and corrected continuation

The original fork experiment uses plan format 1. New plans use format 2. The sampler and the full-win reward are shared. The new learner fits pairwise preferences from the two matched continuation outcomes at each decision. Its reference is the frozen policy that generated that round. Its separate long-term anchor is the starting win-only Ironclad. [DPO reference objective](https://arxiv.org/abs/2305.18290)

| Audit item | Finding and implementation |
| --- | --- |
| Confident mistakes | Across the first three rounds, an alternative earned more wins at 88 forks where the greedy choice had at least 95% of the probability within the tested pair. At a 4.6 logit gap and a full win difference, the old initial gradient magnitude is 0.00985 per logit. The reference-relative logistic loss with beta 0.5 gives 0.25. The old gradient at 99/1 is about 25 times smaller than at 50/50. |
| Ties and anchor pressure | Only 416 of 1,437 verified forks in rounds 1–3 distinguished the choices. Each head's preference mean uses its informative count. Both penalties cover every verified menu for that head. The locked anchor coefficient for new plans is 0.02. In the original round 1, the potion anchor gradient norm exceeded the policy gradient norm. The strategy policy gradient was larger than its anchor at all three endpoints. |
| Rollback | Each head has its own optimizer, snapshot, mean-KL and family-KL checks. A rejected epoch restores that head's weights and optimizer moments. All 12 original training passes across rounds 1–3 were accepted. The earlier joint gate was a risk for later training. |
| Episode length in the earlier RLOO experiment | The score of a trajectory is the sum of its action log-probability gradients. A single fixed-batch denominator rescales that sum. Dividing each run by its own action-dependent length changes the objective and can bias the win-rate gradient. The leave-one-out baseline has zero expectation against the score. A zero sum over every decision's scalar advantage is unnecessary. [Policy-gradient derivation](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) |
| Adam persistence | The atomic checkpoint contains both heads' Adam moments, step counters and parameter identities. An inherited format-1 checkpoint starts the first new fit with fresh moments. A head with only ties carries its state forward. |
| Development selection | Format 2 includes the win-only baseline, the inherited checkpoint when present, and scheduled candidates. Earlier checkpoints win ties. Identical selected and comparison checkpoints share the same final games. |
| Inference and gradients | `infer_ready()` records a value-head flag. Gradient-enabled calls recompute the content projection. The transformer uses LayerNorm and zero dropout. On a mixed batch of real round-3 states the full and inference forwards gave matching policy scores and head gradients. Both policy heads received nonzero gradients. |

Each round JSON records the separate preference loss, weighted KL penalties and full-dataset gradient norms for each head. It also reports attempted and accepted epochs. The two continuations per choice give a noisy preference estimate. Independent full-run wins are the measure of improvement. [Measured gradient norms and inference checks](../out/experiments/ironclad-fork-grpo/diagnostics/optimizer-audit.json)

Round 3 won 253 of 512 fresh A10 seeds, compared with 262 for the starting win-only model and 265 for the released Ironclad. Relative to the starting model it gained 37 wins and lost 46, a difference of −1.76 percentage points (paired 95% interval −5.27 to +1.76). Against the released model it gained 34 and lost 46 (−2.34 points, interval −5.86 to +0.98). All 1,536 runs finished. These diagnostic seeds were separate from training, development, and the final comparison. [Round 3 per-seed results](../out/experiments/ironclad-fork-grpo/diagnostics/round-03/results.json)

For a controlled round-4 comparison, both learners started from the same round-3 weights and used the same 477 verified forks. On 512 matched development seeds the corrected update won 247 games, the earlier update won 251 and the starting win-only model won 254. The corrected update gained 26 wins and lost 30 relative to the earlier update, a difference of −0.78 percentage points (paired 95% interval −3.71 to +2.15). All games finished. [Matched development results](../out/experiments/ironclad-preference-r03/diagnostics/matched-round-04/results.json)

To continue from a completed round, create a separate output folder. This example uses round 3. Preparation copies the checkpoint, verifies its hash and imports completed next-round games generated by that checkpoint. Development games for identical policies and the same seeds can also be reused. On startup the worker imports any additional compatible games the source finished in the meantime.

```powershell
$source = '.\out\experiments\ironclad-fork-grpo'
$out = '.\out\experiments\ironclad-preference-r03'
$python = '.\.venv\Scripts\python.exe'
& $python -X utf8 -I .\ironclad\train_forks.py init --from-run $source --after-round 3 --out $out
& $python -u -X utf8 -I .\ironclad\train_forks.py run --out $out
```

For an already prepared continuation, use the `run` line. To verify a bounded update before evaluation, append `--stop-after-fit 4` for this example. The same `run` command without that option picks up the scheduled evaluations and subsequent rounds. Follow `run.log` in the chosen output folder.

After switching workers, `train_forks.py activate --out $out` makes the short `run` and `status` commands use that continuation. An explicit `--out` always selects the named experiment.
