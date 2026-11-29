"""Training configuration. All scale parameters can be overridden on the command line, to tune on rented machines from calibration results."""
from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass, field

from .model import ModelConfig


# Mean deck size of human A10 Defect wins on floors 0-49 (knowledgedemon.com/api/analytics/deck-size-curve, 799 winning runs; only 7 reach floor 49)
DECK_SIZE_REF = (11.7, 12.6, 13.2, 13.9, 14.7, 15.3, 15.8, 16.3, 16.7, 16.7, 17.2, 17.7, 18.2, 18.9, 19.5, 19.5, 20.5, 20.3, 21.0, 21.6,
                 22.1, 22.7, 23.3, 23.7, 24.1, 23.9, 24.3, 24.7, 25.1, 25.7, 26.3, 26.4, 27.2, 27.4, 27.9, 28.5, 29.0, 29.5, 30.0, 30.3,
                 30.3, 30.7, 31.3, 31.6, 32.2, 32.8, 33.1, 33.1, 33.1, 33.6)


# Deck-size reference per character (for deck_over_coef); characters without human data fall back to Defect's (unused when deck_over_coef is 0, as in Regent training)
DECK_SIZE_REFS = {"DEFECT": DECK_SIZE_REF}


def deck_size_ref(character: str) -> tuple:
    return DECK_SIZE_REFS.get(character, DECK_SIZE_REF)


@dataclass
class TrainConfig:
    run_dir: str = "runs/defect_combat"
    # Character (configurable since 2026-11-06): used by full runs, combat curriculum, eval and solver export; card, relic and potion pools are per character (curriculum.CurriculumConfig.for_character).
    # Regent frames use observation format 20 (chosen by the engine per character); the model needs n_zones >= 19 (known draw-pile top zones 16-18)
    character: str = "DEFECT"
    # Scale (set on rented machines from calibrate.py results)
    actors: int = 2                 # number of actor processes
    envs_per_actor: int = 6         # engine processes per actor
    actor_device: str = "cpu"       # actor inference device: cpu or cuda
    learner_device: str = "cpu"     # learner device
    actor_threads: int = 1          # actor torch threads (for CPU inference)
    learner_threads: int = 4
    infer_wait_ms: float = 2.0      # max wait for actor batching
    # PPO
    gamma: float = 1.0
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 3
    batch_steps: int = 16384        # decisions per update
    minibatch: int = 2048
    # Gradient accumulation (decision record 225): accumulate grad_accum minibatches per optimizer step; effective minibatch = minibatch x grad_accum, memory and per-sample compute unchanged.
    # Adam's noise temperature is about lr / √(effective minibatch) (Malladi et al. 2022), so at fixed lr, x2 accumulation lowers it to ~0.71x
    grad_accum: int = 1
    lr: float = 3e-4
    # Parameter EMA (decision record 223): after each learner version ema <- d·ema + (1 − d)·params, published in the weight file (ema_state) and saved in checkpoints (ema);
    # actors use the current params; eval uses the EMA with eval_use_ema. 0 disables. 0.998 ~ average of the last 500 versions
    ema_decay: float = 0.0
    # Optimizer (Regent decision record 25): "adam" is the original; with "muon", hidden 2D weights (encoder attention and FFN, head hidden layers, intermediate projections,
    # see select in sts2rl/muon.py) use Muon, other params stay on Adam. muon_lr follows Liu et al. 2025: update = muon_lr x 0.2·√max(rows, cols) x orthogonalized momentum,
    # per-step RMS ~0.2 x muon_lr; None means same as lr. Momentum muon_momentum (interpolated, Nesterov), muon_ns_steps Newton-Schulz iterations.
    # On first switch to Muon, momentum continues from Adam's first moment; afterwards it is checkpointed as muon
    optimizer: str = "adam"
    muon_lr: float | None = None
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    opt_warmup: int = 50           # LR warmup updates when the checkpoint has no optimizer state (model scale-up)
    ent_coef: float = 0.01
    # Entropy coefficient for out-of-combat decisions (route, card pick, event, shop, rest site); other steps use ent_coef (since 2026-10-25).
    # The out-of-combat policy was nearly deterministic (entropy ~0.16 vs ~0.72 overall): never skipping cards, never upgrading at rest sites, never removing in shops,
    # never trying alternatives, so the separate out-of-combat value head could not learn they were better
    ent_coef_macro: float = 0.05
    # Entropy coefficient for map (route) decisions, None = ent_coef_macro; ent_map_until is the version it applies until (exclusive), then reverts to ent_coef_macro; None = always.
    # Temporarily raised to 0.05 for 750 versions after route summaries launched (2026-10-27) to encourage route variety
    ent_coef_map: float | None = None
    ent_map_until: int | None = None
    # Forced exploration of out-of-combat decisions (since 2026-10-28, decision record 167): in full-run training, out-of-combat decisions per category ignore the policy with prob explore_probs
    # and pick uniformly among other legal options (Ancient three-choice only among relic options). The entropy bonus gives almost no gradient to options chosen ~0% of the time;
    # only actually trying them lets the value network see states after "taking this relic / card". Swapped steps are off-policy: excluded from the policy gradient, value target uses the original value,
    # and earlier advantages are truncated there (bootstrapping from this step's value). Categories: ancient, card_reward, shop, rest, event, card_select, map;
    # empty dict = off. explore_until is the version it applies until (exclusive), None = always
    explore_probs: dict = field(default_factory=dict)
    # Swap target choice (decision record 202): categories in {category: [temperature T, uniform share ε]} draw the replacement from (1 − ε)·π^(1/T) normalized + ε·uniform instead of uniformly,
    # landing mostly on the policy's 2nd/3rd choices so π/μ ratios are less extreme; ε covers options the policy almost never picks. Other categories stay uniform; empty dict = all uniform
    explore_temper: dict = field(default_factory=dict)
    explore_until: int | None = None
    # Include swaps in the behaviour distribution (decision record 197): actors record action probs under μ on swappable screens (actor.explore_logmu), the learner uses π_new / μ ratios,
    # swapped steps enter the policy gradient normally with actual returns as value targets (earlier advantages still truncated at swaps). False = the original approach
    explore_offpolicy: bool = False
    # Directed forced exploration in combat (decision record 238): {card: {room: prob}}, rooms Boss, Elite, Monster; empty dict = off, behaviour identical to before.
    # One draw per turn at the first combat decision where a listed card has a playable candidate: each such card independently raises with its prob, and if any raise one is picked uniformly;
    # no swap if the policy already sampled a listed card. Listed cards need exactly one play candidate (targeted cards or duplicates in hand excluded). Behaviour distribution: actor.combat_explore_logmu;
    # requires explore_offpolicy (actors and learner refuse to start otherwise). combat_explore_gate: no swap this turn when gated; loss_frac = "expected HP loss if ending turn now"
    # >= this fraction of current HP, kill = all enemies killable this turn. combat_explore_until = version it applies until (exclusive); combat_explore_cut truncates earlier advantages at combat swaps (off by default)
    combat_explore: dict = field(default_factory=dict)
    combat_explore_gate: dict = field(default_factory=lambda: {"loss_frac": 0.5, "kill": True})
    combat_explore_until: int | None = None
    combat_explore_cut: bool = False
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0
    # Read-only value diagnostics: independent hash sampling, no training RNG consumed, no change to loss / targets / optimizer.
    value_probe: bool = False
    value_probe_every: int = 20          # log stratified moments and re-evaluate a small sample every N updates; also at the first batch
    value_probe_samples: int = 128       # out-of-combat samples for current / old / de-privileged prediction comparison (plus 1/4 as many combat steps)
    value_probe_grad_every: int = 200    # read-only shared-gradient probe; also at the first batch
    value_probe_episode_frac: float = 0.02  # fraction of full runs saving the full reward timeline and raw out-of-combat observations
    value_probe_max_gb: float = 8.0      # cap on NPZs not yet pulled from remote; NPZ writing pauses when full, moment stats continue
    learner_bf16: bool = True       # bf16 autocast in the learner forward: measured ~23% faster, prob-ratio deviation 0.2% mean, 1.5% p99 (far below the 0.2 clip)
    # Learner speedup (2026-10-27, decision record 144): learner_fast enables packed variable-length attention and index_select (PolicyValueNet.fast, mathematically equivalent);
    # learner_compile also wraps the PPO minibatch forward in torch.compile (dynamic=True, ~30 s extra compile on the first pass).
    # Offline on a 3090 with real data exported from B: together ~1.5-1.7x faster per pass. Off by default, identical to the original
    learner_fast: bool = False
    learner_compile: bool = False
    collate_workers: int = 1        # learner collation threads (2026-10-28, decision record 158): after removing host syncs, single-threaded collation couldn't keep up (main thread waited ~1.2 s per batch)
    target_kl: float = 0.02         # stop this round of updates if approx KL after a pass exceeds 1.5x this
    max_policy_lag: int = 3         # drop trajectories whose policy version lags the current one by more than this
    # Grouped Act-3 boss practice. Zero keeps the existing PPO behavior.
    grpo_group_size: int = 0
    grpo_practice_fraction: float = 1.0
    grpo_return_std_floor: float = 0.0
    grpo_length_normalize: bool = True
    grpo_gae_mix: float = 0.0
    grpo_policy_as_run: bool = False
    act3_boss_practice: bool = False
    # Raised 3 -> 6 on mainline B (from v77,622, decision record 177) to train on 95-99% of act 1 steps instead of ~79%;
    # the excluded steps were almost all from B's local actors. Stale steps still use their old log probs for clipped ratios
    # (standard PPO off-policy handling), with no learner slowdown. Lag at receipt is logged in lag_hist, run_lag_act
    # Full-run segment submission (2026-10-28, decision record 169): once the unsent part of a run reaches this many steps, cut and send a segment before the next route decision,
    # bootstrapping from the next segment's first value. Sending only at run end made early steps of long runs mostly stale (only ~34% of act 1 trained). None = send at run end
    run_segment_steps: int | None = None
    queue_steps: float = 1.5        # trajectory queue capacity (multiples of batch_steps); actors pause when full to avoid producing data that would be dropped
    # Lowered 1.5 -> 0.75 on mainline B (from v78,004, decision record 178): with the two-machine bridge, local trajectories queue twice (actor queue, fetch buffer)
    # while A's queue once, so local steps often lagged 4-8 versions; halving raised per-act training share from 92.7% to 100% and cut learner time per version from 3.50 s to 3.30 s
    # Local actor queue size with the bridge on (decision record 197: local trajectories pass this stage and the fetch buffer, remote ones only the latter;
    # local sends lagged only 0-2 versions, staleness came from queueing). None = derived from queue_steps
    local_queue_items: int | None = None
    queue_item_steps: int = 50      # the queue is capped by item count; this is the assumed mean steps per trajectory (measured ~50; the old value of 16 let the queue hold ~4.7 batches, and 44% of steps on the 4090 machine went stale)
    prefetch_steps: float = 0.0     # trajectories the learner prefetches in the background (multiples of batch_steps), overlapping fetch and learning; 0 = off (main thread reads the queue directly).
                                    # Measured on the 4090: fetch 1.26 -> 0.95 s but GIL contention raised learning 2.67 -> 3.05 s, slightly slower overall, so off by default
    # Mid-run starts (section 14 of the technical roadmap, 2026-10-26): full runs start from floor 1, act 2 start or act 3 start by these probabilities. Act-start snapshots come from this actor's
    # own act transitions (engine ActStart), act_start_pool per act; falls back to floor 1 while the pool is empty. Default: all from floor 1 (off)
    run_start_probs: list = field(default_factory=lambda: [1.0, 0.0, 0.0])
    act_start_pool: int = 200
    actor_nice: int = 5             # nice increment for actors and engines (learner unchanged), so the learner runs first when CPU is saturated
    # Rewards (combat mode): win +1, loss -1, plus HP change and potion use
    win_reward: float = 1.0
    lose_reward: float = -1.0
    hp_coef: float = 1.0            # x (end HP − start HP) / max HP
    potion_coef: float = 0.05       # cost per potion used (combat curriculum; not charged in Boss fights, see actor._finish)
    # Full runs (A10 Defect): this fraction of each actor's engines plays full runs, the rest the combat curriculum.
    # 0.3 -> 0.5 (since build training): the combat curriculum was stable, so focus moved to routes, card picks, events and shops in full runs
    run_fraction: float = 0.5
    floor_reward: float = 0.02      # per new floor
    # Extra reward for beating an act-end Boss (entering the next act). The act 1 Boss is the main bottleneck, worth more than all of act 1's floor rewards (16 x 0.02);
    # the act 3 Boss means victory, see victory_reward
    act1_boss_reward: float = 0.5
    act2_boss_reward: float = 0.5   # 0.3 -> 0.5 (from v8,360): the act 2 Boss became the new bottleneck
    victory_reward: float = 1.0     # victory
    # Milestone reward for beating act 3's first Boss (A10's last act has two in a row); 0 = none
    act3_boss_reward: float = 0.0
    act3_boss2_reward: float = 0.0  # milestone reward for beating act 3's second Boss (= victory), on top of victory_reward (since 2026-10-26)
    # Training HP bonus and victory HP bonus (2026-11-20, Ironclad decision record 24; a deliberately biased signal):
    # train_bonus_hp: only training-collection resets carry "bonus_hp" (engine HeadlessRun.BonusHp), adding this much max and current HP to full runs and combat practice;
    #   eval, live play, search and test scripts don't, so they are unchanged. 0 = off (requests identical to before).
    # victory_hp_bonus: on a full-run win with final HP above victory_hp_margin, add this on top of the victory reward (on the last step); 0 = off.
    #   The HP threshold equals the bonus (20): only wins with more than 20 HP spare roughly count as "winnable without the bonus". run_choices logs VICTORY_HP:ok / VICTORY_HP:low win counts
    train_bonus_hp: int = 0
    victory_hp_bonus: float = 0.0
    victory_hp_margin: int = 20
    # Act 3 mid-way HP bonus (2026-11-20, Ironclad decision record 25; biased signal): on beating act 3's first Boss in a full run and moving on to the second,
    # add boss3_hp_coef x clip((HP − run bonus) / (max HP − run bonus), 0, 1) on the last step, i.e. by the HP fraction "left without the bonus"; full HP earns the coefficient itself.
    # HP is taken from the first frame after the first Boss (no other decisions between the Bosses, so it is the HP entering the second). 0 = off.
    # run_choices logs BOSS3_HP:n (fights), BOSS3_HP:hp (HP total), BOSS3_HP:frac (fraction total)
    boss3_hp_coef: float = 0.0
    # HP shaping (since the v9,400 rollback): each HP point changed in a full run credits run_hp_shaping / starting max HP to the step causing it.
    # HP is 0 at death, so the run total is about a fixed −run_hp_shaping: the optimal policy is unchanged, the policy just learns "losing HP is bad, healing is good" earlier.
    # (In the regression that motivated it, HP at the act 1 Boss fell from 0.82 to 0.69 and act 1 Boss win rate from 0.76 to 0.60 with unchanged card and relic counts.)
    # Marginal HP value (since 2026-10-25, user decision): potential = run_hp_shaping x (max HP / starting max HP) x V(HP fraction),
    # V(x) = x + hp_concavity x x(1 − x): each HP point is worth 0.5x (relative to linear) at full HP up to 1.5x at empty. The run total is still about −run_hp_shaping.
    # 0.2 -> 0.3: average weight per HP point up by half; HP lost near full costs a bit less (0.15 vs 0.2), noticeably more below half.
    # Resting heals 30% max HP: +0.036 at 80% HP, +0.059 at 70%, +0.077 at 50%, +0.095 at 30%
    run_hp_shaping: float = 0.3
    hp_concavity: float = 0.5
    # Wasted-potion penalty (since 2026-10-25, user decision): the engine only offers discarding potions when making room for a new one (reward screens, shops with full slots);
    # if a discarded potion is not replaced before leaving the scene (next route decision or game end), each one costs this much at the discarding step
    potion_discard_penalty: float = 0.1
    # Deck size and upgrade shaping (since 2026-10-25, user decision): at each out-of-combat decision in a full run, the change in potential
    #   Φ = −deck_over_coef x max(0, cards − (DECK_SIZE_REF[floor] + deck_size_margin)) + upgrade_coef x upgraded cards
    # is credited to the previous step: above the cap each extra card costs deck_over_coef (removing one earns it), each upgrade earns upgrade_coef (removing an upgraded card costs it).
    # The cap comes from human data: knowledgedemon.com's deck-size-curve (Defect, A10, mean deck size of 799 winning runs per floor, fetched 2026-10-25), plus a margin.
    # History: upgrade 0.05 -> 0.08 (upgrades should beat the equivalent healing; upgrading wins above ~46% HP), then 0.08 -> 0.04 after v16,340
    # (more resting was stronger at that stage; upgrading wins above ~77% HP).
    # On mainline B upgrades and rare cards are already 0, and deck_over_coef 0.03 -> 0 from v68,850 (decision record 174),
    # so the deck potential is always 0 there. Defaults here are unchanged; overrides live in B's train_config.json
    deck_over_coef: float = 0.03
    deck_size_margin: float = 2.0
    upgrade_coef: float = 0.04
    # Combat damage, potions and relics (since 2026-10-25, user decision): in full runs
    #   at the end of non-Boss fights subtract combat_dmg_coef x net HP lost (start HP − end HP, offset by in-fight healing) / max HP at fight start,
    #   bypassing the HP potential so rest healing value is unchanged; losing 10% HP at high HP totals ~−0.028 (HP potential −0.018 + this −0.01). A real penalty that changes the optimal policy: losing less HP in fights becomes a goal;
    #   each potion used in non-Boss fights costs run_potion_coef (same as the curriculum's potion_coef), worth it at high HP only if it saves ~20% HP, keeping potions for Bosses;
    #   relic potential relic_coef x relics held: +relic_coef per relic gained, taken back if lost, crediting elite fights (and chests, shops, events):
    #   at high HP an elite fight is net positive if it costs less than ~20% HP.
    combat_dmg_coef: float = 0.1
    run_potion_coef: float = 0.05
    # No potion penalty in elite fights (neither run_potion_coef nor the curriculum's potion_coef; control experiment on A since 2026-10-27, user decision)
    elite_potion_free: bool = False
    relic_coef: float = 0.05
    # Gold rewards claimed by the policy again (2026-10-28, decision record 160; previously auto-claimed by the engine, decision record 68). With manual_gold_start None, auto-claim stays;
    # given a version, transition smoothly: over manual_gold_span versions from then, each game disables auto-claim with prob (version − start) / span, after which the policy always claims.
    # Eval keeps auto-claiming during the transition (curves stay comparable) and switches to the policy afterwards
    manual_gold_start: int | None = None
    manual_gold_span: int = 2000
    # Penalty for skipping free rewards (2026-10-28, decision record 160): in full runs, no-downside relics (actor.NO_DOWNSIDE_RELICS) and gold left when leaving a reward screen,
    # and no-downside relics skipped in chests, each cost −relic_skip_penalty / −gold_skip_penalty at that step. The coefficient decays linearly to 0 over skip_penalty_span versions
    # from skip_penalty_start, then retires (only to bootstrap the "take it" habit, not a lasting reward change); no penalty when skip_penalty_start is None
    relic_skip_penalty: float = 0.0
    gold_skip_penalty: float = 0.0
    skip_penalty_start: int | None = None
    skip_penalty_span: int = 4000
    # Potions used without penalty (in both full-run normal fights and the curriculum; since 2026-10-27, user decision): potion-shaped rocks deal only 15 damage, not worth saving for Bosses,
    # and using them in normal fights frees a potion slot
    potion_free: list = field(default_factory=lambda: ["POTION_SHAPED_ROCK"])
    # Rare cards (gold cards, catalog rarity Rare incl. colorless rares; since 2026-10-25, user decision): +rare_coef each in the deck potential, taken back on removal.
    # Picking a rare above the deck cap still nets +0.02 (0.05 − 0.03), so rares are worth taking even with a large deck; commons and uncommons get nothing
    rare_coef: float = 0.05
    # Fixed-seed evaluation (separate process): every eval_every_s seconds (0 = continuous), play eval_runs full runs greedily with the current policy.
    # Evaluation only uses idle resources: CPU inference, and the process and engines run under SCHED_IDLE, yielding when training uses the CPU.
    eval_every_s: float = 900.0
    eval_runs: int = 48
    eval_workers: int = 4           # eval worker processes, each managing eval_envs engines with single-threaded CPU inference
    eval_device: str = "cpu"        # where eval inference runs: cpu or cuda (when the GPU has room, saving CPU for actors; FP32 with TF32 off)
    eval_cpu_cores: float = 5.0     # max cores for eval (incl. engines), hard-limited via cgroup; more would contend with training on hyperthreaded physical cores
    # Per-game step cap: the policy may loop at some decision point (engine pipe mode has no step limit); exceeding it ends the game as stuck (loss)
    max_steps_run: int = 6000
    max_steps_combat: int = 600
    # Step cap for a single fight within a full run (2026-11-18, Necrobinder decision record 4, addendum 2): exceeding it from the fight start ends the run as stuck (loss).
    # Full runs are only segmented before route choice (run_segment_steps), so a fight looping thousands of steps would be sent to the learner all at once; None = unlimited (as before)
    # Regular evaluation (evaluator.run_evaluator) also uses it: in full-run eval, more than this many consecutive in-combat steps ends the game as stuck (record 10)
    max_steps_fight: int | None = None
    # Repeated-state truncation (2026-11-07, user; see engine RunSession.LoopCut): when the same state (hand, player HP and block) appears for the 4th time in one turn
    # and enemy HP plus block barely changed (<1%), only "end turn" is offered. Both collection and eval resets carry it; False = identical to before
    loop_cut: bool = False
    # Loss on no progress across turns (2026-11-07, Regent decision record 13; see engine RunSession.StallTurns): after this many consecutive player turns with no HP damage to enemies,
    # the fight is lost (the run ends in death). Fixes the model stalling turn after turn against a harmless last enemy despite holding attacks. Both collection and eval resets carry it; 0 = off, identical to before
    stall_turns: int = 0
    # Eval loss threshold (2026-11-07, Regent decision record 13 addendum; training 8, eval 20):
    # training samples actions and rarely stalls a full 20 turns, so it never felt the penalty; training uses a lower threshold, eval keeps the old one. None = same as stall_turns
    eval_stall_turns: int | None = None
    # Very long trajectories must still be trained on (2026-11-07, user request, even if stale): for a trajectory (a run segment or one fight)
    # with at least this many steps, steps are not judged stale by max_policy_lag (negative lag, i.e. from a rolled-back timeline, is still dropped); None = no relaxation
    long_keep_steps: int | None = None
    # Per-game wall-time cap for eval (s); exceeding it ends the game as stuck; was hard-coded to 600
    eval_time_cap: float = 600.0
    eval_envs: int = 4
    eval_nice: int | None = None    # None: eval runs under SCHED_IDLE (idle CPU only); an integer means normal scheduling with this nice increment (decision record 198)
    # Name of the eval seed set (written as seed_set in eval.jsonl; the dashboard uses it to identify P1 evals); if empty it is derived from the seed count. remote_eval.py sets it from the seed pool name;
    # for single-machine training set it directly in the config
    eval_seed_set: str = ""
    eval_seeds: list | None = None  # eval seeds; None = EVAL000... (eval_runs of them). Since decision record 198 mainline uses difficulty-stratified RT seeds from tools/remote/eval_seeds.json
    eval_merge_equiv: bool = False  # greedy eval merges equivalent actions (identical cards' probs summed, sts2rl.greedy, decision record 205); False = per-candidate argmax
    eval_use_ema: bool = False      # eval uses the EMA weights ema_state from the weight file (decision record 223); falls back to current params if absent
    eval_keep_runs: int = 0         # keep per-game results (re-test format) of the last N eval rounds in run_dir/eval_runs/ (plus the last 2 rounds' weights), reused when re-testing that version; 0 = none (decision record 203)
    eval_combats: int = 128         # extra single fights per eval round (curriculum at progress 0.5; "combat eval" in the dashboard's eval details); mainline 0 since decision record 198
    # Save a replay of every eval full run (win or lose) to run_dir/eval_replays/ (since 2026-10-29, decision record 175): data for the live win-rate model (tools/winprob/).
    # Only extra disk (replays are recorded per step anyway; previously only wins were saved to replays/), no extra compute; ~40 KB per game
    eval_replay_all: bool = False
    # Fraction of training full runs starting at floor 1 sampled to save replays to run_dir/run_replays/ (decision record 236): new random seeds, win or lose, data for the live win-rate model;
    # only sampled games compute replay.describe per step; the dir keeps the latest run_replay_keep games, older ones deleted automatically
    run_replay_frac: float = 0.0
    run_replay_keep: int = 20000
    exam_every: int = 500           # play the fixed exam (run dir exam.json) every N versions; skipped without exam.json or when 0 (mainline doesn't since decision record 197)
    calib_log: bool = True          # write Boss/elite fight-start state of eval full runs to calib.jsonl (for offline resource marginal value fitting; mainline off since decision record 197)
    card_log_every: int = 1         # write card-pick and Ancient relic counts to the training log every N updates (accumulated in between)
    best_keep: int = 5              # keep weights of the top N eval results in run_dir/best/ (see evaluator._archive_best)
    # Also archive unusually strong eval weights to run_dir/high/ (2026-10-31, user request, decision record 208):
    # kept if the win rate exceeds the mean of the previous eval_high_window rounds (same game count) by eval_high_margin; latest eval_high_keep by time (~72 MB each)
    eval_high_margin: float = 0.03
    eval_high_window: int = 20
    eval_high_keep: int = 40
    # Curriculum
    progress_init: float = 0.0
    progress_step: float = 0.02
    progress_up_winrate: float = 0.75
    progress_down_winrate: float = 0.45
    boss_fraction: float = 0.2      # share of curriculum fights that are Bosses (end-of-act decks, independent of progress, excluded from progress adjustment). 0.15 -> 0.2 (since build training)
    boss_win_bonus: float = 0.5     # extra on top of win_reward for winning a curriculum Boss slot
    # Per-act weights of Boss slots (normalized); default same as CombatCurriculum.BOSS_ACT_PROBS
    boss_act_probs: tuple = (0.35, 0.55, 0.10)
    # Lost curriculum Boss fights add boss_dmg_coef x fraction of enemy HP removed (denominator: total starting enemy max HP); 0 = none
    boss_dmg_coef: float = 0.0
    # Share of Boss slots using real full-run snapshots (estimated decks while the act's pool is empty); may be per act [act 1, act 2, act 3].
    # Act 3 set to 1.0 on 2026-10-27: estimated decks almost never beat the act 3 Boss (8 wins in ~12k fights since the new rewards), so nothing was learned
    boss_real_share: float | list = 0.75
    # Route summaries (observation format 7, since 2026-10-27, user decision for both lines): at map decisions add one record per currently reachable node,
    # summarizing all routes from it to the act Boss (min/max of each room type, elite vs rest trade-offs, campfire before elites); see 观测格式.md
    route_summary: bool = False
    # Collection engine (selectable since 2026-10-27): csharp = the real game (Sts2Headless), rust = the rewritten engine in rust-engine/ (fast, ~99.4% step-by-step agreement with C#;
    # no route_summary or mid-run starts run_start_probs). The eval process ignores this and always uses C# (the reference)
    engine: str = "csharp"
    # Share of curriculum fights replaying each act's real snapshots against normal and elite fights (of all fights, excluded from progress adjustment), and the elite share among them.
    # Act 2 0.15 -> 0.35 (build training) -> 0.4; acts 1 and 3 0 -> 0.15, 0.1 (when real states expanded to all three acts)
    act1_fraction: float = 0.15
    act1_elite_share: float = 0.5
    act2_fraction: float = 0.4
    act2_elite_share: float = 0.5   # 0.4 -> 0.5: elites are only ~10% of fights in runs, yet act 2 elites killed 0.23 times per game, comparable to normal fights
    act3_fraction: float = 0.1
    act3_elite_share: float = 0.4
    # Random builds: random end-of-act-size decks against normal and elite fights, so the model practises cards it doesn't pick (replacing progress-based fights, which only fill the remainder)
    mix_fraction: float = 0.15
    mix_elite_share: float = 0.4
    probe_prob: float = 0.2         # at each route choice in a full run, store the snapshot in the mid-run pool (SnapshotPools.probe) with this prob
    probe_share: float = 0.3        # share of real-snapshot Boss slots using mid-run snapshots: results label deck scoring when "the deck isn't complete yet"
    # Room outcome logging (since 2026-10-27, decision record 146, see room_log.py): real fights in full runs and real-snapshot practice fights are sampled at this rate,
    # logging the pre-fight player snapshot, encounter and outcome as training data for the "room outcome model" (to aid route search). 0 = off
    room_log: float = 0.0
    # Two-machine bridge (since 2026-10-28, decision record 155, see bridge.py): the learner receives trajectories from the remote collector on LAN address bridge_bind:bridge_port
    # and sends it the latest weights; bridge_token_file holds a 32-byte token (hex). Off when bridge_port is 0
    bridge_port: int = 0
    bridge_bind: str = ""
    bridge_token_file: str = ""
    snapshot_pool: int = 256        # entries kept per snapshot pool per actor
    # Solver-filtered Boss practice (since 2026-10-25, see solver_pool.py): the Combat Solver labels whether real snapshots are winnable,
    # and solver_share of real-snapshot Boss slots play "winnable" positions, preferring ones the model hasn't won yet
    solver_share: float = 0.5
    # Share of act 3 Boss slots replaying "second Boss" real snapshots (A10's last act has two Bosses back to back, carrying HP from the first; since 2026-10-26).
    # Natural share is ~10% (the first Boss's win rate); 0 = no extra
    second_boss_share: float = 0.0
    # Act 3 Boss chain practice (2026-10-29, decision record 187): this share of act 3 first-Boss real snapshots play as a chain -- after a win, continue with HP and potions
    # into the run's second Boss, settled only on the combined result (no mid-way HP or potion penalty); 0 = no chain
    boss_chain_share: float = 0.0
    # Both kinds of act 3 real snapshots (second Boss, chain) are drawn weighted by encounter loss rate: prob ∝ recent practice loss rate ** boss_loss_power (tracked per actor); 0 = uniform
    boss_loss_power: float = 0.0
    # Learning-potential selection for act 3 chain practice (decision record 226, off by default, implemented but not launched): store the value estimate v at the full run's first-Boss step when the snapshot enters the pool;
    # when drawing, look up the p̂ distribution by v's rank quantile in the pool (curriculum.PHAT_QUANTILES, fitted from learnability measurements at v122,056), weight ∝ [p̂(1−p̂)]^boss_pq_power,
    # quantiles below boss_pq_drop never drawn, mixed with boss_pq_mix uniform; no fixed "value -> p" mapping, so overall value-head shifts don't matter.
    # When on, chains are no longer weighted by loss rate (solo second-Boss practice unchanged). After practice (v, outcome) is logged to run_dir/boss_pq.jsonl for recalibration
    boss_pq_weight: bool = False
    boss_pq_power: float = 3.0
    boss_pq_drop: float = 0.15
    boss_pq_mix: float = 0.1
    # Act 3 double-Boss drill (decision record 287): problem file (jsonl, relative to run dir), each line {"id", "encounter", "next", "snap", "w"} --
    # player snapshot before act 3's first Boss and the run's two Bosses, w = draw weight (default 1). If given, all curriculum engines play only these as chains
    # (as boss_chain_share: win the first, continue with HP and potions into the second, settled on both), new seed per fight; re-read automatically when the file's mtime changes.
    # Empty = unused (mainline)
    chain_problems: str = ""
    # Drill training schedule (decision record 287; versions are absolute, the drill starts at v0; all off by default, mainline unchanged):
    # weight_decay: decoupled weight decay (AdamW-style, after each update p <- p·(1 − lr x wd)), only on params with 2+ dims (no biases, LayerNorm);
    # lr_decay_until / lr_final_frac: lr decays linearly from lr at v0 to lr x lr_final_frac at this version, then stays;
    # combat_anchor_until: anchor KL coefficient decays linearly from combat_anchor_coef to 0 at this version, after which the teacher is no longer computed;
    # value_warmup_until: before this version only value-side params are updated (value heads, privileged encoders, pre-generated run content, auxiliary heads, scoring head); trunk and policy heads frozen
    weight_decay: float = 0.0
    lr_decay_until: int | None = None
    lr_final_frac: float = 1.0
    combat_anchor_until: int | None = None
    value_warmup_until: int = 0
    # Win-prob potential shaping (2026-10-29, decision record 189): a small win-prob model (winprob_online, same structure as the stream sidebar's live model) trains online in the learner alongside the main model;
    # each full-run step's reward gets Φ(next) − Φ(this), Φ = coefficient x predicted win prob, Φ = 0 at game end (potential-based shaping, optimal policy unchanged).
    # wp_shaping is the target coefficient (0 = off: no training, no shaping); after wp_warmup online updates it ramps linearly from 0 to target over wp_ramp updates
    wp_shaping: float = 0.0
    wp_init: str = ""               # initial weights (offline-trained win-prob model); the checkpoint's online model takes precedence if present
    wp_warmup: int = 100
    wp_ramp: int = 400
    wp_lr: float = 3e-4
    wp_iters: int = 1               # win-prob training steps per main-model update (the coefficient ramp still counts updates, see wp_warmup / wp_ramp)
    wp_batch: int = 4096
    wp_buffer: int = 300000         # most recent samples kept in the learner (at most wp_per_floor steps per floor per game, weight 1 / steps kept)
    wp_per_floor: int = 3
    # Progress potential (2026-10-29, decision record 191): the old floor and mid-run Boss rewards rewritten as a potential -- Φ = prog_floor x floors + prog_boss[0, 1, 2] x (beat act 1
    # Boss, act 2 Boss, act 3 first Boss); each step gets Φ(next) − Φ(this), Φ = 0 at game end (win or lose). While alive identical to the old rewards step by step;
    # at death the accumulated progress is taken back at once, so each game totals only the victory reward minus the starting potential, leaving the optimal policy unchanged. Tracked separately from wp_shaping; both can be used
    prog_floor: float = 0.0
    prog_boss: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    # Build-value potential (2026-11-03, decision record 252, case two): a frozen build value model (trained offline, tools/buildvalue.py, sts2rl/buildvalue_model.py)
    # estimates the run's win prob P at every out-of-combat decision, Φ = coefficient x P; Φ(this) − Φ(previous) is credited to the previous step, Φ = 0 at game end.
    # Each game totals −Φ(start), leaving the optimal policy unchanged; it just moves "did this choice improve the build" to the moment of choice. Not updated in combat
    # (in-combat changes are mostly fight luck; record 189's win-prob potential updates every turn and is noisy).
    # The coefficient ramps linearly by weight version from bv_start over bv_ramp versions to bv_shaping; full value immediately when bv_start is None. Off when bv_shaping is 0
    bv_shaping: float = 0.0
    bv_model: str = ""
    bv_start: int | None = None
    bv_ramp: int = 300
    solver_same_seed: float = 0.5   # share using the solver's seed (others get a new seed)
    solver_export_every_s: list = field(default_factory=lambda: [1800.0, 120.0, 120.0])   # min interval (s) between each actor's per-act Boss snapshot exports
    solver_pending_max: int = 400   # pause exports when this many snapshots await labeling (local labeling falling behind)
    solver_pool: int = 600          # most recent "winnable" positions kept per act per actor
    # Out-of-combat decisions (route, card pick, event, shop, rest site in full runs): advantages are computed only along this decision sequence,
    # with in-between combat step rewards folded into the next segment. Previously they decayed step by step with combat at λ=0.95, so card picks barely saw past the next fight.
    macro_lam: float = 0.95         # λ over the out-of-combat decision sequence (~20 decisions ≈ 5 floors)
    # Cross-segment out-of-combat advantages (2026-11-03, decision record 255; no truncation at segment boundaries): with segmented full runs (run_segment_steps),
    # each segment used to bootstrap from the next segment's first decision value, truncating the out-of-combat chain every ~4 floors. When on, the learner stores each segment's out-of-combat decisions (by actor game id gid)
    # until the run's last segment arrives, then computes λ advantages along the whole chain and trains them in that batch; combat steps still train per segment. Out-of-combat steps thus wait for the run to finish (~7 versions),
    # so staleness uses macro_defer_lag; pending runs whose last segment doesn't arrive within macro_defer_ttl seconds are dropped (actor restart, disconnect, etc.). Off = identical to before
    macro_cross_segment: bool = False
    macro_defer_lag: int = 12
    macro_defer_ttl: float = 1800.0
    # Out-of-combat-only training (decision record 267, off by default): with combat_greedy, full-run fights always take the argmax (out-of-combat sampled as usual); with macro_only_pi, policy loss and entropy bonus count only out-of-combat steps,
    # and combat steps are subsampled by combat_value_frac to train value and auxiliary heads; with combat_anchor_coef > 0, combat steps also add KL(teacher ‖ current), the teacher being frozen weights from combat_anchor_ckpt
    # (the network at launch), so combat outputs don't drift as out-of-combat gradients change the shared trunk.
    combat_greedy: bool = False
    macro_only_pi: bool = False
    combat_value_frac: float = 1.0
    combat_anchor_coef: float = 0.0
    combat_anchor_ckpt: str = ""
    # KL auxiliary loss on search labels (2026-11-17 pilot of search during training, sts2rl/search_kl.py; labels from tools/future/search_stream.py): with search_kl_coef > 0,
    # each PPO minibatch also takes search_kl_batch searched states and adds search_kl_coef x KL(search-improved distribution ‖ current policy). Labels are streamed from labels_*.jsonl under search_kl_dir,
    # at most search_kl_buffer kept; with search_kl_max_age > 0 only labels from the latest that many versions are used; nothing is added while the buffer has fewer than search_kl_min. Off by default, identical to before
    search_kl_coef: float = 0.0
    search_kl_dir: str = ""
    search_kl_batch: int = 128
    search_kl_buffer: int = 60000
    search_kl_max_age: int = 0
    search_kl_min: int = 1024
    search_kl_compiled: bool = True     # label-batch forward uses the learner's compiled fwd (with learner_compile); False = uncompiled net.forward_all
    # Search-driven collection (2026-11-17, sts2rl/actor_search.py): with search_collect_rooms non-empty (e.g. "Boss,Elite"), full-run fights in these rooms are played the deployed way --
    # argmax when top prob >= search_collect_tau, otherwise full-run tree search with search_collect_sims simulations (λ search_collect_lam, search_collect_procs rollout engines per actor);
    # these steps are marked det: excluded from the policy gradient, returns as usual (out-of-combat decisions learn values with searched combat). Empty by default, identical to before. Pair with envs_per_actor 1 (switching games replays from the start)
    search_collect_rooms: str = ""
    search_collect_sims: int = 32
    search_collect_procs: int = 8
    search_collect_tau: float = 0.9
    search_collect_lam: float = 0.06
    search_collect_min_visits: int = 4      # the final choice only considers candidates with at least this many visits (use 2 for 8 simulations, else almost none qualify and search never changes the choice)
    search_collect_dll: str = ""            # searcher engine assembly (empty = the one in the deploy dir; must include the post-fight reward determinization patch e0797a2)
    # Full-run fights in these rooms are played deterministically by greedy (no search), also marked det (no policy gradient, returns as usual): out-of-combat decisions learn under near-deployed combat strength
    # (2026-11-17 route probe: sampled combat during training is weaker than deployed greedy, biasing out-of-combat play away from elites). If search_collect_rooms is also given, its rooms are searched. Empty by default, as before
    det_greedy_rooms: str = ""
    # Same-seed group collection (decision record 267, default 1 = off): each actor issues the same seed to run_group consecutive full runs; the learner (needs macro_cross_segment) waits for the whole group,
    # and out-of-combat advantages subtract the mean advantage of other group games at the same state (same frame signature) (leave-one-out baseline on a shared prefix: others' outcomes don't depend on this step's action, so no bias);
    # steps without a same-state peer keep their original advantage. Groups not complete within group_ttl seconds are released with the games that arrived
    run_group: int = 1
    group_ttl: float = 900.0
    # Per-segment bootstrapping of out-of-combat advantages (decision record 269, needs macro_cross_segment): out-of-combat steps still wait for the run and are released by group, but advantages use the old non-cross-segment method -- bootstrapping from the next segment's first decision value,
    # matching pre-267 advantages (local check: only float32 rounding, ~1e-7). Record 267 enabled cross-segment computation for group release, accumulating returns to run end and raising out-of-combat value MSE from ~0.21 to ~0.43
    macro_seg_adv: bool = False
    # Combat phase (decision record 270, all off by default; symmetric to record 267's out-of-combat phase): with macro_greedy, full-run out-of-combat decisions always take the argmax (no forced exploration or temperature swaps);
    # with combat_only_pi, policy loss and entropy bonus count only combat steps, out-of-combat steps train value only; combat_anchor_rows picks which steps the anchor KL constrains ("combat" as in record 267, "macro" for out-of-combat, "all" for every step -- used in record 274 to anchor to the network distilled from the model pool so updates don't erase ensemble gains);
    # with combat_fight_boot, combat step advantages are truncated at each fight's end, bootstrapping the last step from the post-fight value (combat targets become "run win rate", without post-fight out-of-combat decisions mixed in)
    macro_greedy: bool = False
    combat_only_pi: bool = False
    combat_anchor_rows: str = "combat"
    combat_fight_boot: bool = False
    # combat_fight_boot_map (Fool decision record 8, needs combat_fight_boot): move the truncation point from the first post-fight step to the first post-fight route choice (or next fight start),
    # so reward and card-pick screen values are no longer used to bootstrap combat (their out-of-combat values are locally low, penalizing "finishing" and rewarding stalling). Off by default, original truncation unchanged
    combat_fight_boot_map: bool = False
    # combat_fight_center (same record, needs the two above): per batch and act, subtract the mean "advantage of a fight's last step" (computed to the first post-fight route choice) from that fight's steps (decayed by (γλ)^steps),
    # removing the "finish early / late" bias from the two value heads' systematic gap at fight end; subtracts only the mean, adds no variance. fight_end logs per act [fights, pre-centering mean]
    combat_fight_center: bool = False
    # Schedule-Free Adam (Defazio et al. 2024; python/sts2rl/schedulefree.py, 2026-11-15): the Adam part switches to schedule-free updates, Muon unchanged.
    # sf_lr is its lr (None = same as lr), sf_warmup the warmup in gradient steps, averaging weight c_k = lr_max^sf_power x k^sf_r. Checkpoints also store opt_sf and the average sf_x
    sf_adam: bool = False
    sf_lr: float | None = None
    sf_warmup: int = 640
    sf_beta1: float = 0.9
    sf_beta2: float = 0.999
    sf_power: float = 2.0
    sf_r: float = 0.0
    # Schedule-free averaging for Muon too (Fool decision record 16): β = sf_beta1, warmup and averaging weights as above; Muon's own momentum is kept
    sf_muon: bool = False
    # Restart schedule-free averaging from the current average (Fool decision record 19): set a marker string. If it differs from the marker stored in the checkpoint (sf_restart) when resuming,
    # params (y) and z become the average x and accumulated weight is reset, after which x averages only later z (steps kept, no new warmup, second moments and Muon momentum kept);
    # afterwards the marker is saved in the checkpoint so watchdog restarts don't redo it. Empty = no restart. Use: after changing lr, grad accumulation, etc., so eval's x reflects only the new trajectory
    sf_restart: str = ""
    # Milestone reward phase-out (decision record 271): from milestone_from, over milestone_ramp versions, floor, act 1/2 Boss and act 3 first-Boss rewards decay linearly to 0
    # (by the version at each game's start, constant within a game); the removed part is paid back at once on victory (the milestones the game would have earned), so won games' returns are unchanged,
    # only lost games' returns drop, and the training target gradually becomes "victory only". None = no phase-out (original rewards)
    milestone_from: int | None = None
    milestone_ramp: int = 500
    # Categorical value head (HL-Gauss, decision record 261; needs model.value_hl): cross-entropy weighted vf_coef x hl_coef; the used value shifts from the scalar head to the categorical expectation (hl_beta 0 -> 1),
    # with the scalar MSE weighted (1 − hl_beta). The switch is gated: from hl_start, each version where the categorical/scalar MSE ratio (once per version, EMA 0.1) is <= hl_gate
    # adds 1 / hl_ramp to hl_beta; above the gate it holds (never decreases). hl_beta is checkpointed and resumes on restart. With hl_start None the scalar head is always used (categorical head trained only).
    # Soft-label Gaussian width = hl_sigma x bin width
    hl_coef: float = 0.5
    hl_start: int | None = None
    hl_ramp: int = 300
    hl_gate: float = 1.05
    hl_sigma: float = 0.75
    # Slow ramp when the categorical cross-entropy flows back into the trunk again (decision record 261 addendum 4): from hl_coef_from, over hl_coef_ramp versions, the coefficient rises from 0 to hl_coef; None = always hl_coef.
    # hl_scalar_full: the scalar head's MSE always trains the trunk at full weight (not reduced with β), cross-entropy is auxiliary only
    hl_coef_from: int | None = None
    hl_coef_ramp: int = 300
    hl_scalar_full: bool = False
    # Short-horizon combat auxiliary heads (decision record 261; needs model.combat_aux): aux_coef x (fight outcome cross-entropy + aux_hp_w x remaining HP loss MSE), only on labeled combat steps
    aux_coef: float = 0.25
    aux_hp_w: float = 4.0
    # Categorical value head and combat auxiliary head params are each clipped separately, excluded from the global norm (decision record 261 addendum 2)
    head_own_clip: bool = False
    # Candidate-conditioned future readout head (Fool decision record 25; needs model.future_head): fh_coef x readout MSE (each dim normalized by a running std, only on labeled combat steps
    # for the actually chosen candidate). Readouts cover fh_h steps after this step (within the fight; up to its end if it ends first): [fh_h-step advantage (sum of rewards + terminal value − this step's value),
    # HP change / max HP, enemy HP fraction change, won within, lost within], see actor.future_labels. The heads (fh_pred, fh_res) use their own Adam (fh_lr)
    # and clipping, outside schedule-free Adam and Muon; fh_res (readout -> candidate score residual) is trained only by the policy loss
    fh_coef: float = 0.0
    fh_h: int = 12
    fh_lr: float = 1e-4
    # Skipping sure-win fights (reports/跳过稳赢战斗方案.md, Silent decision record 14; all off by default, behaviour identical to before):
    # with co_heads the learner also trains outcome heads (model.CombatOutcomeHeads: post-fight HP distribution if won, per-potion use prob) on detached trunk features with their own Adam (co_lr),
    # checkpointed and sent to actors with the weights; co_init gives initial weights (the frozen-trunk model trained by tools/combat_model.py, only its hp and pot heads), unused if the checkpoint already has outcome heads.
    # With skip_easy, at the first frame of a skip_rooms fight entered right after route choice in a full run, if the auxiliary head's win prob >= skip_p, the encounter is not in skip_blacklist (by prefix),
    # and the game is not "fully real" (chosen at start with prob skip_real_runs), skip it with prob skip_prob: draw post-fight HP from the outcome head (plus a calibration bias rolling per (act, room)
    # at rate skip_hp_ema), draw each potion's use from the potion head, and send the engine a resolve request to end the fight; this frame is not added to the trajectory, and the segment step count is padded with the fight type's average steps.
    # Fights with potions held are only skipped from version skip_pot_from (None = no limit); skip_from = first version to skip (None = no limit)
    # Luck correction for chance events (AIVAT-style control variate; Ironclad decision record 20; off by default, behaviour identical to before):
    # when an actor chooses "end turn" in a luck_cv_rooms fight, it saves the state in the engine (slot luck_cv_slot), reseeds luck_cv_k times with public info
    # (reseed, keeping the known draw-pile top) and takes the action each time, estimating the next-step value V̄ "under average luck" with the same network, then restores and takes the real step.
    # In GAE the learner uses V̄ instead of the real next value V(s') in this step's δ: same expectation, minus the enemy-turn and draw luck γ(V(s') − V̄).
    # No correction if the real step or any rollout ends the fight (game over, left combat) (such outcomes are nearly deterministic given state and action, see record 20).
    # luck_cv_rooms: comma-separated room types; "boss" = Boss fights only (full-run Boss rooms, practice Boss slots and chains), "boss,elite" adds elites, "all" = every fight;
    # the log records luck per version (steps, luck magnitude, δ before/after correction)
    luck_cv: bool = False
    luck_cv_k: int = 4
    luck_cv_rooms: str = "boss"
    luck_cv_slot: int = 7
    luck_cv_apply: bool = True      # False = measure only: actors still roll out and the learner still logs luck magnitude, but advantages and value targets are unchanged
    co_heads: bool = False
    co_lr: float = 1e-3
    co_init: str = ""
    skip_easy: bool = False
    skip_p: float = 0.995
    skip_prob: float = 0.8
    skip_real_runs: float = 0.25
    skip_rooms: list = field(default_factory=lambda: ["Monster", "Elite"])
    skip_blacklist: list = field(default_factory=lambda: ["SCROLLS_OF_BITING", "THIEVING_HOPPER", "GREMLIN_MERC"])
    skip_pot_from: int | None = None
    skip_from: int | None = None
    skip_hp_ema: float = 0.02
    # Phasic policy gradient (PPG, Cobbe et al. 2021; decision record 266, off by default): with ppg_every > 0, each version stores ppg_keep training steps (state, return, auxiliary labels),
    # and every ppg_every versions runs an auxiliary phase: record current policy probs in fixed chunks, then train ppg_epochs passes of "value loss (scalar, categorical and auxiliary heads as in PPO)
    # + ppg_beta_clone x KL(recorded policy ‖ current policy)", giving value more passes while keeping policy outputs fixed; ppg_pi_vf scales the value term in the policy-phase PPO loss (1 = unchanged)
    ppg_every: int = 0
    ppg_keep: float = 0.25
    ppg_epochs: int = 2
    ppg_beta_clone: float = 1.0
    ppg_pi_vf: float = 1.0
    # Gradient decomposition (diagnostic, decision record 261 addendum): when on, the first update only computes each loss term's trunk gradient (grad_decomp_mb minibatches), writes run_dir/grad_decomp.json and exits without updating params
    grad_decomp: bool = False
    grad_decomp_mb: int = 8
    # Weight of out-of-combat decisions in the policy loss (advantages normalized separately from combat steps). 2.0 -> 1.0 (since the v9,400 rollback):
    # out-of-combat decisions have their own policy and value heads and no longer need extra weight; weighting amplified noisy out-of-combat advantages and was a suspect in the regression
    macro_pi_coef: float = 1.0
    # Deck scoring: a network output head predicting, from a state view (deck, relics, potions, HP), how this deck fares against the act Boss;
    # labels from real-snapshot Boss practice: 1 for a win, phi_dmg_weight x fraction of Boss HP removed for a loss.
    # The change in score between consecutive out-of-combat decisions within an act x deck_shaping is a reward credited to the earlier decision (good picks, removing bad cards and resting score directly)
    # 1.0 -> 0 (since the v9,400 rollback): labels come from the current policy's own Boss practice, so the standard drifts with the policy
    # and may form a "worse and worse" loop; the out-of-combat value head already estimates the same thing. The scoring head still trains on labels, used only for calibration diagnostics on the dashboard
    deck_shaping: float = 0.0
    phi_dmg_weight: float = 0.6
    phi_buffer: int = 20000         # most recent scoring labels kept in the learner
    phi_batch: int = 512            # labels per scoring-head training step per update
    phi_coef: float = 1.0           # weight of the scoring loss (binary cross-entropy)
    # Scoring head as an independent diagnostic (decision record 179): the encoder gets no gradient from the scoring loss,
    # and the head has its own Adam, so trunk params and main optimizer state are unaffected. False = the original shared-gradient approach
    phi_detach: bool = False
    phi_warmup: int = 150           # scoring head training steps before it starts giving rewards
    phi_holdout: bool = False       # deck-scoring discrimination diagnostic (score new labels before training on them, logged as phi_fresh); off for now (user decision 2026-10-26)
    # Search distillation (since 2026-10-27, see distill.py): determinized Boss-fight search on A produces labels; after each PPO update a batch trains one policy step.
    # distill_on enables label collection and agreement diagnostics; with distill_coef 0 diagnostics only, no training
    distill_on: bool = False
    distill_coef: float = 1.0       # weight of the weighted cross-entropy (a separate step, same approach as the deck-scoring head)
    distill_batch: int = 128        # labels sampled per update
    distill_same_w: float = 0.2     # weight of unchanged labels (changed ones get 1)
    distill_max_age: int = 2000     # drop labels more than this many versions older than current (by producing checkpoint version)
    distill_cap: int = 60000        # max labels in the buffer (~9 KB each in memory)
    distill_poll_s: float = 30.0    # seconds between label collections
    # Other
    total_steps: int = 10_000_000
    save_every: int = 20            # save a checkpoint every N updates
    log_every: int = 1
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)

    @staticmethod
    def from_args(argv: list[str] | None = None) -> "TrainConfig":
        cfg = TrainConfig()
        p = argparse.ArgumentParser(description="Combat practice and full-run PPO training")
        p.add_argument("--config", help="JSON configuration file (command-line arguments take precedence)")
        for f in dataclasses.fields(TrainConfig):
            if f.name == "model":
                continue
            p.add_argument("--" + f.name.replace("_", "-"), type=type(getattr(cfg, f.name)), default=None)
        for f in dataclasses.fields(ModelConfig):
            p.add_argument("--model-" + f.name.replace("_", "-"), type=type(getattr(cfg.model, f.name)), default=None)
        a = p.parse_args(argv)
        if a.config:
            raw = json.load(open(a.config, encoding="utf-8"))
            for k, v in raw.items():
                if k == "model":
                    for mk, mv in v.items():
                        setattr(cfg.model, mk, mv)
                else:
                    setattr(cfg, k, v)
        for k, v in vars(a).items():
            if v is None or k == "config":
                continue
            if k.startswith("model_"):
                setattr(cfg.model, k[len("model_"):], v)
            else:
                setattr(cfg, k, v)
        return cfg

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def cut_flags(self, evaluating: bool = False) -> dict:
        """The two truncation switches for reset requests (repeated-state truncation, no-progress loss); when evaluating the loss threshold uses eval_stall_turns (stall_turns if not given).
        Empty when both are off, leaving requests identical to before."""
        st = self.eval_stall_turns if evaluating and self.eval_stall_turns is not None else self.stall_turns
        return {**({"loop_cut": True} if self.loop_cut else {}), **({"stall_turns": int(st)} if st and st > 0 else {})}
