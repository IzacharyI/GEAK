# mode=mega

## Principle

A bare Claude Code session already writes, builds, measures and decides how to split a problem. mode=mega must not
do any of that for it. It adds only what one session cannot give itself, and adds each with one mechanism:

| A session lacks | Seen on MoE EP8 (MI300X) | mode=mega adds |
|---|---|---|
| Persistence | it stops once it judges the work done: 6-56% of an 8-16 h budget used | a lane is resumed from its own notes until the deadline |
| Trusted numbers | its readings run 1-2% optimistic and single runs are noisy | one gate in code, on new bests only, beside the work |
| A second opinion | one trajectory: the same structure ended at 1.58x and at 1.38x | independent full trajectories, a shared board, a lead that keeps them different |
| Memory past its context | a new turn rereads everything | a lane registry (tree, head, note, next) and the board |

The binding resource is the 8-GPU measurement: a UT launch costs ~33 s fixed and holds all GPUs, and one full lane
already keeps them busy for more than half the time. Width is therefore sized to that capacity, not to ideas.

## Mechanisms

```
Setup, Benchmark (baseline only)  ->  round loop: plan -> lanes (each: turns until its window ends; a new best is
verified beside the next turn) -> registry + state  ->  finalist re-measure -> install -> Report / Validate
                                      positive control runs beside round 1; nothing is accepted until it passes
```

- **Lanes** (round 1: `mega_r1_directions` 4 for `mega_r1_turn_s` 1.5 h; then `mega_directions` 3): each an independent attempt at the whole operator on its own git tree,
  persisting across rounds; continue, open from a lane or the baseline, rewind to a commit. A lane cannot be closed
  before `mega_lane_min_attempts`. Authors see their peers and may take their code. Round 1 is wide and short (v9):
  several whole designs are tried, then the lead keeps the lanes with the strongest verified evidence and the rest
  wait; a good start is then less a draw (MoE v9 r1: 1 kernel 0.52x, own P2P 3 launches 1.105x, library parts 8
  launches 1.043x, own GEMM 6 launches 0.806x; r2 kept the 1-kernel and P2P lanes: 1.223x and 1.181x).
- **Persistence**: a lane owns a 3 h window (`mega_turn_s`); an author that stops early takes another turn from
  its notes while 30 min remain; a quick turn with no new commit ends the window. Time (`deadline_epoch`) ends a run.
- **Interaction** (v10): authors see their peers' trees, heads, notes and last verdicts each turn and may take their
  code; every verify verdict is appended to the board by the controller the moment it lands (`## gate <lane>
  <head>: PASS/fail <score>, <launches> (<why>)`) and handed to the lane's next turn (`LAST_VERIFY`); authors reread
  the board after each measurement. Width after round 1 is 3 lanes (was 2): later validation found too few lanes
  in use (user, 2026-12-08). Why: Together's ablation scored 6.20x with exchange and 4.82x without; on MoE v7 two
  lanes took each other's code and alternated the lead to 1.52x. More lanes share the same 8-GPU measurement;
  the resident measurement service (6x faster) stays out until it passes a concurrent-lane stress test.
- **Gate** (`megaGate`, code): correctness, the task's stated rules (a precision rule holds when end-to-end error is
  no worse than the baseline's), graph replay, paired A/B against the frozen baseline beyond 3x the median null
  deviation with at most one losing pair in five, regression floors, launches. `megaCalibrated`: a positive control
  inside its band and above the same noise. Verify is an agent (it reads the task's rules and the diff); the finalist
  is re-measured with twice the pairs by a fixed script (`scripts/mega_ab.py`: the task's own UT commands, one lease,
  ABBA pairs and null pairs parsed from the UT's output, a checksum on the result), so no agent's report decides delivery.
- **Fusion ladder**: the best verified head per launch count, including correct stones still slower than the
  baseline (a head with fewer launches than any rung is verified at any speed). Two results ship: the fastest
  verified head is installed (`final_patch.diff`), and the most fused rung that beats the baseline, when it is
  another head, is re-measured by the same script and written to `final_fused_patch.diff`. Lanes can start from any
  stone (`from_rung`). Why: on MoE (v4, 2026-12-03) a one-kernel head reached 0.97x at 2.65 h and was never
  recorded; on attn (v5b, 2026-12-04) delivering only the most fused rung shipped 1 launch at 1.12x while a
  6-launch head held 1.20x.
- **Delivery is the code's** (v8): up to three finalists are re-measured by `mega_ab.py`; a transcription that fails
  the checksum is reread from the script's result file, never re-measured. The code exports `final_patch.diff`
  (root..HEAD after the install, empty when nothing holds) and writes it again after Report; Report and the director
  take it as it is. Why: on a MoE replay a 1.40x was lost when an agent retyped a number, and when no finalist held,
  the report delivered a lane head itself (D30).
- **Fusion target** (v8, `mega_fusion_target`, launches per call per rank): one lane each round has it as its goal;
  the lead marks it (`on_target`), else the most fused picked lane takes it. Why: on the MoE replay nobody tried one
  kernel for 3 rounds (10 h, D30), and the best design came by a different route in each of three runs (D33).
- **The deliverable** is the head's diff under the editable paths (Analyze's `modifiable_files`). Rules, the
  finalist measurement and the install all use it; dev scripts elsewhere in a lane tree are noted, not shipped.
- **Lead** (tech_lead): keeps lanes different, worth their GPU time, and on the lowest rungs; no procedure.
- Knowledge under `knowledge/mega/` is optional reference (method cards, no operator's answer); `measure.md` states
  the facts a number must survive.

## Evidence (MoE EP8, t64, same-time rescore against a bare session)

| | score | time | note |
|---|---|---|---|
| #649 (old mode=mega) | 1.17x | 13.9 h | first author at 52 min; 4.1 h verifying slower-than-baseline WIP |
| lean, 1 whole + 2 part lanes (v2.4) | 1.60-1.66x | 12.7 h | int8 combine; end-to-end error 0.0377 < stock 0.0435 |
| same (v2.6) | 1.38-1.42x | 12.5 h | first author at 10 min, but two flat stretches: single-run variance |
| same (v4: whole lanes, no part lanes) | 1.47x | 12.6 h | 4 launches; a 1-launch 0.97x head lost (-> ladder) |
| v7 (speed floors to the gate; pooled calibration) | **1.52x** | ~12.5 h | 1 launch; two lanes took each other's code and alternated the lead |
| v7, rerun | 1.42x | | 1 launch: same structure, reproduced lower |
| v8 (delivery by code; a lane on the fusion target) | 1.39x | | 1 launch |
| v9 (round 1: 4 lanes x 1.5 h, then 2 x 3 h) | 1.22x at 4.6 h | in progress when the record was lost | 1 launch |
| bare Claude Code | 1.47-1.52x | 9 h | stopped by itself; 1 launch |

v3 (1.58x) is void: its authors read earlier runs' results. Same-structure variance on MoE is ~0.2x: one kernel at
1.52 / 1.42 / 1.39x, only once above the bare session. v7-v9 rows come from MEGA_ARCH_V9.html (2026-12-07); their
run logs and the decision log (D1-D35) were lost with the machine.

## Evidence (attn TP2 decode block, m64, 8 h, 2026-12-04, same-time rescore, 8 samples each)

| | m64 | m8 / m256 | launches |
|---|---|---|---|
| #649 (old mode=mega) | 1.31x | 1.51 / 1.21 | 4-5 |
| v4 run a / run b | 1.34x / **1.41x** | 1.38 / 1.35 ; 1.49 / 1.37 | 5-7 / 5-6 (run b also had 1 launch at 1.03x) |
| v5 run a / run b | 1.35x / 1.12x | 1.43 / 1.28 ; 1.27 / 1.09 | 4 / **1** |
| bare Claude Code | 1.01x | 1.20 / 1.04 | 1 (stopped by itself at 2.7 h) |

At one launch, mode=mega beat the bare session (1.12x vs 1.01x at m64); the fastest heads keep library GEMMs and
5-7 launches. All four runs passed the isolation audit.

Splitting the task into part lanes was the framework deciding the decomposition; a component that only pays once
overlapped with its neighbours cannot win alone. Lanes are now whole and independent.

## Proving it

Two measures against the bare session on the same cases and budget: the time to reach its score (at most ~1.2x its
time) and the score at fixed times (2.7 h, 5 h, 9 h, budget). Repeat runs to see variance. Then switch each
mechanism off (`mega_directions` 1 vs 2, board, verify) and drop what does not pay.
