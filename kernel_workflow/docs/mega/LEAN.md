# mode=mega

## Principle

A bare Claude Code session already writes, builds, measures and decides how to split a problem. mode=mega must not
do any of that for it. It adds only what one session cannot give itself, and adds each with one mechanism:

| A session lacks | Seen on MoE EP8 (MI300X) | mode=mega adds |
|---|---|---|
| Persistence | it stops once it judges the work done (1.1-1.5 h of a 3 h budget; 6-56% of 8-16 h) | lanes resumed from their own notes until the deadline |
| Trusted numbers | its readings run 1-2% optimistic and single runs are noisy | a gate in code on every new best; the delivered patch re-measured by a fixed script |
| A second opinion | one trajectory: the same structure ended at 1.58x and at 1.38x | independent whole-operator lanes, a shared board, a lead that keeps them different |
| Memory past its context | a new turn rereads everything | a lane registry (tree, head, note, next, last verdict) and the board |

The binding resource is the measurement: a multi-rank UT launch holds all of the case's GPUs (an 8-GPU case has one
measurement slot), and lanes queue for it. Width, the final reserve and the gate cadence are therefore sized to the
measurement, not to the number of ideas.

## Loop

```
Setup -> Analyze -> Benchmark (baseline only)
  -> round loop (until the deadline less the final reserve):
       plan (tech_lead: continue / open / rewind lanes, a floor lane, one lane on the fusion target)
       -> lanes in parallel, each an author session on its own git tree, taking turns until its window ends;
          every new head is gated beside the next turn and the verdict lands on the board
       -> registry + ladder + state
  -> final: finalists re-measured exclusively by scripts/mega_ab.py -> install -> final_patch.diff -> Report / Validate
  positive control runs beside round 1; no gate is trusted until it passes
```

## Mechanisms

- **Lanes.** Each lane is an independent attempt at the whole operator on its own git tree and persists across
  rounds. The lead can continue it, open a new one from a lane or from the baseline, or rewind it to a commit. A
  lane cannot be closed before `mega_lane_min_attempts`. Authors see their peers' trees, heads, notes and last
  verdicts every turn and may take their code. On MoE, lanes taking each other's code is what moved the lead (a
  sort kernel from one lane, a block order from another).
- **Width = measurement slots + 1, at most 4.** Slots = GPUs / gpus_per_job (EP8: 1 slot, 2 lanes; TP4 on 8 GPUs:
  2 slots, 3 lanes). Four lanes on one 8-GPU slot left authors waiting 1.3-2.4x the time they held the GPUs.
  `mega_directions` / `mega_r1_directions` override it.
- **Floor lane.** Round 1 opens a floor lane: the shortest path to a verified gain. It keeps the tuned stages, removes
  the small kernels, copies and waits around them, and takes the library's low-latency options. It keeps its slot
  until it holds a gate. After that it stays on the small kernels until each one is fused, retired or measured not to
  pay. A bare session's 40-minute gain came this way. Without a floor lane, GEAK's first verified gain came at
  75 min. With it, the gain came at ~45 min (8 -> 5 launches).
- **Other lanes** get structurally different designs for the stage that dominates once the small kernels are gone.
  One of them has the fusion target (`mega_fusion_target`, launches per call per rank) as its goal; the lead marks it
  `on_target`, or else the most fused lane takes it. Speed is the goal; fewer launches is a means.
- **Turns.** A round gives each lane a window (round 1 `mega_r1_turn_s`, later `mega_turn_s`, both capped by the time
  left less the final reserve). An author that stops early continues from its notes while 15 min of its window
  remain. A quick turn with no new commit ends the window. A round shorter than 30 min commits nothing, so the run
  goes to the final instead. `deadline_epoch` ends the run. A workflow has no clock: time comes from `date +%s`
  agents.
- **Gate (`megaGate`, code).** It checks correctness, the task's stated rules (a precision rule holds when the
  end-to-end error is no worse than the baseline's) and graph replay. It then requires a paired A/B against the frozen
  baseline beyond 3x the median null deviation, with at most one losing pair in five, plus the regression floors and
  launches no more than the baseline's. The verify agent collects the evidence (it reads the task's rules and the
  diff) and the code decides. `megaCalibrated` accepts the measurement only when a positive control (a device-side
  delay) lands in its band above the same noise. Lanes on a multi-slot case may measure concurrently on disjoint GPUs:
  load shifts both arms of an interleaved pair alike, and the null pairs are measured under the same load.
- **Fusion ladder.** The ladder keeps the best verified head per launch count, including correct stones still slower
  than the baseline. Lanes can start from any stone (`from_rung`). Two results ship. The fastest verified head is
  installed (`final_patch.diff`). The most fused rung that beats the baseline, when it is another head, is re-measured
  by the same script and written to `final_fused_patch.diff`.
- **Final.** Up to three finalists are re-measured by `scripts/mega_ab.py`: the task's own UT commands, one exclusive
  lease, ABBA pairs and null pairs, and a checksum line on the result. A number that fails the checksum is reread
  from the script's result file, never retyped. The reserve kept for this is twice the median gate time so far,
  15-45 min (45 min before the first gate or when `mega_final_reserve_s` is set). It uses the median, not the
  longest, because a gate's wall time includes its queue for the lease and the final runs alone.
- **Delivery is the code's.** The deliverable is the head's diff under the editable paths (Analyze's
  `modifiable_files`). The code installs it, exports `final_patch.diff` (empty when nothing held) and writes it again
  after Report; Report and the director take it as it is. On an earlier replay a 1.40x was lost when an agent
  retyped a number, and a report once delivered a lane head that had not held.
- **Lead** (tech_lead): it keeps the lanes different, worth their GPU time, and on the lowest rungs. It follows no
  procedure. The method (keep tuned stages; parity before fusion; a stage rewritten in another DSL usually loses 5-19%)
  is a short paragraph in the role fragments. The fusion skill is under `knowledge/mega/fusion/`, and `measure.md`
  states the facts a number must survive. Other `knowledge/mega/` cards are optional and, as observed, rarely opened.

## Isolation

An agent that reads earlier runs' designs or scores voids the run. GEAK's agents run as root, so isolation is built
in rather than enforced by permissions. The run tree is a `git archive` export inside the run dir
(`scripts/mega_run_tree.sh`), with no `.git`, no run logs, no instruments and no mention of them. The role fragments
state what a run may read. `scripts/mega_ledger.py` audits every run's transcripts for access to the main checkout,
the result vault or other runs. The bare-session control runs as an unprivileged user with no read access to any of
these.

## Evidence

The runs below are on 8x MI300X, each with a 3 h budget. Every score is the delivered patch re-measured alone by
`mega_ab.py` (8 ABBA pairs + 4 null pairs, median ratio at the target shape). The bare session is Claude Code (Opus
5.5) with the same task prompt, sandboxed.

| case | bare Claude Code | mode=mega |
|---|---|---|
| MoE EP8 (l3_mega_moe_ep8), t64 | 1.100x, 5 launches (stopped itself at 1.5 h; 1.086x at 40 min) | 1.119x / 4 launches (v11); 1.071x / 5 (v14; 3-launch 1.047x as the fused patch); 1.049x / 8 (v13b) |
| attn TP2 decode block, m64 | 1.171x, 7 launches (stopped itself at 1.07 h) | 1.165x, 7 launches (verified 1.124x at 38 min) |

Same-structure variance between runs is large (on MoE the same 1-kernel structure ended at 1.52 / 1.42 / 1.39x over
12 h on an earlier machine), so one run per side says little. The held-out cases (attn TP4, MoE EP4) were not used
while tuning; they are the test of whether the design holds across cases.

## Proving it

Compare against the bare session on the same cases, machine and budget, using the same final re-measure. Measure the
time to its score (target at most ~1.2x its time) and the score at fixed times (1 h, 2 h, 3 h). Repeat runs to see the
variance. Then switch each mechanism off (floor lane, board, width, ladder) and drop whatever does not pay.
