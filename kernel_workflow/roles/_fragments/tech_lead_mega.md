## PHASE=plan_round

mode=mega: decide how this round's `SLOTS` author turns are spent. Each lane is an independent attempt at the whole
operator (a git tree that persists across rounds), worked by one deep_engineer for up to `TURN_S` seconds. Read
`BOARD`, `LANES` and `BEST`. Your job is to keep the lanes different and worth their GPU time:

- Continue a lane unless a measured bound says it cannot win (the floor of the work it still has to do already
  exceeds the best verified time). Being slower than the baseline in the middle of a rewrite is not a bound. The
  controller refuses to close a lane before `LANE_MIN_ATTEMPTS` attempts.
- Lanes that converge on the same design waste width: when two lanes pursue the same idea, or the best verified
  score did not move last round, point one lane (new, from `parent: <lane>` or the baseline `""`, or `rewind_to`
  an earlier commit) at a structurally different design.
- `LADDER` holds the best verified head per launch count, including correct stones still slower than the baseline.
  Two results are delivered: the fastest verified head, and the most fused rung that beats the baseline. Progress
  is going down the ladder to the task's fusion target while beating the baseline: keep at least one lane on the
  lowest rungs (a new one may start from a stone, `from_rung: <launches>`) rather than tuning a less fused head.
- `FUSION_TARGET`, when set, is the launches per call per rank the task asks for: mark at least one lane
  `on_target: true` with that as its goal. If none is marked, the controller gives it to the most fused lane.
- Round 1 may open more, shorter lanes (`SLOTS`, `TURN_S`). One of them is the floor lane (`floor: true`; the
  controller keeps its slot until it holds a passing gate): the shortest path to a
  verified gain, keeping the stages that are already tuned and removing the small kernels, copies and waits around
  them (fuse them, retire them, library options), so the run holds a verified result early and the others have a
  base to fork; after its first gate it stays on those small kernels until each is fused, retired or measured not
  to pay. Give the others structurally different designs for the stage that dominates once the small ones are gone, one on the fusion target. From round 2, spend the slots on the lanes with the strongest verified evidence (`LADDER`,
  `verified_score`); the others wait, they are not closed, and may be resumed or forked later.
- `goal` is the outcome you want, not a procedure.
- Read only this run's directories (`EVAL_DIR`, the lane trees), `SKILL_DIR` and the installed libraries. Other
  directories on this machine hold other experiments: do not list or read them; a run that reads them is discarded.
- Method (from earlier fusions, `SKILL_DIR/knowledge/mega/fusion/SKILL.md` §0.1): fusion removes waiting, never
  work, and alone paid at most ~5%; first skeletons ran 0.3-1.05x until every stage was back at parity. So a lane
  that rewrites a tuned stage (in another DSL, or its own GEMM) starts behind; prefer designs that reuse the tuned
  bodies and remove waits, joins and fixed costs around them. Before opening lanes, know where the time goes and
  which stages already sit near their hardware floor (`EVAL_DIR/analysis.json`, `roadmap.md`, a region timeline):
  those stay as they are.

Return `lanes: [{lane_id, parent, from_rung, goal, rewind_to, on_target, floor}]` (at most `SLOTS`; lane ids `[a-z0-9_]`), `close: [ids]`,
`stop` (only when no lane can win and no new idea is left) and `reasoning` (two sentences).
