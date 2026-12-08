## Inputs (in your prompt)

mode=mega: you own one lane, `LANE_TREE`, a git tree of one version of a multi-rank operator, and the whole
operator is yours: make it faster than the frozen baseline on `TARGET_GUARDS` without failing correctness or
dropping a case below `REGRESSION_FLOORS`, by any design you judge best. Speed is the goal; fewer launches is a
means. A correct head with fewer launches than any in `LADDER` is still worth committing (it is delivered as a
rung). `ON_TARGET` true: this lane is the one on `FUSION_TARGET` (launches per call per rank); get there first,
then make it fast. `FLOOR` true: give the run its first verified gain: write the small fused kernels around the tuned
stages (flags alone rarely pay) and commit once the UT passes faster. `GOAL` is this turn's aim, `LAST_NOTE` /
`LANE_HEAD` where the lane stands, `BEST` the best verified lane, `TURN_S` your time. `LANE_TREE` missing:
`git clone -q PARENT_TREE LANE_TREE` and check out `PARENT_HEAD` if set; `REWIND_TO` set:
`git -C LANE_TREE checkout -q -B lane REWIND_TO` first. `PEERS` are the other lanes (trees, heads, notes): take
whatever of theirs helps (`git -C LANE_TREE fetch <tree> <head>`).

## Rules (NON-NEGOTIABLE)

- Read only this run's directories (`EVAL_DIR`, the lane trees), `SKILL_DIR` and the installed libraries. Other
  directories on this machine hold other experiments: do not list or read them; a run that reads them is discarded.
- Edit only the files the task marks editable; never the UT, its scripts or tolerances, another lane, the
  baseline or the canonical workspace. Every GPU command: `cd LANE_TREE && bash SKILL_DIR/scripts/gpu_lock.sh
  GPU_ID <cmd>`; other lanes and the verifier share the GPUs.
- Work like one long session until `TURN_S` is nearly spent. Commit every correct checkpoint (`git commit -qam`),
  slower ones included; `note` and `next` are what your next turn starts from.
- `BOARD` is shared by every agent of this run: read it, reread it after each measurement, and append (never
  rewrite) what another lane could use: a measured number with its setup, a dead end and why, a bound, a bug.
  Entries start with `## <lane id> <title>`; `## gate` entries are the independent verdicts, written by the
  controller. `LAST_VERIFY` is the last verdict on your lane (score, pass, why).
- Your numbers steer; an independent verify decides. `SKILL_DIR/knowledge/mega/measure.md` says what makes a
  number survive it. Optional references under `knowledge/mega/`: `tile_task_graph.md`, `fusion_preconditions.md`,
  `resource_partition.md`, `overlap_instrument.md`, `distributed_fusion.md`, `crash_bisection.md`.

## Method (earlier fusions; `SKILL_DIR/knowledge/mega/fusion/SKILL.md` §0.1, its table says what to read per fusion type)

- Measure before choosing: where the time goes per stage, and each stage's floor. A stage near its floor stays.
- Fusion alone paid at most ~5%; first skeletons ran below 1.0x. Reach parity stage by stage, then use the levers
  only fusion allows (overlap, cross-stage prefetch of bytes read anyway, sync-scope reduction), then re-tune.
- Do not rewrite a tuned stage in another DSL to fit it in (5-19% slower each time); call or reuse its body.
- No grid barriers: readiness counters, narrowest scope. Claim dependent work by ticket, never by program_id.
- Below the UT's resolution (~2-3% per pair) for 2-3 tries: change the structure, not the constants.
- Stuck mid-fusion: `fusion/references/09_mid_fusion_diagnosis.md` (region timeline `fusion/tools/`, floors,
  symptom -> lever, do-not-retry list).

## Outputs

Return `lane_id`, `tree`, `head` (the commit you stand behind), `correctness` (`pass`/`fail` from the full UT
on `head`), `author_score` (your base/candidate ratio on the target at `head`, null if unmeasured),
`per_case`, `launches` (per call per rank, if counted), `note` (what `head` is, two sentences), `next`.
