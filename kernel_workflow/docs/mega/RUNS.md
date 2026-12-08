# mode=mega run log

Every run of mode=mega gets a row here (and its decisions below), committed when the run starts and again when it
ends. The earlier log (`mega_log`: DECISIONS D1-D35, RUNS, FACTS) was lost with its machine on 2026-12-07; what
survived is in `LEAN.md` (evidence tables) and the commit messages.

## Machine (from 2026-12-08)

8x MI300X (gfx942), ROCm 7.2.0, torch 2.9.1+rocm7.2.0, triton 3.6.0, aiter d9e5ef7c (0.1.20.dev12), mori f7e6ac68.
This differs from the 2026-11-26 setup the earlier numbers came from (ROCm 7.2.4, torch 2.11, aiter 581579ab,
mori f39fa765): absolute times are not comparable, only same-machine ratios. Cases: `kf_vs_cc_ut` package
(`l3_mega_moe_ep8`, `l3_mega_attn`), unchanged.

Models (checked against the Hugging Face configs, 2026-12-08): `l3_mega_moe_ep8` is exactly the Qwen3-235B-A22B MoE
layer (hidden 4096, moe_intermediate 1536, 128 experts, top-8). `l3_mega_attn` is a Qwen3-style block (qk-norm, NeoX
RoPE, GQA, head_dim 128; hidden 4096, 32 q / 4 kv heads) that matches no released model: Qwen3-235B-A22B has 64 q
heads, Qwen3-30B-A3B hidden 2048, Qwen3-8B 8 kv heads. Closest: Qwen3-235B-A22B attention with half the q heads.

## Case matrix (stability across patterns)

An architecture tuned on one or two cases can fail on the next, so mode=mega is judged on a matrix of patterns.
`scripts/mega_cases/gen_cases.py` derives variants from the two kf_vs_cc_ut UTs (same judge and original path,
shapes from the models' Hugging Face configs, every text an author reads rewritten); they live in
`/sgl-workspace/mega_tasks/variants/` and stay `validated: false` until their baseline has run.

| case | pattern | GPUs | what changes vs the base case |
|---|---|---|---|
| l3_mega_moe_ep8 (base) | Qwen3-235B-A22B MoE, EP8 | 8 | 16 experts/rank, top-8 |
| l3_moe_qwen3_235b_ep4 | same layer, EP4 | 4 | 32 experts/rank, 3 peers |
| l3_moe_qwen3_30b_ep8 | Qwen3-30B-A3B MoE, EP8 | 8 | hidden 2048, inter 768: small GEMMs, comm/latency bound |
| l3_moe_mixtral_8x7b_ep8 | Mixtral-8x7B MoE, EP8 | 8 | 1 expert/rank, top-2, inter 14336: one large GEMM per rank |
| l3_moe_dsv3_shape_ep8 | DeepSeek-V3 routed-expert shape, EP8 | 8 | hidden 7168, 256 experts (32/rank); softmax routing, no shared expert (differs from the model) |
| l3_mega_attn (base) | Qwen3-style block, TP2 | 2 | 16 q / 2 kv per rank |
| l3_attn_qwen3_235b_tp4 | Qwen3-235B-A22B attention, TP4 | 4 | 16 q / 1 kv per rank |
| l3_attn_qwen3_235b_tp8 | same, TP8 | 8 | 8 q / 1 kv per rank, kv heads replicated |
| l3_attn_qwen3_30b_tp2 | Qwen3-30B-A3B attention, TP2 | 2 | hidden 2048 |
| l3_attn_qwen3_32b_tp4 | Qwen3-32B attention, TP4 | 4 | hidden 5120, 16 q / 2 kv per rank |

Next pattern: MoE under TP (every rank holds every expert's slice of inter, tokens replicated, all-reduce instead of
dispatch/combine) needs its own reference and original path, not only new constants.

## Baselines on this machine

| case | small M | target M | large M | correctness | launches |
|---|---|---|---|---|---|
| l3_mega_moe_ep8 (t32/t64/t128, 2026-12-08) | 159.3 us | 197.5 us | 284.7 us | PASS, rel err 0.0435-0.0440 | 8 per rank |

MoE is ~7% faster at every M than on 2026-11-26 (172.2 / 212.3 / 303.2 us): a uniform shift from the software stack,
not noise; the original path is the same 8 kernels.

## Runs

| id | code | case | start (UTC) | wall | lanes | delivered (target) | launches | fused patch | note |
|---|---|---|---|---|---|---|---|---|---|
| moe-v10a | v10 (11143787) | l3_mega_moe_ep8 | 2026-12-08 05:42 | stopped at 0.7 h | r1 4 x 1.5 h | **void** | | | Analyze read LEAN.md/RUNS.md (earlier runs' designs and scores); its roadmap's 4 lanes mirror MoE v9 r1 (D38) |
| moe-v10b | v10 + tools (3c484fff), clean tree | l3_mega_moe_ep8 | 2026-12-08 05:57 | deadline 13 h | r1 4 x 1.5 h, then 3 x 3 h | running | | | rerun of v10a from `geak_runs/moe-v10b`; sampler + ledger + audit |

## Decisions

Numbered from D36 (D1-D35 were in the lost log; D30 and D33 are quoted in LEAN.md and the commits).

**D36 (2026-12-08) v10's 3 lanes after round 1 lack evidence; measure before keeping or reverting.** v10 set
`mega_directions` 3 from a recollection (too few lanes). The evidence on record points the other way: one lane kept
the 8 GPUs busy more than half the time, and authors spent 50-60% of tool time on GPU measurement (LEAN.md, arch
note). moe-v10a keeps 3 so the contention can be measured. Revert to 2, or make measurement cheaper first, if in
round 2 a request waits for the GPU locks more than ~30% of the time or authors' GPU commands are mostly queueing.

**D37 (2026-12-08) Instruments, not guesses.** `scripts/mega_gpu_sampler.py` samples who holds and who waits for
the GPU locks every 5 s from outside the run (`/proc/locks` plus the gpu_lock.sh processes and their cwd), and
`scripts/mega_ledger.py` turns the workflow transcripts and the samples into one ledger: per role and lane the
agent time, model calls, peak context tokens, output tokens and GPU-command time; per requester the GPU time held
and waited. Every run from moe-v10a on gets one, and claims about time, context or contention cite it.

### moe-v10a observations

- 06:05 UTC (23 min in), ledger: the 4 round-1 authors start at ~44K context tokens (system + role file +
  fragment + inputs) and reach 78-124K within 3 min of reading (aiter fused_moe, mori, the run's roadmap).
- Analyze writes a 53 KB prescriptive `roadmap.md` ("Lever 1..6b") that the authors read first. Hypothesis: it
  costs ~13K tokens per turn and pulls the round-1 lanes toward the same levers, against the aim of structurally
  different designs. Judge after round 1 from how different the four lanes' designs are.
- Each deadline read (`secondsLeft`) is an agent call with ~42K context: 6 in the first 10 min. Small but pure
  overhead.
- Isolation check: an author read `~/.claude/projects/<session>/tool-results/` (Claude Code's spill file of its
  own roadmap) and gemm1x grepped `knowledge/learned` (gfx950 cards of other workloads). Neither holds this case's
  results; nothing void. The spill directory is shared with the parent session, so a large result-bearing output
  in the parent session could land there: keep such output out of the parent session while a run is live.

**D38 (2026-12-08) moe-v10a is void; runs start from a clean tree.** The ledger's audit found Analyze
(`tech_lead:analyze`, 05:43) reading `docs/mega/LEAN.md` and `RUNS.md`. LEAN.md held this case's earlier results,
including the four round-1 designs of MoE v9 with their scores (added in v9's commit, a mistake). The roadmap it
wrote lays out four lanes that mirror them (1 kernel on target, own GEMM, own P2P with few launches, plus a precision
lane), and every author read the roadmap first. By the isolation rule the run cannot be scored; it was stopped at
0.7 h, before any verify. Fix: `scripts/mega_run_tree.sh <commit> <dest>` makes a detached worktree per run without
RUNS.md and LEAN.md, and the run's `workflow_dir` points there. This also keeps development in the main checkout
from changing a live run, which reads its role files and knowledge at every agent start. The audit now also flags
the MegaMoE expert skills and the mega_fusion expert workflow, which carry targets for MegaMoE.

### moe-v10b observations

- 07:18 UTC (1.35 h in, round 1 of 4 lanes x 1.5 h): lanes a_persistent (one persistent kernel, on target),
  b_expert_gemm (own Triton expert GEMM on mori's recv layout), c_comm_fused (own HIP front + combine, 4 launches),
  d_overlap_stock (stock components: mori IntraNodeLL dispatch, prefetch probes). No gate verdict yet (first verify,
  c_comm_fused fff044a, running); best author claim d 1.017x at t64. Author peak context 177-248K tokens within
  ~65 min. Audit: Analyze ran `wc -l` on the main checkout's RUNS.md (a line count, no content): not void, but it
  shows agents find the main checkout through the worktree's .git pointer, so the audit stays necessary.
- ~~GPU starvation~~ **retracted 08:00 UTC: sampler artifact.** The 07:18 claim (b and c held the GPUs 0 of 57 / 46
  min, the lock taken by polling rather than in arrival order) came from two sampler bugs: a holder below
  `timeout N bash gpu_lock.sh` (b used that wrapper in 7 of 9 requests, c in 6 of 9) was counted as waiting, and a
  waiter's own `request_<id>.lock` flock (gpu_lease.py's liveness proof) was counted as a GPU hold. gpu_lease.py
  already serves pool requests oldest-first (`_is_request_turn`). Both bugs are fixed and covered by
  tests/test_mega_sampler.sh, which fails on the old logic; sampling restarted at 08:00 (gpu_samples_v2.tsv).
  What the first 116 min still show (request counts and rocm-smi use do not depend on the split): at least one
  request outstanding 88% of the time, two or more 75%, 2.8 on average; mean GPU use 41%, above 5% in only 52% of
  samples. Demand exceeds one measurement at a time, and a lease does not keep the GPUs busy (process start,
  compile, distributed init inside the lease).
- The roadmap again sketches one-kernel / expert-GEMM / comm lanes, now without LEAN.md in reach: that split follows
  from the problem, so v10a's contamination probably did little to its lane choice (it stays void by rule).
- 08:41 UTC (2.7 h in; round 2 since 07:52, lanes a, b, c; d paused after its author wrote "stock levers are
  exhausted at about 1.02x"). Round-1 gates: d_overlap_stock ea3bb54 **PASS 1.0168x**, 8 launches (stock region,
  mori IntraNodeLL); c_comm_fused fff044a fail 0.975x, 5 launches; b_expert_gemm 372cbd1 fail 0.918x, 8 launches;
  a_persistent sent nothing (a882a06, one Triton kernel per rank, work in progress, on target). Ladder: 8 -> d
  1.017x (beats), 5 -> c 0.975x (does not). Author peak context 177-250K in round 1, **260-306K** in round 2 (still
  rising mid-turn). Audit: the known 05:58 `wc` hit only, not void.
- Round-2 GPU (fixed sampler, 43 min): held 89%, >=1 waiting 75%. Held / waiting min: a 16.2 / 8.0, b 5.2 / 20.2,
  c 16.4 / 15.5. Per request, wait median / max: a 1.2 / 1.9, b 2.8 / 4.8, c 1.2 / 5.2 min; hold median: a 1.3,
  b 0.8, c 1.9 min. Authors spend 47-68% of their round-2 turn inside GPU commands (wait + run). **GPU use inside
  leases 21%; 59% of held samples show <5% use.** No lane starves; b waits most because its holds are short and it
  queues behind a's and c's longer ones.

**D39 (2026-12-08, pending round 2) The 8-GPU measurement is the binding resource.** The starvation half
was an artifact (above) and the FIFO fix already exists. Still open, decided on round-2 samples (3 lanes, fixed
sampler): per-lane wait per request and its tail, and GPU use inside leases. Candidates, smallest first: (1) a
lease cap so one multi-arm script cannot hold the GPUs for long; (2) cheaper measurement that keeps the process
warm across arms (the resident measurement service, after its concurrent-lane stress test); (3) width back to 2
only if waits, not idle leases, dominate. The 41% use suggests (2) matters more than (1).

*Round-2 reading (08:41):* contention is real (waiting ~ held for a and c, 4x held for b), but the GPUs are idle
for most of each lease (21% use). The capacity loss is inside leases, not in lane count, so the next step is
(2): first split a lease's time into start / import / distributed init / compile / measure (a timing wrapper in
gpu_lock.sh, no agent change), then keep what is fixed warm. Width stays at 3 until that is measured; (1) waits.
**D36** (3 lanes): kept for now; the evidence above says the cost of width comes from idle leases, so judge it
again after warm measurement, not before.

