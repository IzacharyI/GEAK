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
| l3_moe_qwen3_235b_ep4 | same layer, EP4 | 4 | 32 experts/rank, 3 peers; **validated 2026-12-09**: 8 launches, 233 / 249 / 313 us, stock err 0.044 / 0.044 / 0.053 -> TOL 0.06 (gen_cases `tol`) |
| l3_moe_qwen3_30b_ep8 | Qwen3-30B-A3B MoE, EP8 | 8 | hidden 2048, inter 768: small GEMMs, comm/latency bound |
| l3_moe_mixtral_8x7b_ep8 | Mixtral-8x7B MoE, EP8 | 8 | 1 expert/rank, top-2, inter 14336: one large GEMM per rank |
| l3_moe_dsv3_shape_ep8 | DeepSeek-V3 routed-expert shape, EP8 | 8 | hidden 7168, 256 experts (32/rank); softmax routing, no shared expert (differs from the model) |
| l3_mega_attn (base) | Qwen3-style block, TP2 | 2 | 16 q / 2 kv per rank |
| l3_attn_qwen3_235b_tp4 | Qwen3-235B-A22B attention, TP4 | 4 | 16 q / 1 kv per rank; **validated 2026-12-09**: 13 launches, 70.6 / 120 / 291 us, err 0.027 |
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
| moe-v10b | v10 + tools (3c484fff), clean tree | l3_mega_moe_ep8 | 2026-12-08 05:57 | stopped at 3.4 h (D40) | r1 4 x 1.5 h, then 3 (r2 at 0.8 h) | 1.017x verified (d, stock region; not re-measured) | 8 | none | at 2.7 h the old machine's new mega had ~1.29x and bare CC ~1.45x (l3_mega.png); no lane beat stock with its own kernels |
| cc-ctrl1 | bare Claude Code 2.1.332 (Opus 5.5), sandboxed (D40) | l3_mega_moe_ep8 | 2026-12-08 09:38 | 1.5 h (stopped itself; 3 h allowed) | 1 session | **1.100x** t64 (1.090 / 1.054 at t32 / t128), mega_ab 8 pairs 8/8, null 0.35%; **1.086x at 40 min** | 5 | n/a | reuse ASM fmoe, fuse topk+quant and the sort stages, mori IntraNodeLL; $183 |
| moe-v11 | v11 (a6444aea): D41 method + D42 floor lane, clean tree | l3_mega_moe_ep8 | 2026-12-08 11:32 | 3.72 h (3 h + 43 min final) | r1 4 x 45 min, then 3 x 45 min | **delivered nothing** (install bug, D43); its winner comm 2250eaf re-measured **1.119x** t64 (1.110 / 1.158 at t32 / t128), 8/8, null 0.4% | 4 | none (bug) | verified best: none at 1 h, 1.0125x at 75 min, 1.0765x at 125 min, 1.118x at 156 min; own dispatch (topk+quant+push), own sort, ASM fmoe, own combine |
| moe-v12 | v12 (3a237860): width = measurement slots + 1 (EP8: 2), floor lane kept until it holds a gate, install fix | l3_mega_moe_ep8 | 2026-12-08 15:37 | 3 h incl. final (deadline 18:36, default 45-min final reserve) | 2 x 45 min per round | **void** (stopped at 1.1 h) | | | authors read moe-v10b/v11 lane trees and RUNS.md (D45); task ws36tgzz1, run wf_847e35e8-0a3 |
| cc-attn-ctrl1 | bare Claude Code 2.1.332 (Opus 5.5), sandboxed (D40), GPUs 0-3 | l3_mega_attn (TP2) | 2026-12-08 18:15 | **1.07 h** (stopped itself; 3 h allowed) | 1 session | **1.171x** m64 (1.339 / 1.081 at m8 / m256), mega_ab 8 pairs 8/8, null <=0.95% | 7 (8 at m256) | n/a | Triton qk-norm+RoPE+KV write, own Triton paged attention (80 vs ll4mi 90 us), aiter fused AR+RMSNorm+fp8 at M<=64; $75, 112 turns |
| attn-v12 | v12 + D45 (99a264d9), sealed tree in the run dir, GPUs 4-7 (2 slots) | l3_mega_attn (TP2) | 2026-12-08 18:16 | 2.3 h (final at 2.1 h; 43 min of 3 h unused, D46) | width 3 (slots 2 + 1), 45 min turns; r4/r5 2-4 min turns | **1.165x** m64 (1.330 / 1.040 at m8 / m256), mega_ab 8 pairs 8/8, null <=1.4%; delivered (343-line patch) | 7 | none (mono1 1-launch 0.58x) | verified 1.124x at 38 min, 1.164x at 76 min, nothing after; audit clean; 6.6 M subagent tokens; run wf_74d0d557-eca |
| moe-v13 | v12 + D45-D47 (73c19f12), sealed tree in the run dir | l3_mega_moe_ep8 | 2026-12-08 21:03 | stopped at 0.9 h | width 2 (EP8: 1 slot + 1), 45 min turns | **void**: no gate ran (D48) | | | floor lane 6443db6 at 1.0275x (author, 5 launches) never reached a gate: D46 called Date.now(), which a workflow lacks; run wf_11552793-0c4 |
| moe-v13b | v12 + D45-D48 (af24778c), sealed tree in the run dir | l3_mega_moe_ep8 | 2026-12-08 21:57 | 3.0 h (final at ~2.8 h) | width 2 (EP8: 1 slot + 1), 45 min turns, 4 rounds | **1.049x** t64 (1.058 / 1.029 at t32 / t128), mega_ab 6/6 pairs (2 cand runs crashed, see obs.), null <=2.0%; run's own final 1.038x | 8 | none (wsfuse 7-launch 1.015x failed its gate) | verified 1.046x at 47 min, nothing after; gain is mori IntraNodeLL + 128 blocks only; audit clean; 5.0 M subagent tokens; run wf_ecb3efe9-f46 |
| moe-v14 | v12 + D45-D50 (ab55e7e6), sealed | l3_mega_moe_ep8 | 2026-12-09 01:13 | 2.7 h (final at 1.8 h: round 3 skipped, D51) | width 2, 45 min turns, 2 rounds | **1.071x** t64 (1.085 / 1.034 at t32 / t128), mega_ab 8/8, null <=1.8%; run's own final 1.064x | 5 | 3-launch mega_front 1.047x shipped as final_fused_patch | floor_glue fused the glue (8 -> 5) in round 1: 1.051x at ~45 min, 1.062x at ~60 min; mega_front 3 launches 1.060x gated in round 2; audit clean; 3.5 M subagent tokens; run wf_5c3881a9-196 |
| cc-attn-tp4 | bare Claude Code (Opus 5.5), sandboxed, GPUs 0-3 | l3_attn_qwen3_235b_tp4 (held out) | 2026-12-09 04:14 | 3 h | 1 session | running | | n/a | earlier controls' trees and transcripts moved out of ccbare's reach first |
| attn-tp4-v14 | v12 + D45-D51 (d01ad6bd), sealed, GPUs 4-7 (1 slot) | l3_attn_qwen3_235b_tp4 (held out) | 2026-12-09 04:15 | 3 h incl. final | width 2, 45 min turns | running | | | first run on a held-out case; run wf_19ccfc75-5b6 |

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

**D40 (2026-12-08) Stop moe-v10b; measure bare Claude Code on this machine first; judge versions on 3 h.**
Evidence: at 2.7 h moe-v10b had one verified gain, 1.017x from a stock-region change, after 444 author-minutes and
1.3 M output tokens; the round-1 own-kernel lanes were all slower than stock (0.92-0.98x), and author context
reached 306K. The old machine's curves (l3_mega.png) had new mega at ~1.29x and bare CC at ~1.45x by then, but
those are another machine and stack (ROCm/aiter changed), so without a control here neither "v10 is slow" nor "this
case has less headroom here" can be told apart. Hence: (1) **cc-ctrl1**, bare CC on the same case, prompt
ENV_AND_TASK.md 5.4, 3 h; (2) from now a version is judged on its first 3 h against that control (time to first
verified gain, best verified at 1 / 2 / 3 h, final A/B re-measure), so a day holds 3-4 versions, not one; the 13 h
run is kept only for a version that leads at 3 h.
*Sandbox* (the original control ran in an image without GEAK; this machine holds GEAK, the old results and the
run trees): bare CC runs as user `ccbare` with ambient CAP_SYS_PTRACE (mori's symmetric heap needs it across
ranks; without it every rank hangs in the first barrier), from a copy of the pristine case in /work (md5 equals
the archive's). /sgl-workspace/{GEAK,geak_runs,mega,mega_runs,mega_skill_src,mega_tasks} and /root are o-rwx, the
earlier runs' /tmp scratch moved to a root-only dir, /tmp/aiter_configs and aiter's jit dir made writable. Its
baseline as ccbare: 162.1 / 200.4 / 283.8 us, root's 159.3 / 197.5 / 284.7 (within noise). Output streams to a
root-only dir; kernel_src is snapshotted every 30 s for the best-so-far curve. It loads only built-in skills and
plugins, no MCP.


**D41 (2026-12-08) v11a: the method goes into the prompts, the fusion skill into knowledge/.** Evidence from
moe-v10b's transcripts: of the eight optional `knowledge/mega/` references, agents opened one, once
(`overlap_instrument.md`); only the required `measure.md` was read (25 times, 10 agents). Optional knowledge is
not used. Meanwhile its failures match the skill's consolidated lessons (SKILL.md §0.1, distilled from six earlier
fusions): b rewrote the expert GEMM in Triton and measured 0.918x (lesson 8: a tuned stage rewritten in another
DSL loses 5-19%); b and c's first skeletons were below 1.0x and the run had no time to recover (lesson 6:
parity first); the fusion target pushed launches down before speed (lesson 2: launch count is not the cost).
Change: the skill (SKILL.md, references, tools) is installed at `knowledge/mega/fusion/`; a five-line method
paragraph enters tech_lead_mega.md and a six-line Method section deep_engineer_mega.md, generic mechanisms only,
no case numbers; the author's goal reads "speed is the goal; fewer launches is a means" (the ladder and the
on-target lane stay). *Contamination note:* the skill carries an earlier record of this MoE case (`{qwen}`,
gfx942, tuned baseline, 1.054x). MoE-main results with v11 are knowledge-assisted, not evidence about the
architecture; the case-matrix variants (other models, EP4, TP2/4/8), which the skill has no record of, are the
held-out test.

### cc-ctrl1 observations

- 11:12 UTC: bare CC **ended on its own at 11:10 (1.5 h of its 3 h)**, 184 tool calls, $183. Claimed final (its own
  same-session runs): 147.6 / **179.9** / 271.1 us vs original 160.4 / 196.8 / 284.8 = 1.09x / **1.09x** / 1.05x, 8 -> 5
  launches, correctness PASS (one of 7 runs at 0.0471 rel err, M=32 eager; fmoe's atomics). Design: one Triton kernel
  for top-8 softmax + 1x128 fp8 quant, mori IntraNodeLL (~5 us alone), one Triton kernel replacing the two
  moe_sorting kernels + partial_transpose (bit-exact vs opus), ASM fmoe and mori combine kept, buffers allocated
  once. Tried and reverted: own Triton grouped GEMM (weights 3.8 TB/s alone, ~2.7 with the gather, slower overall),
  CK 2-stage / other ASM tiles / concurrent fmoe / MALL prefetch, own P2P dispatch+combine (correct, but fmoe 20 us
  slower inside it), zero-copy combine, mori launch params (+-3 us). Its bound: ASM fmoe ~123 us at M=64 (~2/3 of
  the op). Isolation: one `ls` of four protected dirs at call 7, all "Permission denied"; nothing read. Not yet
  re-measured by the GEAK A/B (next).
- 11:55 UTC, GEAK's own final A/B (scripts/mega_ab.py, 8 ABBA pairs + 4 null pairs, root, GPUs otherwise idle) on
  its final kernel_src: correctness pass; t32 1.090x, **t64 1.100x**, t128 1.054x, every pair won, median null
  deviation 0.19-0.35%. 5 kernels per rank (topk_quant, IntraNodeLL dispatch, sort_prep, ASM fmoe, combine). Its
  40-min version (the one it reverted to after a crashing experiment at 59 min) re-measures at 1.086x t64 (4 pairs,
  4/4). It left two sweep scripts running in the background (their processes outlived it), so some of its own
  late numbers may have been measured under load; the A/B above was not.

**D42 (2026-12-08) The control beats v10 by a wide margin; v11 adds a floor lane.** Same case, this machine:
bare CC verified 1.086x at 40 min and 1.100x at 1.5 h; moe-v10b had 1.017x verified at 2.7 h. CC's path is the
skill's method without having read it: keep the tuned stage (ASM fmoe, ~2/3 of the time), remove the small kernels
and waits around it, take the library's low-latency option. v10b's lanes did the opposite (rewrite the dominant
stage) or only the last part (d: IntraNodeLL, 1.017x). What GEAK adds must be on top of that floor, not instead of
it. v11 = v11a (D41) + the tech lead's round 1 opens a **floor lane** (shortest path to a verified gain: keep tuned
stages, remove the small kernels, copies and waits around them, library options), and aims the other lanes at what
the floor cannot reach (CC's own bound: fmoe reads weights at ~2.7 TB/s), one on the fusion target. Judged on 3 h
against cc-ctrl1: verified gain by 1 h at least CC's 1.086x, and better than 1.100x by 3 h, or v11 is not worth its
cost.


### moe-v11 observations

- 12:38 UTC (1.1 h): **no verified gain yet** (cc-ctrl1 had 1.086x at 40 min). Analyze was good: a measured stage
  table (fmoe 119.7 us = 59%, five small kernels 28 us = 14%, dispatch 21, combine 32.5) and a roadmap that opens
  the floor lane as D42 intended (fold topk+quant, fold the sorts + transpose, keep fmoe) plus comm, mega1 (on
  target) and wonce (weights-once fmoe). Gates: floor 3846a41 fail (sent a measured loss: zero-copy combine +10 us,
  sort policy +33 us; it returned after 22 of its 45 min with the two real levers, the fused topk+quant and the fused
  sort, written in its `next` but not built; it never tried IntraNodeLL); wonce 0.992x fail. **GPU contention**:
  4 lanes + 4 verifies on one 8-GPU pool, >=1 request waiting 80% of the time, 3 waiting 42%; authors spent 76-86%
  of their turn inside GPU commands (wonce waited 28 of 35 min, floor 11 min waiting for 7.5 held). Audit: Analyze
  `ls`-ed the two MegaMoE expert-skill dirs (file names only, no content; same class as v10b's `wc`): not void.
  `git log` only on aiter. Author peak context 124-148K (v10b round 1: 177-250K).
- 14:07 UTC (2.6 h; round 3 of 45-min turns, deadline 14:32): verified gates by elapsed time (verify dir mtime):
  floor fail 53 min, wonce 0.992x 59, comm 0.948x 67, **mega1 PASS 1.0125x 74 min (5 launches)**, **comm PASS 1.0765x
  124 min (6 launches)**, mxcd PASS 1.045x 132 (5), mega1 0.930x 137 (3-launch rung), comm 2250eaf verifying at 147.
  Ladder: 3 -> mega1 0.930, 5 -> mxcd 1.045, 6 -> comm 1.0765, 8 -> wonce 0.992. Versus cc-ctrl1: CC 1.086x verified
  at 40 min, v11 1.0125x at 74 min and 1.0765x at 124 min; versus v10b (1.017x at 2.7 h) much better. Lanes did
  borrow from each other (comm uses mega1's sort kernel; mxcd = mega1 f16e985 + wonce's XCD-aligned block order).
  The **floor lane was not continued in round 2** (round-2 rule: slots go to lanes with verified evidence; it had a
  failed gate), so the shortest path CC took was never finished by anyone; comm and mega1 reached it from the
  other side with own dispatch/combine. GPU: held 90%, >=1 waiting 71%; per lane waiting 1.3-2.4x its held time.
  Audit unchanged (3 `ls`-only hits from Analyze; not void).
- 15:50 UTC, end: final A/Bs inside the run held comm 2250eaf at 1.1157x (8/8), mxcd 1.044x, mega1 1.014x (t128
  0.985x, below floor), yet `final_patch.diff` is empty: every install failed on `git apply --allow-empty`, which
  git 2.34 does not have (fixed in f3f4ed95 with a real-git test). Independent A/B on the pristine case (same script
  and settings as cc-ctrl1): correctness pass, t32 1.110x, **t64 1.119x**, t128 1.158x, every pair won, null
  0.34-0.41%; 4 kernels per rank (dispatch_k, sortt_kernel, ASM fmoe, combine_k). Wall 3.72 h: the 30-min final
  reserve was short by 43 min (three finalists at ~15 min each).

**D43 (2026-12-08) v11 beats the control at 3 h but not at 1 h; v12 keeps the floor lane, sizes width by
measurement capacity, and budgets the final.** Same case, same A/B: cc-ctrl1 1.100x / 5 launches (1.086x at
40 min, stopped itself at 1.5 h); moe-v11 1.119x / 4 launches (t128 1.158x vs 1.054x), but its first verified
gain came at 75 min and it passed CC only at 156 min; moe-v10b 1.017x at 2.7 h. The lanes' interaction is what
CC lacks (comm took mega1's sort kernel; mxcd = mega1 + wonce's block order), and it paid at 3 h. What cost the
first two hours: (1) the floor lane was dropped after its round-1 gate failed (round-2 slots go to verified
evidence), so CC's 40-minute path was never finished; (2) four lanes plus verifies on one 8-GPU measurement slot:
authors waited 1.3-2.4x their held time; (3) a 30-min final reserve for up to three 15-min finalists. Changes for
v12: the floor lane keeps its slot until it has a passing gate; lanes per round = measurement slots (GPUs /
gpus_per_job) + 1, capped by `mega_directions` (EP8: 2 lanes; TP2: 4 lanes); final reserve = 15 min per finalist
plus 10. And the install bug made the deliverable empty: no result counts until the delivered patch is
re-measured.

**D44 (2026-12-08) Concurrent measurements on disjoint GPUs are usable but noisier; the final stays exclusive.**
l3_mega_attn (TP2) on GPUs 0-1, six runs idle, then six while GPUs 2-7 ran the same UT in a loop
(mega_runs/interference): medians moved **-1.2% to -2.3% (faster under load)**, m64's spread rose from 0.41% to
2.52%. A systematic shift cancels inside an interleaved A/B (same load for both arms) and the gate's null pairs are
measured under the same load, so lanes on a multi-slot case may measure concurrently; the final re-measure runs when
the lanes have stopped, i.e. alone, and the control/GEAK comparisons are re-measured alone afterwards.

### moe-v12 observations

- 16:42 UTC (1.1 h): **void, stopped.** The audit found 13 reads of earlier results: Analyze listed
  `/sgl-workspace/mega_runs/` (its own run dir's parent) and ran `find . -name RUNS.md` in the GEAK main checkout; the
  floor author grepped RUNS.md for moe-v11/v10; fused_ws read moe-v10b's and moe-v11's lane trees. Before that: width
  2 as designed (floor, fused_ws), floor PASS 1.0234x at ~50 min (8 launches), GPU waiting 31% (v11: 80%).

**D45 (2026-12-08) Isolation by construction, not by deletion.** GEAK's agents run as root, so permissions do not
hold them (they did for the sandboxed control). v12 found earlier results through three openings: (1) every run's
dir sat beside the earlier runs' under `mega_runs/`; (2) the run tree's README pointed at `docs/mega/LEAN.md`, which
the tree no longer had, and the instruments (`mega_run_tree.sh`, `mega_ledger.py`) name the run logs; (3) the tree
was a git worktree, so `git log` showed the main checkout's commit messages, which carry results. Changes: the run
tree is an exported copy (`git archive`, no `.git`) without docs/mega, tests, the instruments, the MegaMoE expert
skills and any mention of the run logs, and `mega_run_tree.sh` refuses a tree that still mentions them; the run's
workflow tree lives inside its own run dir; earlier runs, controls, `/sgl-workspace/mega` (old result plots) and the
skill source move to `/root/.mega_vault`; the fragments state what a run may read; the audit flags any access to the
GEAK main checkout, the vault or `mega_tasks` (cases are copied into the run dir). Isolation of moe-v11 holds
(its hits were `ls`-only). Done 2026-12-08: vault holds `mega_runs/{20261208_moe_v10,_v10b,_v11,20261209_moe_v12,
baseline_check,interference,...}`, `cc_runs/20261208_moe_ctrl1`, `geak_runs/*` (moved with `git worktree move`),
`mega/` and `mega_skill_src/`.

### attn pair observations (cc-attn-ctrl1 vs attn-v12, same case, disjoint GPUs, concurrent; finals exclusive on GPUs 0,1)

- Result: a tie on the target (m64 1.171x vs 1.165x, inside the 1% null spread), m8 tie (1.339 / 1.330); the control
  is ahead at m256 (1.081 vs 1.040): its own Triton paged attention saves 35-40 us there, GEAK kept ll4mi. Both
  have 7 launches with the same glue (Triton q/k norm + RoPE + KV write; aiter fused AR + RMSNorm + fp8 quant).
- Time: GEAK's first verified gain at 38 min (1.124x) and its best at 76 min (1.164x); the control stopped at 64 min
  claiming 1.18x. GEAK holds a gate by 1.3 h; the control is done by 1.1 h. Nothing GEAK did after 76 min paid.
- The attention gap: GEAK's attention lane tried Triton (stalled: the compiler waits for the next tile's loads inside
  the loop; its numbers 97 us vs ll4mi 90), a token-balanced persistent version, then HIP (correct, slower). The
  control's Triton kernel (one program per seq x kv head x split, page addressing, one block-table read per page,
  register prefetch of the next page, split 256/512/2048 by M) reached 80 us. Same tools, different kernel shape.
- Waste: (1) final reserve 45 min for a 9-min final: rounds 4-5 had 17 and 2 min windows, authors ran 1.5-3 min and
  committed nothing, the run ended with 43 min unused; (2) author turns ran 10-35 min of a 45-min window (the
  persistence rule needs 30 min left to continue, so a 16-min turn ends the lane's window); (3) mono1 (fusion target)
  took 39 GPU-min and 3 gates at 0.42-0.58x.
- Measurement on the 4-GPU pool: locks held 66% of 2.75 h, a request waiting 25%; attn_stream waited 22 min
  for 15 held. Two slots relieve the queue that one slot had (moe-v11: waiting 1.3-2.4x held).

**D46 (2026-12-08) The final reserve follows the case; no round shorter than 30 min.** Reserve = twice the longest
gate measurement seen (15-45 min; 45 min before the first gate, or the configured `mega_final_reserve_s`), and a
round starts only with 30 min beyond it. On attn-v12 that is 18 min, so round 4 (62 min left at 118 min) would have
been a full 44-min round in place of two empty ones. Next candidates, not yet changed: let an author continue while
10 min (not 30) of its window remain; and put the control's attention shape on the board as method, not result
(it is in the fusion skill's spirit: reach parity stage by stage). Commit aa357bfe.

**D47 (2026-12-08) An author continues while 15 min of its window remain (was 30).** attn-v12 author turns ran 10-35
min of 45-min windows: a turn that ended after 16 min left 29 min, under the 30-min bar, so the lane sat idle while
the round waited for its slowest lane. 15 min still covers a fresh turn's re-read (2-3 min) and one build-measure cycle.

**D48 (2026-12-08) A workflow has no clock: time a gate with the run clock; a check never fails silently.** D46 timed
each gate with `Date.now()`, which a workflow script does not have (the file says so twice). Every `megaCheck` threw;
the author's `Promise.all` swallowed it, so moe-v13 ran 55 min with a 1.0275x head (5 launches) and a 0.705x
7-launch stone and no gate at all. The unit sandbox runs in node, where `Date` exists, so the tests passed. Fix: the
gate is timed by two `secondsLeft` reads; a failed check is logged; a test rejects `Date` in the mega block and one
checks that a throwing verify is logged. Lesson for this loop: a change that touches the gate path gets a 10-min
smoke run on GPUs before a measured run.

### moe-v13b observations

- Gates ran (D48 holds): 4 gates, ~7 min each, so the reserve fell to 15 min (D46) and round 4 got ~40-min windows;
  authors continued past the old 30-min bar (D47: 23 + 1 min, 20 + 6 min turns).
- Result 1.049x, below cc-ctrl1 1.100x and moe-v11 1.119x. The only gain is a mori setting (IntraNodeLL, 128 blocks)
  that cc-ctrl1 also used; no launch was cut. The ~27-29 us of small kernels around fmoe and mori (topk + quant,
  two sort passes, scale transpose; 8 -> 5 launches) that cc-ctrl1 and moe-v11 fused was never touched.
- Why: both v13 plans named that glue as the floor lane's goal. In void v13 it was the whole goal and the author
  did it (5 launches, 1.0275x author-measured at 42 min). In v13b the goal also listed library variants and mori
  knobs; the author took the knobs (gate 1.046x at 47 min), and from round 2 the lead sent the floor lane to the
  expert stage (aiter 2-stage CK, zero-copy combine), which lost or was wrong at M >= ~192. One run per version
  cannot separate a version change from this plan-level variance: v13 and v13b ran nearly the same code.
- wsfuse (fusion target): a Triton weight-stationary expert core reached 7 launches and, with a register prefetch
  of the weight stream, ~1.025x t64 / ~1.10x t128 by its author, but failed its gate at 1.015x (5/6 won, median
  under 1 + noise 2.3%).
- Final A/B: cand pairs 6 and 7 exited rc=1 back to back (base runs before and after were fine); 6 reruns of the
  candidate alone afterwards all passed at 188-190 us. mega_ab kept only the last 500 chars (teardown), so the
  cause is unknown; likely transient (it did not recur), but recorded as a risk on mori IntraNodeLL.

**D49 (2026-12-09) The floor lane stays on the small kernels after its first gate.** Tech-lead fragment: after its
first gate the floor lane stays on the small kernels around the tuned stages until each is fused, retired or
measured not to pay; the dominant stage is the other lanes' work. Evidence: moe-v13b left ~14% of t64 (27-29 us of
198) untouched for 2 h while both lanes worked on the expert stage; cc-ctrl1 and moe-v11 won with that glue.

**D50 (2026-12-09) mega_ab records the error, not the teardown.** A failed run's entry now starts with its first
lines matching Error/Traceback/fault/Timeout, then the tail.

**D51 (2026-12-09) The reserve follows the median gate, not the longest.** A gate's wall includes its wait for the
lease; a final runs alone. moe-v14's gates took 9 / 14 / 15 / 22 min (the 22 mostly queue), so D46 kept 44 min
and round 3 (72 min left at 1.8 h) was skipped by 2 min; the two finals then took 11 min each. Twice the median
(29 min) covers both finals and leaves round 3 ~43 min. Also: `test_lane_refs.py` (upstream L0) reads one name per
`const` line, so the mega schema constants are declared one per line and the author's local is `turnCap`.

### moe-v14 observations

- D49 held: the floor lane fused the small kernels in round 1 (route + quant, sort + scale transpose: 8 -> 5
  launches) and the round-2 plan kept it there (moe_buf memset: off the critical path; two sort rewrites lost).
- First 3-launch head to pass a gate on MoE (custom HIP front with routing + quant + P2P push dispatch, ASM fmoe,
  push combine spread over all xGMI links): 1.060x verified, 1.047x in the final; shipped beside the winner.
- Ranking on this case (exclusive 8-pair A/B, t64): moe-v11 1.119x, cc-ctrl1 1.100x, moe-v14 1.071x, moe-v13b
  1.049x. moe-v14 lost round 3 to D46 (fixed by D51); with ~43 more minutes the floor lane had no queued idea,
  so the gap to cc-ctrl1 (which also replaced the sort stages and used a tuned ASM kernel per M) stays open.
