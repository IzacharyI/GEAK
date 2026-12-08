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

## Baselines on this machine

| case | small M | target M | large M | correctness | launches |
|---|---|---|---|---|---|
| l3_mega_moe_ep8 (t32/t64/t128, 2026-12-08) | 159.3 us | 197.5 us | 284.7 us | PASS, rel err 0.0435-0.0440 | 8 per rank |

MoE is ~7% faster at every M than on 2026-11-26 (172.2 / 212.3 / 303.2 us): a uniform shift from the software stack,
not noise; the original path is the same 8 kernels.

## Runs

| id | code | case | start (UTC) | wall | lanes | delivered (target) | launches | fused patch | note |
|---|---|---|---|---|---|---|---|---|---|
| moe-v10a | v10 (11143787) | l3_mega_moe_ep8 | 2026-12-08 05:42 | deadline 13 h | r1 4 x 1.5 h, then 3 x 3 h | running | | | first run of v8-v10 code; fusion target 1; expert skills off |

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
