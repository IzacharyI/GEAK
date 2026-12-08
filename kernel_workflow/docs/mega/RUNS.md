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
