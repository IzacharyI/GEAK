# Tech Lead Report: l3_mega_moe_ep8 (EP=8 MoE layer, MI300X gfx942, mode=mega)

## Summary
- **Operator**: `kernel_src/region.py:region(ctx)`, one EP=8 MoE layer per rank: top-8 of 128 experts, hidden 4096, inter 1536,
  fp8 128x128 block-scale weights, bf16 in/out. Stock runs 8 launches per rank (aiter topk + quant, mori dispatch, opus sorting x2,
  partial_transpose, ASM fmoe, mori combine).
- **Kernel type**: HIP (a custom persistent kernel `kernel_src/mega_moe.hip`, JIT-built from `region.py`). Fusion target: ONE launch.
- **Winner**: lane **kb_2**, commit `f52b184` (promoted into the workspace as `ef90679`). It is **one persistent kernel per rank**
  at every M. The later lane heads 952ec64/65e03c6/c4a91b6 build the same default device code; only off-by-default dev knobs differ.
- **Final speedup** (final `mega_ab` judge: 8 stock/cand ABBA pairs + 4 null pairs in one lease, median of per-pair ratios):
  **t32 1.676x, t64 1.809x, t128 1.933x; geomean 1.803x**, arithmetic 1.806x, ratio-of-sums 1.825x.
  The run is not workload-weighted, so the headline is the geomean. The controller's `CUMULATIVE_SPEEDUP` (1.809) is the t64 primary case.
  The null pairs stayed within 0.992-1.013.
- **Correctness**: the full UT passes (M=32/64/128, eager on 2 inputs + 256 alternating graph replays). Max rel err is
  0.0437/0.0432/0.0433, against tol 0.05 and stock's 0.0453/0.0435/0.0435.
- **Rounds**: 5. **Budget used**: 12 author turns (round 1: 4 lanes; rounds 2-5: 2 lanes each).
- Goals: GOAL t64 >= 1.70x is met (1.81x). The roadmap's floor estimate for one fused kernel was ~95-110 us at every M. The final
  kernel reaches 99/115/155 us, so it is at that floor at t32/t64. t128 is above it because of per-row GEMM work.

## Round-by-round

### Round 1 (4 lanes: two from the experience store, one fold, one written from scratch)
| lane | specialty / strategy | verified | launches | result |
|---|---|---|---|---|
| kb_1 | stored 3-launch design: fused dispatch (route + quant + P2P), GEMM1+GEMM2 kernel, int8 slot combine | **1.603x** | 3 | success; knob sweep (BPP, G1D, PF, sleeps, XC/XI, DWAIT) all neutral or slower |
| kb_2 | stored 1-launch persistent kernel + WSCAN=1 + SLEEP_SYS=3 | 1.514x | 1 | success, but behind kb_1; 13 knob arms all within ±1% or worse |
| fold1 | fold kb_1's pipeline into one launch (`fw_mega`) | 1.528x | 1 | success, 1 launch; 4-6 us behind the 3 launches at t32/t64, ahead at t128 |
| own1 | from baseline only, no knowledge (anchoring check) | 0.345x (author; not verified) | 1 | correct one launch (rel err 0.037) but ~3x slower; weights streamed at ~1 TB/s (A re-read per wave, ragged work queue) |

There was no integration step: mode=mega judges whole lanes. Round winner: kb_1 (3 launches). Bottleneck: the GEMM chain grows with M above
the ~72 us weight floor, plus a 17-26 us front (lists ready) and a ~10 us combine tail.

### Round 2 (kb_2, fold1; kb_1 and own1 idle)
| lane | strategy | verified | launches | result |
|---|---|---|---|---|
| kb_2 | coalesced x/act loads, per-pass scale preload, G1 sched barrier (1e13c80); "less in flight" (d338312); load only the row chunks a pass needs (LR=3, dcc2e01) | **1.666x** | 1 | success: 1.572/1.660/1.705; expert row-split helpers (HELP) a dead end |
| fold1 | g2 column-half split of the 2 heaviest experts at M>=128 (63c4f02); G1LDL2=3, G2DN2=1 (79d82d9) | 1.595x | 1 | success; completion-driven combine push (MG_CP) a dead end |

Round winner: kb_2, the first one-launch head ahead of the 3-launch kb_1. Bottleneck: the GEMM k-loops are limited by instruction
issue and latency (removing all G2 MFMAs gave only 1-5%), and the part is power-bound.

### Round 3
| lane | strategy | verified | launches | result |
|---|---|---|---|---|
| kb_2 | cleaner G2 k-loop + cvt-based w2 conversion (61801e8); exact G2 NG=5/6 instantiations (6ab39ac, t128 +1.8%) | 1.666x (runner 1.588/1.663/1.750) | 1 | partial; K-split of the heavy expert (KS), expert->XCD re-pairing (XP), fewer CTAs/XCD (XNB), XH all dead ends |
| fold1 | direct-write combine for m<=64 (MG_DW, 53625ee); g2 ring drain fix + v_rcp rescale (ea2f24c, t32 +3.4%, t64 +2.9%); second build for m>=128 (946a8ff, t128 +1.5%) | **1.693x** | 1 | success: 1.598/1.683/1.767; MALL warm from idle WGs (MG_IW 0.91-0.94x) a dead end |

The controller kept kb_2 as the round's best, although fold1's verified score was higher this round. Bottleneck: per-XCD/per-expert balance
was closed at all M. Only total bytes or work per call moves the time.

### Round 4
| lane | strategy | verified | launches | result |
|---|---|---|---|---|
| kb_2 | **fp8 GEMM2** (273b308: fp8 intermediate with one scale per (row, 96-feature G1 block), fp8 MFMA 16x16x32 on fp8 w2) +5.5-8%; per-M build with SS2 (1 barrier per 2 k-blocks, a63eeac); exact NG=5/7 G1 (f52b184) | **1.806x** | 1 | success: runner 1.675/1.774/1.920; compiler scheduling hooks, NBR, W1G, rescale removal all closed |
| fold1 | XCD affinity (MG_XA), MG_ROT + G1RCP (t64 1.707 runner), 32x32 g1 MFMA (dead), G1B2N (dead) | 1.693x (author 1.704) | 1 | partial; still ~4.7% behind kb_2 at t64 |

Round winner: kb_2. Bottleneck shift: with fp8 G2, G1 streams w1 at ~4 TB/s and G2 is near its HBM rate. The critical heavy G1 class is
MFMA/barrier/power-bound (G1NOBAR timing-only arm: +3%).

### Round 5 (final)
| lane | strategy | verified | launches | result |
|---|---|---|---|---|
| kb_2 | heavy-class G1 levers: G1DF, G1LT, G2THR, cross-XCD G2 help (G2X), AX2; intra-CTA K-split closed on paper | 1.806x (head unchanged; re-check 1.678/1.796/1.926) | 1 | no gain: every cut to the heavy class was zero-sum at the call end |
| fold1 | readiness-flag direct-write combine (MG_DWF, +1.6% t64), MG_PSEL xGMI ack fix (+1.2-2.3%), persistent g2 role (MG_PST +0.4%) | 1.693x (author 1.761) | 1 | success inside the lane, but still 1.2% (t64) / 4.2% (t128) behind kb_2 |

Final winner: kb_2 `f52b184` device code. The final judge measured 1.676/1.809/1.933x (8 pairs).

## Final per-test-case table
Medians of the 8 final ABBA pairs (same lease). The `baseline_timing.json` column is the analyze-phase baseline.

| case | baseline (baseline_timing.json) ms | stock in final lease ms | optimized ms | speedup (pair median) |
|---|---|---|---|---|
| t32_ep8 (M=32) | 0.16641 | 0.16700 | 0.09935 | **1.676x** |
| t64_ep8 (M=64) | 0.206265 | 0.20615 | 0.11460 | **1.809x** |
| t128_ep8 (M=128) | 0.300426 | 0.30095 | 0.15535 | **1.933x** |
| **geomean** | 0.217661 | | 0.12094 | **1.803x** |
| arithmetic mean of speedups | | | | 1.806x |
| ratio of sums (time-weighted, equal counts) | | | | 1.825x |

Launches per rank: 8 → **1** at every M.

## Key optimizations applied (kb_2 head)
1. **One persistent kernel per rank** (stored kb_2 design, re-verified). Route, quant and P2P dispatch go directly into per-expert slots on
   the destination with device-advanced epoch flags, so sorting and the transpose are gone. Each XCD runs the GEMM1 → SiLU·up → GEMM2 of its
   2 local experts, so the intermediate stays in that XCD's L2. The kernel ends with an int8 combine push and an fp32 reduce.
   Base level: 1.44/1.51/1.58x.
2. **Less in flight, fewer instructions per k-step** (1e13c80, d338312, LR=3 dcc2e01, 61801e8): coalesced x/act loads, per-pass scale
   preload, loads limited to the row chunks a pass needs, and a leaner G2 loop. Together these took it to about 1.59/1.66/1.73x. The k-loops
   are issue/latency-bound, so cutting instructions works and adding bytes in flight does not.
3. **Exact row-group instantiations** (G2 NG=5/6 in 6ab39ac, G1 NG=5/7 in f52b184): no generic-loop waste at t128 (+1-2% t128; the NG5 G1
   went from 81.6 to 72.7 us).
4. **fp8 GEMM2** (273b308, the biggest single step, +5.5% / +6.9% / +8.1%). The intermediate is fp8 e4m3fnuz with one fp32 scale per
   (row, 96-feature G1 CTA block), computed from a CTA-local amax. It is stored in MFMA lane order so that each B operand is one ds_read_b128.
   w2 is pre-shuffled (`lay=1`), so there is no fp8→bf16 VALU. The accumulator is rescaled at compile-time block boundaries. Rel err stays at
   stock level (0.0437 vs 0.0453).
5. **Per-M build** (a63eeac): the m<=64 build uses SS2, with G1 x staged 2 k-blocks per LDS buffer and 1 barrier per 2 k-blocks for NG 2..4.
   This avoids codegen that would hurt t128.
6. Idle-CTA MALL warm of w1/w2 (6 non-GEMM CTAs per XCD): worth ~2% (XNB=32 control 0.976-0.982x).

## What didn't work
- **Re-balancing work across CTAs or XCDs** (K-split of the heavy expert KS, expert row-split helpers HELP, per-call expert→XCD re-pairing XP,
  cross-XCD G2 help G2X, fold1's MG_KS): every variant was 0.88-0.99x. An XCD's total G1+G2 work sets its end time, and any rebalance that
  re-streams weights or adds joins costs more than it saves.
- **More bytes in flight / prefetch** (deeper rings AX2/XX2/XH, w1 touch prefetch WPF, W1G, MG_IW, G2PFD, EPX_NOWAIT+DWAIT): neutral or
  0.89-0.98x. The part is power- and HBM-bound.
- **Gather of x into a cached buffer** (DIRECTX, FW_XC): 0.93-0.96x. The 16x uncached re-gather is not the G1 bottleneck.
- **Barrier/LDS removal in G2** (G2D direct operand loads: 0.93x at t64) and **barrier-free G1 via LDS counters** (NBR: 0.97x).
- **Combine variants** (completion-driven push MG_CP 0.96x at t32; own-rank push DBGOWN is not a cost).
- **Compiler scheduling strategies** (SCHED/LLF): 0.975-1.004x.
- **Knob sweeps of the 3-launch kb_1** (BPP, G1D, PF, sleeps, CQ8, XC/XI): neutral or slower. FW_XI was incorrect on the first eager call
  (stale L1 lines).
- **own1 from scratch, no knowledge**: correct one launch but 0.345x after one turn. The lane was never re-planned after round 1.

<!-- dead-ends:yaml -->
```yaml
- idea: G1 K-split of the heavier expert per XCD onto idle or partner CTAs (kb_2 KS)
  measured: 0.899-0.997x at t64 (best KSR=2 KS=1 KSH=4 0.997)
  mechanism: an XCD's total G1+G2 work sets its end; moving G1 k-blocks between CTAs of one XCD does not shorten that XCD
- idea: row-split of the 3 heaviest experts onto idle-CTA helper sets (kb_2 HELP)
  measured: 0.880x t64 (T=ceil(R/2)), 0.969x (16-row rounding)
  mechanism: helped slices re-stream weights (+6-19% bytes) plus uncached heap act reads; adding weight bytes loses on a power-bound part
- idea: per-call expert->XCD re-pairing by row count (kb_2 XP)
  measured: 0.939-0.990x at t64
  mechanism: extra leader barrier and serial pass on the list critical path costs 1-3%; the swaps themselves are worth ~0
- idea: cross-XCD G2 slice help by idle CTAs (kb_2 G2X)
  measured: 0.90-0.97x at t64
  mechanism: staging act/lists in the uncached heap costs more than the balance saves
- idea: gather received x rows into an L2-cacheable buffer per expert (kb_2 DIRECTX=2, kb_1 FW_XC)
  measured: 0.954x t64 (DIRECTX), 0.93x (FW_XC)
  mechanism: the join plus the serial copy (~7 us) cost more than the 16x uncached re-reads
- idea: idle CTAs touch/warm extra w1 k-blocks early (kb_2 WPF, W1G; fold1 MG_IW)
  measured: 0.89-0.985x
  mechanism: lines do not survive until GEMM1 and the extra traffic delays list readiness; only the existing small MALL warm (~2%) pays
- idea: G2 per-wave direct operand loads with no LDS barrier (kb_2 G2D=1)
  measured: 0.932x t64
  mechanism: 4x L2 act reads per CTA (one per wave) cost far more than the barrier they remove
- idea: barrier-free G1 via per-slot LDS wave counters (kb_2 NBR)
  measured: 0.97x t64
  mechanism: spin and SALU cost exceed the barrier cost
- idea: one g1 LDS barrier per 2 k-steps in fold1 fw_mega (G1B2N)
  measured: 0.994-0.997x t64
  mechanism: kb_2's SS2 gain does not carry over to a design with separate loader waves
- idea: deeper x/act register rings or x store hoisted off the barrier (kb_2 AX2, XX2, XH)
  measured: 0.976-1.010x (noise or worse)
  mechanism: the per-stage wait is not load latency; XH adds scratch and unrolls the loop
- idea: completion-driven combine push with per-token reduce flags (fold1 MG_CP)
  measured: 0.960x t32, 0.998x t64, 1.006x t128
  mechanism: the push tail is not the t64 limit; per-wave reduce polls cost ~4.5 us at t32
- idea: compiler scheduling strategies (max-ilp, max-memory-clause, unclustered reschedule off, amdgpu trackers)
  measured: 0.975-1.004x
  mechanism: no strategy beats the default scheduler on the 256-VGPR occupancy-1 k-loops
- idea: removing fp8 G2 act-block rescales (aligning act scale to w2 128-k blocks)
  measured: 1.007x t64 upper bound from a timing-only arm (G2F8NR=2); not built
  mechanism: every implementation (128-feature G1 tile, cross-CTA amax, per-32 scales) costs more than 0.7%
- idea: deferring heavy-class G1 scale FMAs to the next k-block (kb_2 G1DF)
  measured: 0.995-1.004x at t64 (NG3 G1 57.2 -> 55.1 us but G2 29.4 -> 30.7 us)
  mechanism: zero-sum on a shared per-XCD HBM/power budget
- idea: fewer CTAs per XCD to free power headroom (kb_2 XNB=32)
  measured: 0.976/0.982/0.981x
  mechanism: the idle CTAs' MALL warm is worth ~2% and their polling costs nothing measurable
- idea: 32x32x16 fp8 MFMA for g1 (fold1 G1M32)
  measured: 0.955-0.992x at t64 (masked odd tile 0.955, ds_swizzle 0.992, two-layout G1M32=2 0.970)
  mechanism: the odd last tile (NT=1/3/5) cannot use the 32x32 layout; MFMA shape is not an energy lever here
- idea: dispatch blocks per peer (kb_1 EPX_BPP=8/32)
  measured: 0.97x (BPP=8), noise (BPP=32)
  mechanism: dispatch is not bandwidth-limited at these M
```

## Remaining levers (for a future run)
Structural changes only. (1) Start G1 before the full row lists exist: the front is still ~18 us at M=64 and only partly hidden by the
MALL warm. (2) Overlap the next call's front with this call's tail. (3) fold1's m>=128 build (PST=0, no DW) trails kb_2 by 4.2% at t128;
porting kb_2's fp8-G2 per-M ideas there is unexplored. Do not spend more time on G1 barrier or K-split variants, or on per-XCD balance.

## Artifacts
- Final patch: `final_patch.diff` (baseline → kb_2 f52b184: `kernel_src/mega_moe.hip` new, `kernel_src/region.py`)
- Optimized sources: `optimized/mega_moe.hip`, `optimized/region.py`
- Final judge log: `final/kb_2_f52b184/ab.out`; detailed evidence in `board.md` and `round_*/<lane>/`
