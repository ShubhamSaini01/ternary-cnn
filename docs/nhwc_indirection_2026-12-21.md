# Removing im2col: NHWC + indirection buffer (2026-12-21)

How the ternary engine went from 3.54 ms to 2.35 ms single-threaded (0.98 → 0.48 ms at 6 threads), drawing
level with ONNX Runtime INT8 Static at 1 thread and passing it at 6, with outputs bit-identical to the previous
engine. Every number below was measured on the machine described in *Setup*, except where marked ¹.

## Result

| | v1 (NCHW im2col) | **v2 (NHWC indirection)** | ONNX Runtime INT8 Static |
|---|---|---|---|
| 1 thread | 3.540 ms (3.526–3.547) | **2.347 ms (2.342–2.354)** | 2.314 ms (2.313–2.318) |
| 6 threads | 0.984 ms (0.982–0.986) | **0.484 ms (0.484–0.488)** | 0.679 ms (0.677–0.689) |
| Peak RSS (engine init) | 49.8 MB | **34.4 MB** | — |
| Accuracy (10,000 images) | 94.46% | 94.46%, logits bit-identical | 95.43% ¹ |

- v2 vs v1: **1.51x** faster at 1T, **2.03x** at 6T.
- v2 vs ORT: **1.4% slower** at 1T, **1.40x faster** at 6T (v1 was 1.53x and 1.45x slower).

¹ From the earlier README run; ORT accuracy was not re-measured here.

## Setup

- CPU: Intel i5-13400F (6 P-cores + 4 E-cores), AVX2 + AVX-VNNI, governor `powersave`, Linux 6.8.0-149
- Compiler: g++ 11.4.0, `-std=c++17 -O3 -march=native -mavx2 -mavxvnni -fopenmp` (the repo Makefile)
- ONNX Runtime 1.23.2 (CPUExecutionProvider), Python 3.10, numpy 2.2.6
- Profilers: perf 6.8.12, Intel VTune 2025.8 (uarch-exploration, hotspots), objdump
- **Pinning:** 1T on CPU 0; 6T on CPUs 0,2,4,6,8,10 (one thread per P-core, no hyperthread pairs, no E-cores).
  ORT `intra_op_num_threads` = thread count, `inter_op_num_threads` = 1.
- **Timing:** engine 200 warmup + 2000 timed inferences, ORT 100 + 500; 3 runs each, interleaved
  (v1, v2, ORT, v1, v2, ORT, ...). Reported value: median of the 3 run medians, with min–max of the 3.
- **Correctness gate for every change:** logits for all 10,000 CIFAR-10 test images byte-compared (`cmp`)
  with v1's, at 1T and 6T.

## Step 1 — Re-measure the gap fairly

Earlier README numbers mixed unpinned runs and different dates. Pinned, same method for both:

| | Engine v1 | ORT INT8 Static | Gap |
|---|---|---|---|
| 1T | 3.566 ms (3.558–3.571) | 2.309 ms (2.300–2.310) | 1.54x slower |
| 6T | 0.986 ms (0.981–0.987) | 0.682 ms (0.674–0.685) | 1.45x slower |

Pinning changed nothing (within 0.3% of unpinned), so the gap was real.

## Step 2 — Where v1 spends its time

The dpbusd GEMM, im2col and repack are all inlined into `conv2d_ternary_from_u8`, so time was split by source
line range using a `-g` build. Three independent methods agree:

| v1, 1 thread | Engine timers | VTune hotspots | VTune uarch |
|---|---|---|---|
| dpbusd GEMM + epilogue | 67.2–67.4% | 66.3% | 65.8% |
| im2col + repack | 28.5–28.7% | 26.9% | 26.8% |

| v1 region (VTune uarch) | CPI | IPC | Retiring | Memory Bound |
|---|---|---|---|---|
| GEMM | 0.209 | 4.8 | 76.0% | 1.5% |
| im2col + repack | 0.299 | 3.3 | 55.9% | 18.7% |

The GEMM was already efficient. In absolute terms: GEMM 2.38 ms, im2col + repack 1.01 ms, conv1 FP32 0.15 ms.

## Step 3 — Ideas that did not work

Each was a scratch patch of `engine.h`, gated on bit-identical logits, timed as above.

| Idea | Hypothesis | 1T | 6T | Verdict |
|---|---|---|---|---|
| Remainder kernels for the 14-OC tail | dummy output channels waste dpbusd | +13% | +7% | Rejected: 2–4 accumulator tiles cannot hide dpbusd latency |
| Evenly sized OC tiles (12–14, no dummies) | 4–9% fewer dpbusd | +5% (GEMM +7%) | 0% | Rejected: dummy channels are not the bottleneck |
| Template 14-OC kernel (control) | — | 0% | 0% | Confirms the two rejections are real |
| Existing `fused_im2col_repack_3x3s1p1` | one pass instead of two | +4.5% | −4.2% | Wins only multi-threaded |
| Free unpacked int8 weights after packing | memory only | 0% | 0% | Peak RSS 49.7 → 40.1 MB |

Best combination of these: −4% at 6T, 0% at 1T. Tuning the NCHW GEMM was a dead end; the im2col stage had to go.

## Step 4 — Where ONNX Runtime gets its edge

**Operator profile** (ORT session profiling, 1T): QLinearConv is 97.7% of run time (2.317 ms/inference over
20 nodes). Two Transpose nodes at the graph edges show the model runs channels-last (NHWC) internally.

**Sample profile** (`perf record`, 1T): 87% of all samples fall in one address range of
`onnxruntime_pybind11_state.so`, the MLAS symmetric-quantized conv kernel.

**Disassembly** (`objdump`) of that loop vs v1's GEMM inner loop:

| Per loop iteration | MLAS ConvSym | v1 GEMM |
|---|---|---|
| Tile | 6 pixels x 16 output channels | 8 pixels x 14 output channels |
| Activations | broadcast (`vpbroadcastd`, 4 input channels of one pixel) | vector load from repacked buffer |
| Weights | vector load (16 OC x 4 IC, two `vmovdqu`) | broadcast, one per output channel |
| dpbusd between branches | 48 (K unrolled 4x) | 14 |
| Memory loads per dpbusd | 0.67 | 1.29 |
| Stack reloads in the loop | 0 | 3 |
| Data preparation | none: pointers into the NHWC input | im2col + repack, 1.01 ms |

ORT's whole conv time (2.317 ms) is about the same as v1's GEMM alone (2.38 ms). **The gap was the data
preparation, not the arithmetic.** (This also corrects Experiment 20 in the journal, which read the MLAS tile as
6 OC x 16 pixels. The operands show it broadcasts activations and loads weights, the reverse.)

Why NHWC makes im2col unnecessary: in channels-last layout the C input channels of a pixel are contiguous, so for
each kernel tap the kernel only needs a pointer to the input pixel. An *indirection buffer* stores those pointers
(6 per pixel tile per tap; out-of-image taps point to a shared zero row). It depends only on the layer shape and
the input buffer address, so it is built once and reused.

## Step 5 — Prototype one layer at a time

A standalone benchmark ran v1's real `conv2d_ternary_from_u8` and an MLAS-style NHWC kernel on all 10 distinct
ResNet-18 conv shapes, with random ternary weights and u8 inputs, comparing outputs byte for byte. Here the
indirection buffer was rebuilt on every call to keep the comparison conservative.

| Layer | count | v1 1T | NHWC 1T | 1T | 6T |
|---|---|---|---|---|---|
| 64→64 3x3 s1, 32x32 | 4 | 0.231 ms | 0.152 ms | 1.52x | 2.30x |
| 64→128 3x3 s2 → 16x16 | 1 | 0.163 | 0.074 | 2.19x | 3.09x |
| 128→128 3x3 s1, 16x16 | 3 | 0.209 | 0.141 | 1.48x | 2.23x |
| 64→128 1x1 s2 (shortcut) | 1 | 0.023 | 0.013 | 1.82x | 2.63x |
| 128→256 3x3 s2 → 8x8 | 1 | 0.121 | 0.072 | 1.69x | 2.10x |
| 256→256 3x3 s1, 8x8 | 3 | 0.204 | 0.140 | 1.45x | 1.88x |
| 128→256 1x1 s2 (shortcut) | 1 | 0.016 | 0.010 | 1.58x | 2.10x |
| 256→512 3x3 s2 → 4x4 | 1 | 0.102 | 0.077 | 1.32x | 1.61x |
| 512→512 3x3 s1, 4x4 | 3 | 0.202 | 0.154 | 1.32x | 1.53x |
| 256→512 1x1 s2 (shortcut) | 1 | 0.014 | 0.010 | 1.39x | 1.78x |
| **All 19 convs** | | **3.208 ms** | **2.168 ms** | **1.48x** | **2.04x** |

Every layer was byte-identical. Stride-2 layers gained most: v1 used its slow generic im2col there. The
compiled NHWC loop has no stack references.

## Step 6 — Port the whole engine

`Engine::forward` in `inference/src/engine.h` now:

1. Runs conv1 (FP32, 3 input channels) exactly as before, then transposes its u8 output to NHWC (64 KB).
2. Runs every ternary conv and shortcut through `conv_nhwc_indirect`:
   - 6 pixels x 16 output channels = 12 YMM accumulators; per 4 input channels: 2 weight loads,
     6 activation broadcasts, 12 `vpdpbusd`; K loop unrolled 4x.
   - Parallel over (OC block, pixel tile) with `omp for collapse(2)` inside the single per-inference parallel region.
   - Weights packed once at init as `[OC/16][tap][C/4][16 oc][4 ic]`, 64-byte aligned.
   - Indirection tables built on the first inference for each (conv, input buffer) pair, then cached.
3. Fuses the epilogues into the kernel with the same float operations, in the same order, as v1:
   shortcut → FP32; conv1 of a block → ReLU + requant u8; conv2 → + residual (u8 identity or FP32 shortcut)
   → ReLU → requant u8. This is why the logits are bit-identical rather than merely close.
4. Global-average-pools the NHWC output with an integer sum per channel (order-independent), then the FC.

Two refinements found while measuring the port:

| Refinement | Effect |
|---|---|
| Free the unpacked int8 weights and the NCHW-packed weights during init (they are only needed to build the NHWC packs) | Peak RSS 49.8 → 34.4 MB |
| 64-byte-align the packed weights | 1T 2.370 → 2.349 ms: unaligned 32-byte weight loads were splitting cache lines |

The v1 kernel (`conv2d_ternary_from_u8`) stays in `engine.h` for `main_debug` and `debug_dnnl`, which pass
`keep_reference_kernels = true` to `Engine::init` so the NCHW weights and workspaces are kept.

## Step 7 — Profile of the result

**Stage timers (1T):** conv1 + transpose 0.135 ms, ternary blocks 2.210 ms, pool + FC 0.003 ms.

**perf stat (1T, CPU 0):**

| | v1 | v2 |
|---|---|---|
| Instructions per inference | 66.9M | **37.7M** |
| IPC | 4.15 | 3.52 |
| L1D miss rate | 1.43% | 1.46% |

**VTune uarch-exploration (1T):**

| | v1 whole program | v2 whole program |
|---|---|---|
| CPI | 0.236–0.241 | 0.277 |
| Retiring | 66.7% | 58.3% |
| Back-End Bound | — | 39.6% (Core Bound 37.7%, Memory Bound 1.9%) |
| Front-End Bound | — | 1.9% |

`conv_nhwc_indirect` is 93% of CPU time (three compiler clones, one per epilogue mode, CPI 0.26–0.28).

Lower IPC and Retiring with a 1.5x speedup is not a contradiction: v2 retires 44% fewer instructions, and
nearly all that remain are `vpdpbusd`, which compete for the two VNNI-capable ports. That shows up as Core Bound.

**How close to the hardware limit?**

- Peak `vpdpbusd` throughput on this core, measured with a register-only inline-asm loop of 12 independent
  accumulators: **1.99 per cycle** (2.4G instructions in 1.205G cycles).
- Ternary convs in ResNet-18/CIFAR-10: 553.6M MACs = 17.30M `vpdpbusd` (32 MACs each) at zero waste.
  v2 issues 18.00M (4% waste from partial 6-pixel tiles, mostly the 4x4 layers); v1 issued 18.35M.
- v2 ternary blocks: 2.210 ms x 4.472 GHz = 9.88M cycles → **1.82 `vpdpbusd`/cycle = 92% of peak**.
- v1 for comparison: GEMM alone 1.73/cycle (87%), but only 1.21/cycle (61%) once im2col + repack are counted.

At peak throughput the ternary convs would take 2.02 ms, so about 0.19 ms of the 1T time is left on the table
there, plus 0.135 ms in conv1.

## What is left

- **The 1T gap to ORT (0.033 ms)** is smaller than conv1 + transpose (0.135 ms). Writing conv1's output directly
  in NHWC would remove the transpose.
- **Tile waste:** the 4x4 layers use 18 pixel slots for 16 pixels (12.5%). A 4-pixel or 8-pixel tail kernel
  could recover part of it.
- **6 threads:** v2 is 2.03x faster than v1 at 6T against 1.51x at 1T, because there are no single-threaded
  im2col phases and fewer barriers (one `omp for` per conv instead of im2col + repack + GEMM).
- **Beyond dpbusd:** with the kernel at 92% of VNNI peak, larger gains need fewer multiply instructions
  (exploiting the zero ternary weights, or a different encoding), not better scheduling.

## Reproduce

```bash
cd inference && make
E=../export
# accuracy + latency, 1 thread
OMP_NUM_THREADS=1 taskset -c 0 ./build/ternary_infer $E/ternary_resnet18.bin $E/static_scales.json $E/cifar10_test.bin 200 2000
# latency only (QUICK_TEST limits the accuracy pass), 6 threads, one per P-core
QUICK_TEST=1 OMP_NUM_THREADS=6 taskset -c 0,2,4,6,8,10 ./build/ternary_infer $E/ternary_resnet18.bin $E/static_scales.json $E/cifar10_test.bin 200 2000
# hardware counters
OMP_NUM_THREADS=1 QUICK_TEST=1 taskset -c 0 perf stat -e cycles,instructions ./build/ternary_infer $E/ternary_resnet18.bin $E/static_scales.json $E/cifar10_test.bin 100 2000
```
