# Ternary ResNet-18 Inference Engine

A custom C++ ternary CNN inference engine for CIFAR-10, targeting Intel AVX-VNNI (Raptor Lake and newer). Achieves **12.5x model compression** vs FP32 and **3.2x smaller** than ONNX INT8.

**Author:** Shubham Saini

## Quick Start

```bash
# Build the inference engine
cd inference
make

# Export model weights (requires trained model)
python export/calibrate_and_export.py

# Run inference (50 warmup, 200 measurement runs, 6 threads)
export OMP_NUM_THREADS=6
./inference/build/ternary_infer export/ternary_resnet18.bin export/static_scales.json export/cifar10_test.bin 50 200
```

## Inference checks

Run `bash inference/tests/check.sh` on Linux with AVX2, FMA, GCC and OpenMP.
GitHub Actions runs this on pull requests and pushes to main. It builds the
production binary and checks the NHWC kernel against a scalar reference for
1×1 and 3×3 convolutions, partial tiles and both residual formats. The
sanitized test uses an AVX2 substitute for the ternary dot product. CPUs
with AVX-VNNI also run the native kernel with one and two threads.

For a full regression check on AVX-VNNI hardware, run
`bash inference/tests/check.sh --accuracy` with the Quick Start exports in
place. It requires at least 9,446 correct predictions on 10,000 CIFAR-10
images. The model and test binaries are excluded from Git, so this step
runs locally.

## Results

Benchmarked on Intel i5-13400F (Raptor Lake), AVX2 + AVX-VNNI, Linux x86_64, g++ 11.4.0, ONNX Runtime 1.23.2.
Latency is the median of 3 runs, each pinned with `taskset` (1T: CPU 0; 6T: one thread per P-core, CPUs 0,2,4,6,8,10).
Engine: 200 warmup + 2000 timed runs per run. ONNX Runtime: 100 warmup + 500 timed runs, `intra_op_num_threads` = thread count.

| Method | 1-Thread | 6-Thread | Accuracy | Model Size |
|--------|----------|----------|----------|------------|
| PyTorch FP32 ¹ | 11.27 ms | 5.11 ms | 95.54% | 44.69 MB |
| ONNX INT8 Dynamic ¹ | 4.38 ms | 2.54 ms | 95.48% | 11.23 MB |
| ONNX INT8 Static | 2.31 ms | 0.68 ms | 95.43% | 11.23 MB |
| C++ Ternary Engine, NCHW im2col (v1) | 3.54 ms | 0.98 ms | 94.46% | 3.56 MB |
| **C++ Ternary Engine, NHWC indirection (current)** | **2.35 ms** | **0.48 ms** | **94.46%** | **3.56 MB** |

¹ Earlier measurement (April 2026), not re-run with the pinned method.

The current engine is 1.51x (1T) and 2.03x (6T) faster than v1, within 1.4% of ONNX Runtime INT8 Static
single-threaded and 1.40x faster at 6 threads. Its logits are bit-identical to v1 on all 10,000 test images,
and peak memory dropped from 49.8 MB to 34.4 MB.
How we got there, with profiles: [docs/nhwc_indirection_2026-12-21.md](docs/nhwc_indirection_2026-12-21.md).

## Project Structure

```
train/              # PyTorch training scripts
models/             # Model definitions (ResNet-18 FP32 + ternary)
export/             # Binary weight export and calibration
inference/          # C++ inference engine (AVX-VNNI)
benchmarks/         # Latency, accuracy, and memory benchmarks
docs/               # Optimization journal, presentations
```

## Technical Details

- **Ternary weights:** 2-bit I2_S packing (4 weights per byte)
- **VNNI acceleration:** `_mm256_dpbusd_epi32` micro-kernel, 6 pixels x 16 output channels (12 YMM accumulators), K loop unrolled 4x
- **No im2col:** NHWC activations + an indirection buffer (pointers to input pixels per kernel tap), built once per layer; the kernel reads the input in place
- **INT8-resident pipeline:** Activations stay in INT8 between layers (no FP32 intermediates)
- **Fused epilogues:** dequant + bias (+ residual) + ReLU + requant written straight to the next layer's NHWC buffer
- **Parallelism:** OpenMP over (output-channel block, pixel tile) pairs, one parallel region per inference
- **Reference path:** the earlier NCHW im2col + spatial-packed 14-OC GEMM (`conv2d_ternary_from_u8`) is kept for the debug tools

## Build Requirements

- C++17 compiler with AVX-VNNI support
- OpenMP
- Python 3.10+ with PyTorch (for training and export)
- ONNX Runtime (for comparison benchmarks)

Compiler flags: `-std=c++17 -O3 -march=native -mavx2 -mavxvnni -fopenmp`

## Build Commands

```bash
cd inference
make                # Builds main ternary engine
make 4bit           # 4-bit variant (experimental)
make 4bit-dpbusd    # 4-bit nibble-packed dpbusd variant
```

Output binaries are placed in `inference/build/`.

## How to Run

### Training

```bash
pip install -r requirements.txt
python train/train_ternary.py      # Train ternary ResNet-18
python train/train_fp32.py         # Train FP32 baseline
```

### Export

```bash
python export/calibrate_and_export.py  # Export weights and calibrate INT8 scales
```

### Inference

```bash
# Usage: ternary_infer <model.bin> <scales.json> [test_data] [warmup] [runs]
./inference/build/ternary_infer export/ternary_resnet18.bin export/static_scales.json export/cifar10_test.bin 50 200
```

### Controlling Thread Count

```bash
export OMP_NUM_THREADS=6
./inference/build/ternary_infer export/ternary_resnet18.bin export/static_scales.json export/cifar10_test.bin 50 200
```

### Benchmarks

```bash
# Full engine comparison (all 3 C++ engine variants)
./benchmarks/benchmark_all_engines.sh [threads] [warmup] [runs]
# Example: ./benchmarks/benchmark_all_engines.sh 6 50 200

# Unified benchmark (PyTorch + ONNX + C++ comparison)
python -u benchmarks/benchmark_all.py

# Thread scaling sweep
python benchmarks/thread_sweep.py

# Compare vs ONNX Runtime
python benchmarks/benchmark_vs_onnx.py
```

## VTune Microarchitecture Profile

Every optimization was driven by Intel VTune profiling. Key progression:

| Optimization | Latency (1T) | CPI | Retiring | What VTune Showed |
|-------------|-------------|-----|----------|-------------------|
| Naive dpbusd | 79 ms | 0.294 | 54% | Port 6 saturated — horizontal reduction shuffles |
| Spatial packing | 9.7 ms | 0.208 | 72% | Split loads 6% → 1%, port pressure balanced |
| + im2col specialized | 5.4 ms | — | — | im2col was 30% of time, per-element bounds checks |
| + INT8 shortcuts | 4.9 ms | — | — | FP32 shortcut convs were 20% of forward pass |
| + 14-OC unrolled GEMM | 3.96 ms | 0.179 | 82% | MLAS disassembly: register-only accumulators |
| NCHW final (v1, 1T) | 3.71 ms | 0.248 | 71.4% | GEMM near-peak, im2col is remaining bottleneck |
| **+ NHWC indirection, no im2col (1T)** | **2.35 ms** | **0.277** | **58.3%** | Core Bound 37.7%, Memory Bound 1.9%: VNNI ports at 92% of measured peak |

Latencies in this table were measured as each step landed; the last row uses the pinned method above (v1 re-measures at 3.54 ms that way).

**Current engine (1T):** 37.7M instructions/inference (v1: 66.9M), IPC 3.52. The ternary convs issue 18.0M
`vpdpbusd` per inference at 1.82 per cycle; a register-only loop on this core peaks at 1.99 per cycle.
Lower IPC and Retiring than v1 are expected: almost every remaining instruction is a dpbusd competing for two ports.

**v1 VTune state (1T):**
- GEMM kernel: CPI = 0.179, Retiring = 82%, 256-bit VNNI uOps = 25.8%
- Memory Bound: 7.1% (activations fit in L1/L2 at CIFAR-10 scale)
- Backend Bound: 23.2%, Front-End Bound: 12.4%

**v1 6T VTune state:**
- CPI = 0.440, Retiring = 53.4%, Memory Bound = 22.0%
- OMP barriers: 23% of CPU time (libgomp spin-wait, ~57 syncs/inference)

## Documentation

- **[Inference Pipeline](docs/inference_pipeline.md)** -- Data flow diagram, dpbusd kernel, memory layout, threading model ([visual HTML version](docs/inference_pipeline.html))
- **[NHWC indirection write-up](docs/nhwc_indirection_2026-12-21.md)** -- the path from 3.54 ms to 2.35 ms: profiles, disassembly, failed attempts, results
- `docs/optimization_journal.md` -- 21 experiments with before/after measurements
- `docs/presentation.html` -- Slide deck
- `docs/engine_architecture.html` -- Engine data flow and design decisions
