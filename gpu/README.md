# CUDA + HIP single-token experiment

This optional Windows microbenchmark needs no model, llama.cpp or ggml. It runs one synthetic mixture of SwiGLU experts. It does not measure text generation or screenshot latency.

## Build

Use an x64 Visual Studio developer prompt at the repository root. Set CUDA_PATH and HIP_PATH to the SDK roots. The build expects the ROCm Windows SDK layout with lib/llvm/amdgcn/bitcode. Put the corresponding runtime DLL directories on PATH. The defaults target an RTX 4070 SUPER and an RX 7900 XT. Set TR_CUDA_ARCH and TR_HIP_ARCH for different devices before building.

~~~bat
gpu\build.bat
build-gpu\tr-gpu.exe
~~~

Each runtime uses device 0. The process allocates about 12 MiB of resident weights per GPU plus scratch buffers and driver contexts. Use an idle machine for timing.

## How to read the result

The fixture has 16 resident FP32 experts, 8 per card, with 8 active per token. Width is 512 and intermediate size is 256. Inputs, picks and weights are synthetic. The kernels fuse gate and up projections with SiLU and multiplication, then run the down projection. Each device returns unweighted rows to pinned host memory. The CPU restores the routing order and applies weights. There is no direct cross-vendor GPU copy.

The benchmark compares all 512 output elements with a CPU reference using double dot-product accumulators. An absolute error over 1e-5 or a nonfinite value fails the check. Splits are 0/8, 1/7, 7/1, 8/0 and 4/4. Only 4/4 is timed. The benchmark skips 60 warmup calls and interleaves 200 samples per mode in forward and reverse order.

- Serial waits for each queue before submitting the next.
- Overlap submits both from the calling thread before waiting.
- Worker uses a persistent thread for CUDA and the caller for HIP. Independent submissions allow concurrency. Actual kernel overlap requires a profiler to verify.

Time includes planning, staging, execution, synchronization and merging. It excludes device initialization and uploading weights. For a new queue, both submit and finish must be noexcept. A failed submit must leave no outstanding references. Finish must drain all pending work on success and failure. Each worker accepts a single producer and one outstanding job.

## Initial observations

Windows 11, RTX 4070 SUPER and RX 7900 XT, CUDA 12.4 and ROCm 10.2. Maximum absolute error was 8.94e-8. A separate inference service was resident and active during this series. These are noisy observations, not an isolated benchmark. Values are p50 / p95 in microseconds.

| Run | Serial | Overlap | Worker |
|---|---:|---:|---:|
| 1 | 1231 / 3267 | 1146 / 3200 | 1064 / 2398 |
| 2 | 1358 / 3483 | 1327 / 2906 | 1232 / 3715 |
| 3 | 1138 / 2544 | 1116 / 3126 | 1131 / 3166 |
| 4 | 1132 / 6350 | 1224 / 5982 | 858 / 5989 |

Worker p50 improved in these runs. Its p95 increased in two runs. Keep all three modes for replication. See below for the separate quantized experiment. Multi-token workloads and end-to-end integration remain open.

## Real Qwen4 expert weights

From the same developer prompt and SDK setup, run the following from the repository root. The Python reader was tested with gguf 0.19.0 and NumPy 2.3.4. Pass a local first shard containing the expert matrices. No weights are shipped. The original FP32 build remains available via gpu\build.bat without arguments.

~~~bat
gpu\build.bat real
python gpu\gguf_check.py "path\to\first-shard.gguf" --layers 0 3
python gpu\gguf_check.py "path\to\first-shard.gguf" --all > build-gpu\real.log
python gpu\summarize.py build-gpu\real.log
~~~

The reader opens the shard read-only. For each layer it uses the same deterministic synthetic 2048-element input (change with --seed), the real router matrix, top-8 normalized softmax and a separate sigmoid gate for the shared expert. It streams nine packed expert slices and independent CPU reference outputs over stdin. Only the reference calculation materializes dense weights on CPU. CUDA receives the first four ranked experts, HIP the next four plus the shared expert. This assignment is for testing, and does not simulate permanent placement of all experts.

GPU kernels decode IQ4_XS gate/up with Q4_K down, all-Q5_K, or all-Q8_0 directly during dot products. Expert slots are padded to the maximum Q8_0 size. Input and accumulation use FP32. The test checks every element of nine individual rows and the weighted output against NumPy with FP64 accumulation and FP32 reference storage. Per-element tolerance is 2e-5 + 2e-4 times the reference magnitude.

For each layer, 60 warmup calls precede 100 measurements per mode. The timer covers dispatch through host reduction. It excludes GGUF access, CPU routing, reference calculation, allocation and initial weight transfer. The summary reports medians of the per-layer percentiles. Each layer is an independent experiment. There is no attention, residual path, PLE, MTP, vision, LoRA or text generation. This test does not measure a complete model or establish parity with a particular inference server.

### Local reproduction, RTX 4070 SUPER + RX 7900 XT

Independent per-layer checks on Windows 11, CUDA 12.4 and ROCm 10.2, seed 42. Times below are medians across 40 per-layer p50 timings in microseconds. The last column is the median of 40 paired percentage reductions, not a ratio of aggregate timings.

| First shard | Serial | Overlap | Worker | Worker reduction |
|---|---:|---:|---:|---:|
| AtomicChat AD-IQ4_XS | 696.30 | 405.80 | 386.50 | 44.77% |
| UD-IQ4_XS | 694.00 | 403.60 | 374.05 | 45.05% |

Both runs checked 8 selected experts out of 256 and a shared expert per layer. Worker p50 was lower than serial on all 40 layers of each model in these runs. Maximum absolute merged error was 2.861e-6 (AD) and 1.907e-6 (UD). The largest individual error was 1.526e-5. Clock states and background activity were uncontrolled. These numbers compare schedules inside TwinRoute only.
