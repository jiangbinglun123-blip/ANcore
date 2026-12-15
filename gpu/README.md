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

Worker p50 improved in these runs. Its p95 increased in two runs. Keep all three modes for replication. Quantized model weights, multi-token workloads and end-to-end integration remain open.
