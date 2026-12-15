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

GPU kernels decode IQ4_XS gate/up with Q4_K down, all-Q5_K, or all-Q8_0 directly during dot products. Expert slots are packed consecutively with a 32-bit mode tag per slot. The host resolves slot IDs to offsets before submitting a batch. Input and accumulation use FP32. The test checks every element of nine individual rows and the weighted output against NumPy with FP64 accumulation and FP32 reference storage. Per-element tolerance is 2e-5 + 2e-4 times the reference magnitude.

For each layer, 60 warmup calls precede 100 measurements per mode. The timer covers dispatch through host reduction. It excludes GGUF access, CPU routing, reference calculation, allocation and initial weight transfer. The summary reports medians of the per-layer percentiles. Each layer is an independent experiment. There is no attention, residual path, PLE, MTP, vision, LoRA or text generation. This test does not measure a complete model or establish parity with a particular inference server.

### Local reproduction, RTX 4070 SUPER + RX 7900 XT

Independent per-layer checks on Windows 11, CUDA 12.4 and ROCm 10.2, seed 42. Times below are medians across 40 per-layer p50 timings in microseconds. The last column is the median of 40 paired percentage reductions, not a ratio of aggregate timings.

| First shard | Serial | Overlap | Worker | Worker reduction |
|---|---:|---:|---:|---:|
| AtomicChat AD-IQ4_XS | 696.30 | 405.80 | 386.50 | 44.77% |
| UD-IQ4_XS | 694.00 | 403.60 | 374.05 | 45.05% |

Both runs checked 8 selected experts out of 256 and a shared expert per layer. Worker p50 was lower than serial on all 40 layers of each model in these runs. Maximum absolute merged error was 2.861e-6 (AD) and 1.907e-6 (UD). The largest individual error was 1.526e-5. Clock states and background activity were uncontrolled. These numbers compare schedules inside TwinRoute only.

## Resident routing

Run from the project root with the build environment above. The AVX2 flag targets machines that support it. Omit the flag for a portable scalar build. The default build never probes CPU features at runtime.

~~~bat
set TR_CPU_FLAGS=/arch:AVX2
gpu\build.bat real
python gpu\resident.py "path\to\first-shard.gguf" --layer 3 --tokens 64
~~~

Each trial loads **one layer**. All 256 routed experts are divided by global expert ID at the indicated cut. IDs below the cut go to CUDA. Both GPUs hold a copy of the shared expert. The layer uploads once per placement. Subsequent requests send a hidden state and offsets for active experts, then read back rows for weighted reduction on CPU. The mapping allows all eight routed experts and the shared branch to execute on one GPU.

Inputs are independent synthetic hidden states, not text. The Python side reads the original quantized matrices and computes independent NumPy references. C++ verifies every top-8 ID and compares scalar and vectorized router weights. Both use double-precision accumulation. The standalone routing test alternates evaluation order. The GPU test alternates forward and reverse mode order with two warmup and eight measured passes through the input set. Every result is checked against the reference. Times exclude model loading and reference computation.

| Mode | Timed work |
|---|---|
| serial | Precomputed picks, sequential queues, shared expert on HIP |
| fixed | Precomputed picks, concurrent queues, shared expert on HIP |
| adaptive | Precomputed picks, concurrent queues, shared expert goes to CUDA when it has fewer than four active routed experts |
| route+fixed | Recompute scores, top-8 softmax and shared gate on CPU, then execute fixed mode |

### Example measurements

Ryzen 5950X, RTX 4070 SUPER, RX 7900 XT, Windows 11. AtomicChat AD-IQ4_XS layer 3, 64 inputs, seed 42, 186 distinct routed experts. Scalar vs AVX2 standalone router p50 was 401.9 vs 52.9 microseconds. Maximum absolute output error was 8.345e-7. Times below are p50 / p95 in microseconds, with 512 samples per mode per placement.

| CUDA / HIP expert count | Weight MiB CUDA / HIP | Serial | Fixed | Adaptive | Route+fixed |
|---|---|---|---|---|---|
| 77 / 179 | 128.3 / 294.1 | 494 / 590 | 386 / 474 | 381 / 464 | 469 / 567 |
| 102 / 154 | 168.9 / 253.4 | 486 / 586 | 377 / 460 | 369 / 456 | 454 / 560 |
| 128 / 128 | 211.2 / 211.2 | 479 / 572 | 354 / 452 | 348 / 432 | 432 / 550 |

The shared placement heuristic was slower than fixed placement in earlier runs. Its benefit is uncertain. Cuts were tested in ascending order and device clocks were uncontrolled. These counts do not correspond to a whole-model layer split. The test covers neither a complete transformer block nor text generation.

## Multi-layer expert residency

Use the same Windows SDK setup and Python dependencies as the single-layer test. Start with an idle machine and a local first shard that contains all expert tensors. The commands below use an AVX2-capable CPU. Omit the set command for scalar routing.

~~~bat
python tests\placement.py
python gpu\stack.py "path\to\first-shard.gguf" --layers 40 --plan
python gpu\stack.py "path\to\first-shard.gguf" --layers 40 --plan --budget-mib 7000 12000
set TR_CPU_FLAGS=/arch:AVX2
gpu\build.bat stack
python gpu\stack.py "path\to\first-shard.gguf" --layers 4 --tokens 2
python gpu\stack.py "path\to\first-shard.gguf" --layers 40 --tokens 2 --cut 96
~~~

The planner reads tensor sizes without starting a GPU process. An explicit cut assigns IDs below it to CUDA and the remaining IDs plus the shared expert to HIP. The default is 96. With two weight budgets and no explicit cut, the planner chooses the feasible boundary nearest 128. The budgets exclude device contexts, workspace and unrelated model components. The native loader checks free memory before reserving the banks and again before each device allocation. It allows an additional 1 GiB per device plus scratch space. This is a point-in-time check, not a reservation against competing processes.

Python reads GGUF metadata and creates independent CPU references from deterministic hidden states using seed + layer index. It passes tensor offsets, router weights, test inputs and expected results to the native executable. C++ reads packed matrices directly from the same read-only shard, interleaves each bank and uploads it once. Host staging is released after each upload. The shard handle is closed before timing. All banks remain allocated until the last sweep. One persistent CUDA submission thread follows the current layer. The calling thread drives HIP.

For each input, a sweep visits all requested expert banks in order. Each bank receives its own synthetic hidden state. The test compares every top-8 ID and every output component against the CPU reference. A sweep sums timed intervals including CPU routing, dispatch, uploads of activations and offsets, GPU execution, row downloads and reduction. It excludes validation, reference construction and loading. Two warmup passes precede ten measured passes, alternating serial and concurrent submission order. With two inputs, each mode has 20 sweep samples.

These are independent expert evaluations. Outputs do not feed the next layer. The experiment does not implement a full transformer, KV cache or autoregressive generation.

### 40-bank measurements

Windows 11, Ryzen 5950X with AVX2, RTX 4070 SUPER and RX 7900 XT. Same 96/160 split on both runs, two inputs per bank, seed 42. Each run used one shard. Loading time covers the C++ weight read, packing and device allocations after CPU references and device initialization. Timing varies with clock state, storage cache and competing applications.

| Shard | Weight MiB CUDA / HIP | Load s | Serial p50 / p95 ms | Worker p50 / p95 ms | Max absolute error |
|---|---:|---:|---:|---:|---:|
| AtomicChat AD-IQ4_XS | 6660 / 11228 | 14.63 | 41.081 / 58.543 | 26.763 / 28.163 | 1.91e-6 |
| UD-IQ4_XS | 6240 / 10528 | 14.25 | 39.563 / 43.456 | 25.485 / 28.518 | 2.87e-6 |

The comparison is between two schedules inside TwinRoute. The small input set does not exercise every possible routing pattern.
