# TwinRoute text bridge

This is an experimental Windows x64 CLI for Qwen4-35B-A3B. TwinRoute runs the real routed and shared expert computation in all 40 backbone layers on both GPUs (CUDA for NVIDIA and HIP for AMD), on prefill and decode. The host uses the llama.cpp b13043 graph and C API for tokenization, attention, recurrent/KV state, the output head, greedy sampling and detokenization. It still links against llama and ggml.

## Build

When upgrading from TR04, start with a fresh b13043 copy in `build-text\src` and a fresh `build-text\build` directory. Keep the Python wrapper, `tr-text.exe` and patched `llama.dll` together at the same revision. TR05 changes the pipe format and the expert callback ABI.

Use an x64 Visual Studio 2022 developer prompt with AVX2, CMake and Ninja. Follow [GPU prerequisites](../gpu/README.md) for the CUDA and ROCm SDK layout and runtime DLL search path. Use Python with gguf 0.19.0 and NumPy. Run from the repository root. Put a clean copy of the [b13043 sources](https://github.com/ggml-org/llama.cpp/tree/b13043) in build-text\src. The hook checks the graph source hash before editing that copy. Do not use a production checkout. This path is independent of the scheduler patch.

~~~bat
python adapters\text_hook.py build-text\src
gpu\build-text.bat
python gpu\text.py "path\to\first-shard.gguf" -p "What is 6 times 7?" -n 32
python gpu\text.py "path\to\first-shard.gguf" -n 256
~~~

The complete command rebuilds the GPU objects for real packed weights. Do not link against object files from the synthetic FP32 target. Keep both original GGUF shards together. Use an idle GPU pair. The wrapper opens the first shard read-only and passes metadata through a local pipe. CPU model mapping still needs host memory. No server or TCP port is opened.

The non-expert graph uses llama.cpp's b13043 backend plugin for one GPU. Point `TR_GPU_RUNTIME` at a directory containing matching `ggml-cuda.dll` and/or `ggml-hip.dll`; the default is the sibling `vision\server-cuda-rocm` runtime used on the test machine. The GPU backend only runs the non-expert graph; TwinRoute's own CUDA and HIP kernels remain responsible for every expert bank. The model loader keeps expert tensors on the CPU-mapped path so the llama graph does not duplicate the quantized expert weights in VRAM.

## Usage

Wait for Ready. Type one question per line and use /exit to release the model. Each request starts with a fresh context. To run several prompts non-interactively repeat -p. The prompt and reserved output together must fit 2048 tokens. Default generation limit is 96, maximum 512. The CLI uses the Qwen4 single-turn chat format with reasoning off. No images, LoRA, tool calls, persistent chat history or production server integration.

`--graph-device` chooses where the llama.cpp non-expert graph runs:

| Value | Graph placement |
|---|---|
| `auto` (default) | Prefer `CUDA0` when the CUDA plugin is present, otherwise `ROCm0`, otherwise CPU |
| `cuda` | `CUDA0` via `TR_GPU_RUNTIME\ggml-cuda.dll` |
| `rocm` | `ROCm0` via `TR_GPU_RUNTIME\ggml-hip.dll` |
| `cpu` | Original all-CPU llama.cpp graph |

In all GPU graph modes the 40 TwinRoute expert banks still run on both CUDA and HIP. `--cut` keeps its original meaning: expert IDs below `cut` go to CUDA, IDs from `cut` onward plus the shared expert go to HIP. Default placement assigns 96 routed experts to CUDA and 160 plus the shared expert to HIP per layer. The custom graph node groups up to eight prompt rows per submission. Each row keeps its own top-eight experts and shared expert. The engine checks that each decode step visited all 40 expert banks and that every single-token pass called each bank exactly once. Counts measure layer-row evaluations, not individual experts.

## Smoke test

On Windows 11 with a Ryzen 5950X, RTX 4070 SUPER and RX 7900 XT, the AtomicChat AD-IQ4_XS model produced a 76-token Chinese explanation of sky color and then answered 6 × 7 with 42. First output in the longer request arrived after 1.57 seconds and the request took 12.38 seconds. The timer starts after loading and context setup. Startup also includes GGUF parsing, expert loading and CPU model initialization. This is a functionality check, not a controlled speed or accuracy comparison with llama.cpp.

## Batched prefill

`--prefill-tile` accepts 1 through 8 (default 8). Use 1 for a single-row baseline. Decode still generates one token at a time. The log reports `groups` across prefill and decode.

Run `python tests/prefill_gpu.py "path\to\first-shard.gguf"` with the AD-IQ4_XS model and CUDA0 graph plugin available. The test loads the model once, warms up with arithmetic, then compares greedy output across tile sizes 1 and 8 in alternating order. It checks for 42, Rayleigh scattering and the requested project code.

Time to first token in seconds on RTX 4070 SUPER + RX 7900 XT, CUDA0 graph, cut 96, 48-token output limit. Each cell shows four runs across two sessions after model loading and context creation.

| Prompt | Tile 1 | Tile 8 |
|---|---:|---:|
| Chinese sky question, 28 tokens | 0.801 / 0.790 / 0.559 / 0.571 | 0.439 / 0.386 / 0.336 / 0.331 |
| Project code retrieval, 162 tokens | 4.319 / 3.232 / 3.081 / 3.127 | 1.661 / 1.690 / 1.699 / 1.684 |

Both modes returned identical text for all three prompts. These short tests compare TwinRoute settings only. They do not establish long-context performance or a change in decode speed.

## GPU non-expert graph (first working version)

The first working GPU-graph version was tested on 2026-12-15 with the latest local Qwen4 text bridge (`9abe9f7` plus this change), `--cut 96`, 2048-token context, and the prompt `为什么天空是蓝色的？` with `-n 96`. Both models and both GPU graph backends passed generation. The expert banks always ran on both cards; only the non-expert llama.cpp graph moved.

Uncensored AD-IQ4_XS, two interleaved runs per mode:

| Non-expert graph | First token | Total 96-token time | Generated tokens/s (excluding prefill) |
|---|---:|---:|---:|
| llama.cpp CPU | 1.46 / 1.49 s | 16.01 / 16.08 s | about 6.5 |
| llama.cpp ROCm0 | 1.85 / 2.19 s | 6.52 / 7.28 s | about 16-18 |
| llama.cpp CUDA0 | 0.77 / 0.76 s | 4.40 / 4.31 s | about 27 |

Both CUDA runs produced the same coherent opening as the CPU output and stayed on the Rayleigh-scattering topic. ROCm was also coherent but diverged in wording after the opening sentence; these are greedy outputs from different floating-point kernels, not bitwise parity checks. Short deterministic checks such as `17 + 25 = ?` produced `42`.

Scheduler diagnostics (`GGML_SCHED_DEBUG=2`) for the CUDA0 graph showed 2,073 non-expert nodes on CUDA0 and only the 40 TwinRoute `MAP_CUSTOM` expert callbacks on CPU. The CUDA0 set included 10 `FLASH_ATTN`, 10 `TOP_K`, 10 `TOP_K_MASK`, 29 GDN recurrent-attention paths and the output head. ROCm0 showed the same split.

Additional checks:

- AD-IQ4_XS, CUDA0 graph, `-n 512`: prompt 40 tokens produced 512 tokens in 19.93 s with first token at 1.01 s; a second prompt in the same process produced 127 tokens in 5.32 s with first token at 0.62 s. The two requests used fresh contexts and exited cleanly.
- UD-IQ4_XS (previous model), CUDA0 graph: `北京是哪个国家的首都？` generated the correct China answer; `为什么天空是蓝色的？` generated 96 tokens in 4.38 s with first token at 0.56 s and the Rayleigh-scattering explanation.
- ROCm0 graph passed the same scheduler and generation checks on AD-IQ4_XS.
- `--graph-device cpu` preserves the original all-CPU llama.cpp graph for comparison and fallback.

These are single-machine smoke and A/B measurements, not a controlled benchmark. The 2048-token limit, single-turn CLI, and all other functional limits above remain unchanged. Moving the non-expert graph to CUDA0 measured about 3.7x higher end-to-end token throughput than the CPU graph in this smoke test; moving it to ROCm0 measured about 2.3x.
