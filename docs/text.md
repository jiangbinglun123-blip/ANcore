# TwinRoute text bridge

This is an experimental Windows x64 CLI for Qwen4-35B-A3B. TwinRoute runs the real routed and shared expert computation in all 40 backbone layers on both prefill and decode. The host uses the llama.cpp b13043 C API for tokenization, the remaining model graph, KV state, greedy sampling and detokenization. It still links against llama and ggml.

## Build

Use an x64 Visual Studio 2022 developer prompt with AVX2, CMake and Ninja. Follow [GPU prerequisites](../gpu/README.md) for the CUDA and ROCm SDK layout and runtime DLL search path. Use Python with gguf 0.19.0 and NumPy. Run from the repository root. Put a clean copy of the [b13043 sources](https://github.com/ggml-org/llama.cpp/tree/b13043) in build-text\src. The hook checks the graph source hash before editing that copy. Do not use a production checkout. This path is independent of the scheduler patch.

~~~bat
python adapters\text_hook.py build-text\src
gpu\build-text.bat
python gpu\text.py "path\to\first-shard.gguf" -p "What is 6 times 7?" -n 32
python gpu\text.py "path\to\first-shard.gguf" -n 256
~~~

The complete command rebuilds the GPU objects for real packed weights. Do not link against object files from the synthetic FP32 target. Keep both original GGUF shards together. Use an idle GPU pair. The wrapper opens the first shard read-only and passes metadata through a local pipe. CPU model mapping still needs host memory. No server or TCP port is opened.

## Usage

Wait for Ready. Type one question per line and use /exit to release the model. Each request starts with a fresh context. To run several prompts non-interactively repeat -p. The prompt and reserved output together must fit 2048 tokens. Default generation limit is 96, maximum 512. The CLI uses the Qwen4 single-turn chat format with reasoning off. No images, LoRA, tool calls, persistent chat history or production server integration.

Default placement assigns 96 routed experts to CUDA and 160 plus the shared expert to HIP per layer. The custom graph node processes prompt rows sequentially. The CPU graph may prune earlier rows in the final layer. The engine checks that each decode step visited all 40 expert banks and that every single-token pass called each bank exactly once. Counts measure layer-row evaluations, not individual experts.

## Smoke test

On Windows 11 with a Ryzen 5950X, RTX 4070 SUPER and RX 7900 XT, the AtomicChat AD-IQ4_XS model produced a 76-token Chinese explanation of sky color and then answered 6 × 7 with 42. First output in the longer request arrived after 1.57 seconds and the request took 12.38 seconds. The timer starts after loading and context setup. Startup also includes GGUF parsing, expert loading and CPU model initialization. This is a functionality check, not a controlled speed or accuracy comparison with llama.cpp.
