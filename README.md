# TwinRoute

**One model, two GPU vendors.** An experimental C++ project for running local mixture-of-experts models across NVIDIA and AMD consumer cards. We welcome contributors with or without a GPU.

**一台电脑，两家显卡，一个模型。** 我们想让一张 NVIDIA 和一张 AMD 显卡分担同一个模型的推理工作。第一台测试机是 Windows 11 上的 RTX 4070 SUPER 12 GB 和 RX 7900 XT 20 GB。我们关心桌面 Agent 每一步要等多久，也关心输出是否正确。

## Generate text / 文本生成

[Windows CLI setup](docs/text.md) · Qwen4-35B-A3B · CUDA + HIP · 2048 tokens

提示词预填充默认每组处理 8 个 token，每个 token 独立选专家。用 `--prefill-tile 1` 可对照单行模式。旧版用户升级时需要重新构建文本桥接和配套 DLL，详见[构建说明](docs/text.md#build)。

现在可以生成文本。TwinRoute 在 CUDA + HIP 双卡上执行 40 层专家计算；其余计算图（Attention、GDN 循环状态、KV Cache、输出头）通过独立编译的 llama.cpp b13043 后端运行，默认优先放到 CUDA0，也可选择 ROCm0 或 CPU 回退。支持单轮中文问答，尚未接入视觉、桌面端或 HTTP 服务。实测入口与数据见 [文本桥接说明](docs/text.md)。

## What works today

- [Transfer slot](include/slot.hpp) orders a host-staged transfer and fences reuse. The [llama.cpp adapter](adapters/b13043.patch) supplies allocation, streams and events. The source still synchronizes before upload. This path does not implement peer-to-peer DMA.
- [MoE reference](include/moe.hpp) groups one token’s selected experts by device and combines output rows in router order. The CPU callback runs sequentially. The text bridge uses the two-queue dispatcher and a separate native top-8 router.
- [Dual-GPU experiment](gpu/README.md) runs synthetic FP32 or [real quantized Qwen4 experts](gpu/README.md#real-qwen4-expert-weights) on CUDA and HIP in one process. A persistent submission thread can drive one queue while the caller drives the other. The CPU merges results in router order.
- [Text generation](docs/text.md) is working for Qwen4-35B-A3B on both validated GGUF models. TwinRoute owns all 40 expert banks on CUDA + HIP; `--graph-device auto|cuda|rocm|cpu` selects where the llama.cpp non-expert graph runs. Smoke tests covered short QA, a 96-token explanation, a 512-token stress request, both models, and both CUDA0/ROCm0 graph paths.
- The core builds without llama.cpp or GPU drivers. **Full model inference still requires llama.cpp.** The [multi-layer benchmark](gpu/README.md#multi-layer-expert-residency) can hold all 40 backbone expert banks on two GPUs and test them independently. There is no standalone full-model loader or inference server.

## Try it without GPUs

Use CMake 3.16+ and a C++14 compiler. Run from the project root.

~~~sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
cd build
ctest -C Release --output-on-failure
~~~

The tests check buffer reuse, allocation failure, invalid inputs, and 1,000 deterministic trials of 8 routed experts out of 256. The numerical reference uses synthetic output rows.

## Try the experimental adapter

Use a separate, clean [llama.cpp b13043](https://github.com/ggml-org/llama.cpp/tree/b13043) checkout, Git and Python 3.9+. Run from the TwinRoute root. The script checks the backend file hash, adds a header and applies a patch in that checkout.

~~~sh
python adapters/apply.py ../llama.cpp
cmake -S ../llama.cpp -B build-adapter -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU=OFF -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-adapter --config Release --target ggml-base
~~~

This builds only the scheduler library. Use an isolated copy of a working b13043 dynamic-backend runtime with matching CUDA and HIP plugins. Replace only its ggml-base library. Verify both devices with llama-server --list-devices. Set GGML_HYBRID_STAGE=1 in that process environment before launch. Unset it for the baseline. Look for hybrid-stage in the logs during a split model run. GPU memory is still separate. Each destination can allocate a 4 MiB host buffer. Large transfers fall back to the original scheduler.

## Evidence and roadmap

[Measurements and limitations](docs/experiments.md) · [Contribute / 参与开发](CONTRIBUTING.md)

1. Measure the extracted adapter on mixed GPUs and check output parity with staging disabled.
2. Extend resident routing to grouped multi-token execution. Measure routing, transfer and compute under realistic load.
3. Own the model reader, quantized kernels, attention, cache and token loop in small independently tested steps. The exit test is generating from a public model with no llama.cpp or ggml library linked.

目前是早期实验版。[双卡专家实验](gpu/README.md) 可以独立读取 Qwen4 GGUF 里的量化专家，逐层检查计算结果。现已支持 40 层专家权重同时常驻双卡、显存预算规划和 AVX2 路由。完整模型推理仍依赖 llama.cpp。欢迎从复测、路由测试和单层算子开始。请把能复现的失败也记录下来，让下一位接手的人知道哪里走不通。

## License

MIT. The adapter includes context from llama.cpp. See [LICENSE](LICENSE) for attribution.
