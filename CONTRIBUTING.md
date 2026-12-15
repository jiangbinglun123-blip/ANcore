# Contribute / 参与开发

Pick one small experiment. Open an issue with your hardware or a failing test, or submit a pull request with reproduction steps. English and Chinese are welcome.

- **CPU only** — Add a batch of tokens to the routing reference. Test repeated experts across tokens and preserve each token’s output order.
- **CUDA or HIP** — Implement one tiny dense expert with fixed weights. Compare every output element to an FP32 reference and report maximum error.
- **Mixed GPUs** — Measure the same prompt in both device orders. Report driver versions, PCIe link widths, free VRAM, context depth, image size and the timing of each run.
- **Agent workloads** — Use generated UI fixtures, separate cold load from warm time to first token, and score task correctness.

Keep the portable core free of backend headers. Include a regression test for changes to slot lifetime or routing. Never submit private screenshots, prompts, tokens, model files, device serial numbers or raw environment dumps.

没有双卡也可以参与。可以先在 tests/core.cpp 增加边界测试，或用单卡实现一个能与 CPU 对照的小算子。提交性能结果时请保留慢的轮次，注明驱动、分卡方式和是否冷启动。欢迎提交失败案例与最小复现。
