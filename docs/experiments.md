# Transfer experiment 001

The initial inline scheduler prototype predates extraction into TwinRoute. These measurements describe that prototype only. The extracted adapter compiled on Windows and listed both GPUs. Model validation after extraction is pending.

Windows 11, RTX 4070 SUPER + RX 7900 XT, b13043, Qwen4-35B-A3B IQ4_XS, layer split 30/70, no CPU experts, physical batch 256, K q5_0 and V q4_0. Both arms used the same official CUDA plugin with an FP16 vector attention fallback and the same custom HIP plugin.

Run each arm in a fresh process, in order off, on, on, off. Set GGML_HYBRID_STAGE to 0 or 1. Substitute the local model path.

~~~sh
llama-bench -m MODEL.gguf -dev CUDA0/ROCm0 -sm layer -ts 30/70 -ngl 99 -ncmoe 0 -b 2048 -ub 256 -ctk q5_0 -ctv q4_0 -fa on -lm mlock -p 0 -n 96 -d 2048 -r 5 -o json -v
~~~

| Stage | Mean generated tokens/s | Five samples |
|---|---:|---|
| off | 70.92 | 80.9328, 69.1278, 69.0504, 67.8503, 67.6501 |
| on | 75.06 | 85.7498, 75.7469, 71.8691, 71.1842, 70.7311 |
| on | 75.46 | 85.8097, 77.3794, 71.5500, 71.3718, 71.2075 |
| off | 74.97 | 85.9817, 75.7701, 71.3364, 71.1037, 70.6463 |

The mean difference was +3.2%, but the reversed pair differed by only +0.7%. No stable speedup established. A separate synthetic screenshot check produced matching text and 190 staged copies. It did not exercise full-context decoding or real desktop control.
