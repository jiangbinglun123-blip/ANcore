"""Add an opt-in Qwen4 FFN callback to a private b13043 source copy."""
from pathlib import Path
import hashlib
import sys

path = Path(sys.argv[1]) / "src/models/qwen4exp.cpp"
s = path.read_text(encoding="utf8")
target = "ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {"
if "tr_bind_ffn" in s:
    raise SystemExit("Already patched")
if hashlib.sha256(s.encode("utf8")).hexdigest() != "5a7b41cc694ac1f5af1798f91f363c53f60e5a2d68e00552b107f19257a4a2a9":
    raise SystemExit("Unexpected Qwen4 graph, use a clean b13043 checkout")
if s.count(target) != 1:
    raise SystemExit("Expected a clean b13043 Qwen4 graph")
hook = r"""
// Bind once before constructing a context. Single model, CLI process only.
using tr_fn = void (*)(int, const float *, float *);
static tr_fn tr_ffn = nullptr;
extern "C" __declspec(dllexport) void tr_bind_ffn(tr_fn fn) {
    tr_ffn = fn;
}
static void tr_apply(ggml_tensor * dst, const ggml_tensor * src, int ith, int, void * user) {
    if (ith != 0) return;
    GGML_ASSERT(src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src->ne[0] == 2048 && src->ne[2] == 1 && src->ne[3] == 1);
    GGML_ASSERT(src->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    for (int64_t i=0; i<src->ne[1]; ++i) {
        tr_ffn(int(reinterpret_cast<intptr_t>(user)),
            reinterpret_cast<const float *>(static_cast<const char *>(src->data)+i*src->nb[1]),
            reinterpret_cast<float *>(static_cast<char *>(dst->data)+i*dst->nb[1]));
    }
}

"""
branch = """
    if (tr_ffn && il >= 0 && il < 40 && model.layers[il].ffn_gate_inp) {
        return ggml_map_custom1(ctx0, cur, tr_apply, 1, reinterpret_cast<void *>(intptr_t(il)));
    }
"""
path.write_text(s.replace(target, hook+target+branch),encoding="utf8")
