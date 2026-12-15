"""Generate a single-token Qwen4 expert fixture in memory, and verify on both GPUs."""
import argparse
import struct
import subprocess
from pathlib import Path

import gguf
import numpy as np

D, H = 2048, 512
MODES = {("IQ4_XS", "IQ4_XS", "Q4_K"): 0, ("Q5_K",)*3: 1, ("Q8_0",)*3: 2}


def fixture(tensors, layer, seed, scale):
    prefix = f"blk.{layer}.ffn_"
    def get(name):
        return tensors[prefix + name + ".weight"]

    def router(name, shape):
        t = get(name)
        if t.tensor_type.name != "F32" or t.data.shape != shape:
            raise ValueError(f"unsupported router {t.name}")
        return t.data.astype(np.float64)

    x = np.random.default_rng(seed).standard_normal(D).astype("<f4")
    logits = router("gate_inp", (256, D)) @ x
    ids = np.argsort(-logits, kind="stable")[:8]
    p = np.exp(logits[ids] - logits[ids[0]])
    shared = 1 / (1 + np.exp(-(router("gate_inp_shexp", (D,)) @ x)))
    factors = np.append(scale*p/p.sum(), shared).astype("<f4")
    print("layer", layer, "experts", ids.tolist(), "shared gate", round(shared, 5), flush=True)
    refs, blocks, layouts = [], [], []
    for eid in [*ids, None]:
        arrays, types, raw = [], [], []
        for part, shape in (("gate", (H, D)), ("up", (H, D)), ("down", (D, H))):
            t = get(part + ("_shexp" if eid is None else "_exps"))
            expected = shape if eid is None else (256, *shape)
            if tuple(t.shape[::-1]) != expected:
                raise ValueError(f"unsupported shape {t.name}")
            types.append(t.tensor_type.name)
            data = t.data if eid is None else t.data[eid]
            raw.append(data.tobytes())
            arrays.append(gguf.dequantize(data, t.tensor_type).astype(np.float64))
        mode = MODES[tuple(types)]
        layouts.append(mode)
        blocks.append(struct.pack("<I", mode) + b"".join(raw))
        g, u, down = arrays
        gate = g @ x
        refs.append(down @ ((gate / (1 + np.exp(-gate))) * (u @ x)))
    print("modes", layouts, flush=True)
    refs.append(factors @ np.stack(refs))
    return b"TR01" + x.tobytes() + factors.tobytes() + np.asarray(refs, "<f4").tobytes() + b"".join(blocks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--layers", nargs="+", type=int)
    group.add_argument("--all", action="store_true", help="check all 40 backbone layers")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exe", type=Path, default=Path("build-gpu/tr-real.exe"))
    args = ap.parse_args()
    r = gguf.GGUFReader(str(args.shard), mode="r")
    tensors = {t.name: t for t in r.tensors}
    key = r.fields.get("qwen4exp.expert_weights_scale")
    scale = float(key.contents()) if key else 1.0
    print("router scale", scale, flush=True)
    examples = {}
    for i in range(40):
        name = f"blk.{i}.ffn_gate_exps.weight"
        if name in tensors:
            examples.setdefault(tensors[name].tensor_type.name, i)
    print("first layers by gate type", examples, flush=True)
    layers = list(range(40)) if args.all else args.layers or list(examples.values())
    if not layers:
        raise ValueError("expected a Qwen4 expert shard")
    if len(layers) > 40 or not all(0 <= i < 40 for i in layers):
        raise ValueError("select up to 40 backbone layers in [0, 39]")
    with subprocess.Popen([str(args.exe.resolve())], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        proc.stdin.write(struct.pack("<I", len(layers)))
        for layer in layers:
            proc.stdin.write(fixture(tensors, layer, args.seed, scale))
            proc.stdin.flush()
            result = proc.stdout.readline()
            if not result:
                raise RuntimeError(f"GPU check failed on layer {layer}")
            print(result.decode().strip(), flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("GPU process failed")


if __name__ == "__main__":
    main()
