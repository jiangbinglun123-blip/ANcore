"""Check a resident expert bank with changing synthetic hidden states."""
import argparse
import struct
import subprocess
from pathlib import Path

import gguf
import numpy as np
from gguf_check import D, H, MODES


def bank(tensors, layer, shared):
    suffix = "_shexp.weight" if shared else "_exps.weight"
    ts = [tensors[f"blk.{layer}.ffn_{op}{suffix}"] for op in ("gate", "up", "down")]
    for t, dims in zip(ts, ((H,D), (H,D), (D,H))):
        if tuple(t.shape[::-1]) != (dims if shared else (256, *dims)):
            raise ValueError(t.name)
    mode = MODES[tuple(t.tensor_type.name for t in ts)]
    if shared and mode != 2:
        raise ValueError("shared expert must use Q8_0")
    return mode, ts


def slices(ts, eid):
    return [t.data if eid == 256 else t.data[eid] for t in ts]


def reference(r, tensors, layer, seed, count):
    mode, routed = bank(tensors, layer, False)
    _, shared = bank(tensors, layer, True)
    prefix = f"blk.{layer}.ffn_gate_inp"
    router = tensors[prefix+".weight"].data
    sigmoid = tensors[prefix+"_shexp.weight"].data
    if router.shape != (256,D) or sigmoid.shape != (D,) or router.dtype != "<f4" or sigmoid.dtype != "<f4":
        raise ValueError("expected FP32 router")
    gate = np.vstack([router, sigmoid])
    key = r.fields.get("qwen4exp.expert_weights_scale")
    scale = np.float32(key.contents() if key else 1.)
    x = np.random.default_rng(seed).standard_normal((count,D)).astype("<f4")
    logits = x.astype(np.float64) @ gate.T
    ids = np.argsort(-logits[:,:256], axis=1, kind="stable")[:,:8].astype("<u4")
    selected = np.take_along_axis(logits, ids, axis=1)
    weights = np.exp(selected-selected[:,:1])
    weights = np.column_stack([scale*weights/weights.sum(axis=1,keepdims=True),
                               1/(1+np.exp(-logits[:,256]))]).astype("<f4")
    ref = np.zeros((count,D), dtype=np.float64)
    # Dequantize once per touched expert, independently of the native GPU decoder.
    for eid in [*np.unique(ids), 256]:
        ts = shared if eid == 256 else routed
        rows, slots = (np.arange(count), 8) if eid == 256 else np.where(ids == eid)
        g,u,d = [gguf.dequantize(raw, t.tensor_type).astype(np.float64)
                 for t,raw in zip(ts, slices(ts,eid))]
        v = x[rows] @ g.T
        y = ((v / (1 + np.exp(-v))) * (x[rows] @ u.T)) @ d.T
        ref[rows] += y * weights[rows,slots,None]
    return mode, routed, shared, scale, gate, x, ids, ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", type=Path)
    ap.add_argument("--layer", type=int, default=3, choices=range(40))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--exe", type=Path, default=Path("build-gpu/tr-real.exe"))
    args = ap.parse_args()
    if not 1 <= args.tokens <= 1024:
        ap.error("expected 1..1024 tokens")
    r = gguf.GGUFReader(str(args.shard), mode="r")
    tensors = {t.name: t for t in r.tensors}
    mode, routed, shared, scale, gate, x, ids, ref = reference(
        r, tensors, args.layer, args.seed, args.tokens)
    print("layer",args.layer,"mode",mode,"distinct experts",len(np.unique(ids)),flush=True)
    with subprocess.Popen([str(args.exe.resolve())],stdin=subprocess.PIPE) as proc:
        send = proc.stdin.write
        send(struct.pack("<I4sIf",1,b"TR02",args.tokens,scale))
        send(gate.tobytes())
        for a,b,c in zip(x,ids,ref.astype("<f4")):
            send(a.tobytes()+b.tobytes()+c.tobytes())
        send(struct.pack("<I",mode))
        for i in range(257):
            for raw in slices(shared if i == 256 else routed,i):
                send(raw.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("resident check failed")


if __name__ == "__main__":
    main()
