"""Plan resident Qwen4 layers and feed offsets plus independent references to tr-stack."""
import argparse
import struct
import subprocess
from pathlib import Path

import gguf
import numpy as np
from resident import bank, reference
from placement import choose


def plan(tensors, layers, cut, budgets):
    per_slot = shared_bytes = 0
    for layer in range(layers):
        _, routed = bank(tensors, layer, False)
        _, shared = bank(tensors, layer, True)
        per = 4 + sum(int(t.n_bytes) for t in routed)//256
        extra = 4 + sum(int(t.n_bytes) for t in shared)
        per_slot += per
        shared_bytes += extra
    return choose(per_slot, shared_bytes, cut, budgets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", type=Path)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=2)
    ap.add_argument("--cut", type=int)
    ap.add_argument("--budget-mib", type=int, nargs=2, metavar=("CUDA", "HIP"),
                    help="weight-only budgets; without --cut aim for 128/128 within budgets")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--exe", type=Path, default=Path("build-gpu/tr-stack.exe"))
    args = ap.parse_args()
    if not (1 <= args.layers <= 40 and 1 <= args.tokens <= 32):
        ap.error("expected layers 1..40, tokens 1..32, cut 1..255")
    r = gguf.GGUFReader(str(args.shard), mode="r")
    tensors = {t.name:t for t in r.tensors}
    budgets = [v*2**20 for v in args.budget_mib] if args.budget_mib else None
    try:
        args.cut, sizes = plan(tensors, args.layers, args.cut, budgets)
    except ValueError as e:
        ap.error(str(e))
    print("layers",args.layers,"cut",args.cut,"weight MiB CUDA/HIP",
          *(round(s/2**20, 2) for s in sizes),flush=True)
    if args.plan:
        return
    # Prepare references before reserving VRAM. The native process reads
    # packed tensors from the shard directly, without a second dense copy.
    data = bytearray(struct.pack("<4sIII", b"TR03",args.layers,args.tokens,args.cut))
    for layer in range(args.layers):
        mode, routed, shared, scale, gate, x, ids, ref = reference(
            r, tensors, layer, args.seed+layer, args.tokens)
        data.extend(struct.pack("<If6Q",mode,scale,*(int(t.data_offset) for t in routed+shared)))
        data.extend(gate.tobytes())
        for a,b,c in zip(x,ids,ref.astype("<f4")):
            data.extend(a.tobytes()+b.tobytes()+c.tobytes())
        if (layer+1)%5==0:
            print("CPU references",layer+1,flush=True)
    subprocess.run([str(args.exe.resolve()), str(args.shard.resolve())], input=data, check=True)


if __name__ == "__main__":
    main()
