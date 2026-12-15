"""Experimental Qwen4 text generation with TwinRoute experts and a GPU non-expert graph."""
import argparse
import codecs
import os
from pathlib import Path
import struct
import subprocess
import sys

import gguf
from resident import bank, D


def metadata(path, cut, limit):
    reader = gguf.GGUFReader(str(path), mode="r")
    ts = {t.name:t for t in reader.tensors}
    key = reader.fields.get("qwen4exp.expert_weights_scale")
    scale = float(key.contents()) if key else 1.0
    data = bytearray(struct.pack("<4sII", b"TR05", cut, limit))
    for i in range(40):
        mode, routed = bank(ts, i, False)
        _, shared = bank(ts, i, True)
        name = f"blk.{i}.ffn_gate_inp"
        gate = ts[name+".weight"].data
        extra = ts[name+"_shexp.weight"].data
        if gate.shape != (256,D) or extra.shape != (D,) or gate.dtype != "<f4" or extra.dtype != "<f4":
            raise ValueError("invalid Qwen4 router")
        data.extend(struct.pack("<If6Q",mode,scale,*(int(t.data_offset) for t in routed+shared)))
        data.extend(gate.tobytes())
        data.extend(extra.tobytes())
    return data


def request(proc, question, tile):
    prompt = ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
              "<|im_start|>user\n"+question+"<|im_end|>\n"
              "<|im_start|>assistant\n<think></think>").encode()
    proc.stdin.write(struct.pack("<II",len(prompt),tile)+prompt)
    proc.stdin.flush()
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    while True:
        header=proc.stdout.read(4)
        if len(header)!=4:
            raise RuntimeError(f"engine exited {proc.wait()}")
        size=struct.unpack("<I",header)[0]
        if not size:
            print(decoder.decode(b"", final=True), flush=True)
            break
        piece=proc.stdout.read(size)
        print(decoder.decode(piece),end="",flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard",type=Path)
    ap.add_argument("-p","--prompt",action="append")
    ap.add_argument("-n",type=int,default=96)
    ap.add_argument("--cut",type=int,default=96)
    ap.add_argument("--graph-device",choices=("auto","cuda","rocm","cpu"),default="auto",
                    help="device for the llama.cpp non-expert graph (default: auto)")
    ap.add_argument("--prefill-tile",type=int,choices=range(1,9),default=8,
                    help="prompt rows per dual-GPU submission (default 8, scalar 1)")
    args=ap.parse_args()
    if not 1<=args.cut<=255 or not 1<=args.n<=512:
        ap.error("cut 1..255, generation limit 1..512")
    exe=Path(__file__).resolve().parents[1]/"build-text/build/bin/tr-text.exe"
    runtime=Path(os.environ.get("TR_GPU_RUNTIME") or
                 str(Path(__file__).resolve().parents[2]/"vision"/"server-cuda-rocm")).resolve()
    if args.graph_device=="auto":
        graph_device=("CUDA0" if (runtime/"ggml-cuda.dll").is_file() else
                      "ROCm0" if (runtime/"ggml-hip.dll").is_file() else "")
    else:
        graph_device={"cuda":"CUDA0","rocm":"ROCm0","cpu":""}[args.graph_device]
    env=os.environ.copy()
    env["TR_GPU_RUNTIME"]=str(runtime)
    env["PATH"]=str(runtime)+os.pathsep+env.get("PATH","")
    if graph_device:
        env["TR_GRAPH_DEVICE"]=graph_device
    else:
        env.pop("TR_GRAPH_DEVICE",None)
    print("Loading Qwen4 + TwinRoute...",file=sys.stderr,flush=True)
    header=metadata(args.shard,args.cut,args.n)
    with subprocess.Popen([str(exe),str(args.shard.resolve())],cwd=exe.parent,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env) as proc:
        proc.stdin.write(header)
        proc.stdin.flush()
        if proc.stdout.read(4) != bytes(4):
            raise RuntimeError(f"startup failed ({proc.wait()})")
        graph_label={"CUDA0":"llama.cpp CUDA0","ROCm0":"llama.cpp ROCm0","":"llama.cpp CPU"}[graph_device]
        print(f"Ready. TwinRoute CUDA + HIP experts | {graph_label} graph | 2048 tokens",file=sys.stderr)
        if args.prompt:
            for question in args.prompt:
                request(proc,question,args.prefill_tile)
        else:
            while True:
                try:
                    question=input("You (single turn, /exit to quit)> ").strip()
                except EOFError:
                    break
                if question=="/exit":
                    break
                if question:
                    request(proc,question,args.prefill_tile)
        proc.stdin.write(bytes(4))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("engine failed")


if __name__=="__main__":
    main()
