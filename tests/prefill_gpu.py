import os,sys,contextlib,io,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"gpu"))
from text import metadata,request
root=Path(__file__).resolve().parents[1]
exe=root/'build-text/build/bin/tr-text.exe'
rt=Path(os.getenv('TR_GPU_RUNTIME',root.parent/'vision/server-cuda-rocm')).resolve()
env=dict(os.environ,TR_GPU_RUNTIME=str(rt),TR_GRAPH_DEVICE="CUDA0",PATH=str(rt)+os.pathsep+os.environ["PATH"])
model=Path(sys.argv[1]).resolve()
header=metadata(model,96,48)
with subprocess.Popen([str(exe),str(model)],cwd=exe.parent,stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env) as p:
    p.stdin.write(header)
    p.stdin.flush()
    if p.stdout.read(4)!=bytes(4): raise RuntimeError("startup failed")
    prompts=["只回答数字，17+25等于多少？","为什么天空是蓝色的？",
             "请在记录中查找代号。"+("这是一段普通的会议记录，没有重要变更。"*9)+"项目代号为蓝鲸578。"+("其他信息不变。"*7)+"请只输出项目代号。"]
    for idx,q in enumerate(prompts):
        outputs=[]
        for tile in ([8,1,8] if idx==0 else [1,8,8,1]):
            buf=io.StringIO()
            with contextlib.redirect_stdout(buf):request(p,q,tile)
            outputs.append(buf.getvalue().strip())
            print(idx,tile,outputs[-1],flush=True)
        if len(set(outputs)) != 1:
            raise AssertionError(outputs)
        answer = outputs[0]
        if idx == 1:
            if "瑞利" not in answer and "rayleigh" not in answer.lower():
                raise AssertionError(answer)
        elif answer != ("42" if idx == 0 else "蓝鲸578"):
            raise AssertionError(answer)
    p.stdin.write(bytes(4))
    p.stdin.close()
    if p.wait():raise RuntimeError("engine failed")
