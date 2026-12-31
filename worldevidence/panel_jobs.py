"""Run disjoint model jobs on one or two GPUs after sequential environment setup."""
import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODELS=("smolvla","xvla","pi0","pi05","molmoact2","groot")
SUITES=("libero_spatial","libero_object","libero_goal","libero_10","libero_90")

def main(version,argv):
    import torch
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("prepare","run","publish","audit"))
    p.add_argument("--experiment",choices=("return","portability","probe","timing"),default="return")
    p.add_argument("--profile",choices=("pilot","full"),default="pilot")
    p.add_argument("--workers",type=int,choices=(1,2),default=1)
    p.add_argument("--max-new",type=int,default=0)
    p.add_argument("--model",choices=MODELS,nargs="+",default=list(MODELS))
    p.add_argument("--suite",choices=SUITES,nargs="+")
    a=p.parse_args(argv)
    suites=tuple(a.suite or (SUITES if version==17 else SUITES[:-1]))
    if version==18 and "libero_90" in suites:p.error("No official V18 libero_90")
    if a.stage=="prepare" and a.experiment!="return":p.error("Use native return preflight")
    if a.max_new<0:p.error("Negative episode budget")
    count=torch.cuda.device_count()
    if count<1:raise RuntimeError("No visible CUDA GPU")
    visible=os.environ.get("CUDA_VISIBLE_DEVICES")
    ids=visible.split(",") if visible else [str(i) for i in range(count)]
    if len(ids)<a.workers or count<a.workers:raise RuntimeError("Requested GPU count unavailable")
    if len(set(a.model))!=len(a.model) or len(set(suites))!=len(suites):p.error("Duplicate jobs")
    module=("worldevidence.return_v17" if version==17 else "worldevidence.plus_v18") if a.experiment=="return" else ("worldevidence.portability" if a.experiment=="portability" else "worldevidence.history_probe" if a.experiment=="probe" else "worldevidence.timing_study")
    def call(gpu,model=None,suite=None):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=ids[gpu])
        cmd=[sys.executable,"-m",module,a.stage,"--profile",a.profile]
        if a.experiment!="return":cmd+=["--version",str(version)]
        if model:cmd+=["--model",model,"--suite",suite,"--max-new",str(a.max_new)]
        print("GPU",ids[gpu],*cmd[2:],flush=True)
        subprocess.run(cmd,env=env,check=True)
    if a.stage=="audit":call(0);return
    # Never have two workers download/setup the same model, or write its archives.
    # Native preparation is serial; each model's suites stay on a single worker.
    if a.stage in ("prepare","publish") or a.workers==1:
        for model,suite in itertools.product(a.model,suites):call(0,model,suite)
        return
    def lane(i):
        for model in a.model[i::a.workers]:
            for suite in suites:call(i,model,suite)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futures=[ex.submit(lane,i) for i in range(a.workers)]
        for f in futures:f.result()
