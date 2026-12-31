"""Evaluate visual observation shifts and evidence budgets across the RoboJEPA model-size panel using recorded episodes. Corrupt only the input prefix and preserve the measured future targets."""
import argparse
import json
import sys
from pathlib import Path

from worldevidence import robojepa_physical as native
from worldevidence import physical_sensor_ood as ood

DOMAINS = ("droid","bridge","rt1","so101")
ARMS = ("full","current","early","late","uniform","persistence")
BUDGET = ("early","late","uniform")
OUT = Path("/kaggle/working/output/robojepa-sensor-ood")
require, read, write, sha = native.require, native.read, native.write, native.sha


def sources():
    return {p.name:sha(p) for p in (Path(__file__),Path(native.__file__),Path(ood.__file__))}


def receipt_path(size, domain, i):
    return OUT/size/domain/f"episode-{i:05d}.json"


def check_row(row, contract, i):
    require(row["contract"]==contract and row["index"]==i,"Wrong registered record")
    require(set(row["shifts"])==set(ood.SHIFTS),"Missing shift")
    for value in row["shifts"].values():
        require(len(value["rgb_sha256"])==64 and set(value["errors"])==set(ARMS),"Missing delivered input or arm")
        for errors in value["errors"].values():
            require(len(errors)==native.HORIZON and all(0<=x<float("inf") for x in errors),"Invalid horizon loss")
    return row


def run(a):
    import torch
    require(torch.cuda.is_available(),"Native GPU required")
    require(a.size and a.domain,"Specify released size and common domain")
    native.verify_upstream(a.upstream)
    sys.path.insert(0,str(a.upstream.resolve()))
    dtype=getattr(torch,a.precision)
    require(dtype != torch.bfloat16 or torch.cuda.is_bf16_supported(),"Native BF16 unavailable")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    roots=read(a.roots)
    require(all(d in roots for d in DOMAINS),"Four genuine physical corpus roots required")
    wm, lock=native.load(a.upstream,a.size,"cuda")
    banks, ledger=native.clip_bank(a.upstream,wm,roots,a.nsource,a.ntest,"cuda",dtype,
                                  domains=(a.domain,),keep_video=True)
    clips=banks[a.domain]
    contract=dict(size=a.size,domain=a.domain,lock=lock,precision=a.precision,
                  nsource=a.nsource,ntest=a.ntest,ledger=ledger[a.domain],sources=sources(),
                  shifts=list(ood.SHIFTS),arms=list(ARMS),horizon=native.HORIZON)
    cpath=OUT/a.size/a.domain/"contract.json"
    if cpath.exists():require(read(cpath)==contract,"Registered cohort changed")
    else:write(cpath,contract)
    identity=sha(cpath)
    new=0
    for i,clip in enumerate(clips):
        dest=receipt_path(a.size,a.domain,i)
        if dest.exists():check_row(read(dest),identity,i);continue
        record=ledger[a.domain]["episodes"][i]
        key=json.dumps([a.domain,record["episode"],record["start"]],separators=(",",":"))
        future=ood.digest(clip["z"][:,native.PREFIX:])
        shifts={}
        for shift in ood.SHIFTS:
            prefix=ood.transform(clip["video"],shift,key)
            if shift=="clean":
                z=clip["z"]
            else:
                zp=native.encode(wm,prefix.unsqueeze(0),"cuda",dtype)
                z=torch.cat((zp,clip["z"][:,native.PREFIX:]),dim=1)
            require(ood.digest(z[:,native.PREFIX:])==future,"Factual future modified")
            delivered=dict(clip,z=z)
            scores={arm:native.forecast(wm,delivered,arm,"cuda",dtype) for arm in ARMS if arm!="persistence"}
            scores["persistence"]=[float((z[:,native.PREFIX-1:native.PREFIX]-z[:,t:t+1]).abs().mean())
                                   for t in range(native.PREFIX,native.PREFIX+native.HORIZON)]
            shifts[shift]=dict(rgb_sha256=ood.digest(prefix),errors=scores)
        row=dict(contract=identity,index=i,shifts=shifts)
        check_row(row,identity,i);write(dest,row)
        new+=1
        print(a.size,a.domain,i+1,len(clips),flush=True)
        if a.max_new and new>=a.max_new:break


def audit():
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    results,common={},{}
    for size in native.SIZES:
        results[size]={}
        for domain in DOMAINS:
            cpath=OUT/size/domain/"contract.json"
            c=read(cpath)
            require(c["size"]==size and c["domain"]==domain and c["sources"]==sources(),"Source identity changed")
            require(c["lock"]==read(native.OUT/"locks"/(size+".json")),"Publisher lock changed")
            require(c["shifts"]==list(ood.SHIFTS) and c["arms"]==list(ARMS),"Changed intervention")
            n=c["nsource"]+c["ntest"]
            rows=[check_row(read(receipt_path(size,domain,i)),sha(cpath),i) for i in range(n)]
            paired=dict(ledger=c["ledger"],precision=c["precision"],nsource=c["nsource"],ntest=c["ntest"],
                        delivered=[{k:v["rgb_sha256"] for k,v in r["shifts"].items()} for r in rows])
            if domain in common:require(common[domain]==paired,"Different physical record or delivered RGB across sizes")
            else:common[domain]=paired
            ns=c["nsource"]
            def table(rs,shift):
                return [{a:sum(r["shifts"][shift]["errors"][a])/native.HORIZON for a in BUDGET} for r in rs]
            clean_source=table(rows[:ns],"clean")
            summary={}
            for shift in ood.SHIFTS:
                test=table(rows[ns:],shift)
                from_clean=ood.select(clean_source,test)
                from_shift=ood.select(table(rows[:ns],shift),test)
                summary[shift]=dict(clean_calibrated=from_clean,shift_calibrated=from_shift,
                                    extra_regret=from_clean["selection_regret"]-from_shift["selection_regret"])
            results[size][domain]=dict(contract=c,rows=rows,selection=summary)
    write(OUT/"audit.json",dict(status="matched_native_size_panel_observation_ood",
        results=results,limits="Six sizes from one model family. Observation shifts on recorded physical trajectories; dynamics interventions and hardware outcomes are outside this experiment. Source-only calibration uses equal per-shift sample counts."))
    fig,axs=plt.subplots(len(native.SIZES),len(DOMAINS),figsize=(13,13),squeeze=False,sharex=True)
    for i,size in enumerate(native.SIZES):
        for j,domain in enumerate(DOMAINS):
            ax=axs[i,j];v=results[size][domain]
            for shift in ood.SHIFTS:
                scores=[r["shifts"][shift]["errors"]["full"] for r in v["rows"][v["contract"]["nsource"]:]]
                ax.plot(range(1,native.HORIZON+1),np.mean(scores,axis=0),label=shift)
            ax.set_title(size+"/"+domain,fontsize=9)
            if j==0:ax.set_ylabel("Factual latent L1")
    axs[0,0].legend(fontsize=6)
    fig.tight_layout();fig.savefig(OUT/"ood_horizons.svg");plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("run","audit"))
    p.add_argument("--size",choices=native.SIZES)
    p.add_argument("--domain",choices=DOMAINS)
    p.add_argument("--upstream",type=Path,default=native.ROOT/"source")
    p.add_argument("--roots",type=Path,default=native.ROOT/"roots.json")
    p.add_argument("--precision",choices=("float32","float16","bfloat16"),default="float32")
    p.add_argument("--nsource",type=int,default=2)
    p.add_argument("--ntest",type=int,default=2)
    p.add_argument("--max-new",type=int,default=0)
    a=p.parse_args()
    require(a.nsource>0 and a.ntest>0 and a.max_new>=0,"Invalid cohort")
    if a.stage=="run":run(a)
    else:audit()


if __name__=="__main__":main()
