"""Plot physical forecast measurements."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
def main():
    p=argparse.ArgumentParser();p.add_argument("--audit",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    r=json.loads(a.audit.read_text())
    if r["status"]!="v12_saved_predictions_replayed":raise RuntimeError("Audited evidence required")
    a.out.mkdir(parents=True,exist_ok=True)
    arms=("persistence","blind","action","global","motion_only","residual_only","local")
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for i,s in enumerate(("push_within","lift_to_push")):
        for j,h in enumerate(("16","64")):
            ax=axs[i,j];ax.barh(range(len(arms)),[1000*r["macro"][s][h][k]["mean_m"] for k in arms])
            ax.set(yticks=range(len(arms)),yticklabels=arms,title=s+" / "+h+" steps",xlabel="Robot-macro mean error (mm)");ax.invert_yaxis()
    for ext in ("png","svg"):fig.savefig(a.out/("v12-errors."+ext),dpi=300)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    for i,k in enumerate(("mean_m","low","high")):
        for j,c in enumerate(("blind","action","global")):
            v=[1000*q[k] for q in r["contrasts"]["lift_to_push"]["64"][c].values() if q[k] is not None]
            if v:ax.scatter(v,np.full(len(v),i+(j-1)*.18),label=c if i==0 else None,alpha=.75)
    ax.axvline(0,ls="--");ax.set(yticks=range(3),yticklabels=("Aggregate","Low motion","High motion"),xlabel="Local gate minus comparator (mm)");ax.legend(frameon=False)
    for ext in ("png","svg"):fig.savefig(a.out/("v12-contrasts."+ext),dpi=300)
    plt.close(fig)
if __name__=="__main__":main()
