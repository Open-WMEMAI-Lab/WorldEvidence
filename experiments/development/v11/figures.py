"""Plot the measured V11 forecast metrics."""
import argparse
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.audit.read_text())
    if r["status"]!="v11_saved_forecasts_replayed":raise RuntimeError("Audited results required")
    a.out.mkdir(parents=True,exist_ok=True)
    arms=("persistence","random","motion_top","conditional","balanced_random","balanced_conditional","full","balanced_blind","random_ridge")
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for i,scope in enumerate(("smooth_within","weak_to_smooth")):
        for j,h in enumerate(("16","64")):
            ax=axs[i,j];m=r["macro"][scope][h]
            vals=[1000*m[k]["mean_m"] for k in arms]
            ax.barh(range(len(arms)),vals);ax.set(yticks=range(len(arms)),yticklabels=arms,title=scope+" / "+h+" steps",xlabel="Robot-macro episode error (mm)")
            ax.invert_yaxis()
    for ext in ("png","svg"):fig.savefig(a.out/("v11-macro-errors."+ext),dpi=300)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    rows=r["per_robot_contrasts"]["weak_to_smooth"]["64"]
    for i,k in enumerate(("mean_m","low","high")):
        values=[1000*v[k] for v in rows.values() if v[k] is not None]
        if values:ax.scatter(values,np.full(len(values),i),alpha=.65);ax.scatter(np.mean(values),i,marker="D")
    ax.axvline(0,ls="--");ax.set(yticks=range(3),yticklabels=("Aggregate","Below 5 mm","At least 20 mm"),xlabel="Balanced conditional minus random (mm)")
    for ext in ("png","svg"):fig.savefig(a.out/("v11-transfer-contrasts."+ext),dpi=300)
    plt.close(fig)

if __name__=="__main__":main()
