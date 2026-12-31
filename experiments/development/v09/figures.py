"""Plot V9 measured evaluation metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = json.loads(a.audit.read_text())
    if report["status"] != "stored_v9_replayed":
        raise RuntimeError("Original stored result audit required")
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size":9, "axes.spines.top":False, "axes.spines.right":False,
                         "svg.fonttype":"none"})
    robots = sorted(report["per_robot_mean_error_m"], key=int)
    methods = ("persistence","random","context","marginal","conditional","full","blind")
    colors = ["#777777","#456b8c","#66a39c","#bf925d","#822f55","#303030","#98a0b0"]
    def save(fig, name):
        for ext in ("png","svg"):
            fig.savefig(a.out/f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
    fig, ax = plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
    for m,c in zip(methods,colors):
        values = np.array([report["per_robot_mean_error_m"][r][m] for r in robots])*1000
        ax[0].plot([4,8,16],values.mean(0),marker="o",label=m,color=c)
        ax[1].plot(range(len(robots)),values[:,-1],marker="o",label=m,color=c,alpha=.85)
    ax[0].set(xlabel="Recorded control steps",ylabel="Robot-macro mean error (mm)",xticks=[4,8,16])
    ax[1].set(xlabel="Held-out physical robot ID",ylabel="16-step mean error (mm)",
              xticks=range(len(robots)),xticklabels=robots)
    ax[0].legend(frameon=False,fontsize=8,ncol=2)
    save(fig,"v9-factual-prediction")
    controls = ("random","context","marginal","full","blind","persistence")
    fig,ax = plt.subplots(figsize=(7,3.8),layout="constrained")
    for i,m in enumerate(controls):
        v = np.array([report["contrasts"][m]["per_robot_m"][r] for r in robots])*1000
        ax.scatter(v,np.full(len(v),i),s=18,color="#607d8b",alpha=.65)
        ax.scatter(v.mean(),i,marker="D",s=45,color="#822f55",zorder=3)
    ax.axvline(0,color="#555555",lw=1,ls="--")
    ax.set(yticks=range(len(controls)),yticklabels=controls,
           xlabel="Conditional minus control error (mm); negative favors conditional")
    ax.invert_yaxis()
    save(fig,"v9-robot-paired-contrasts")
    diag = report["descriptive_input_omission"]
    fig,ax = plt.subplots(figsize=(8,3.8),layout="constrained")
    for j,(key,label) in enumerate((("confidence_delay_omitted_m","Confidence/delay omitted"),
                                   ("whitened_action_zero_m","Whitened actions zeroed"))):
        v = [np.mean([diag[r][m][key][-1]-diag[r][m]["clean_m"][-1] for r in robots])*1000 for m in methods]
        ax.bar(np.arange(len(methods))+(j-.5)*.36,v,width=.36,label=label)
    ax.axhline(0,color="#555555",lw=1)
    ax.set(xticks=range(len(methods)),xticklabels=methods,ylabel="Change in 16-step error (mm)")
    ax.legend(frameon=False,fontsize=8)
    save(fig,"v9-descriptive-feature-omission")
    print("Saved three measured-data figures in PNG and SVG. No raw camera images in V9.")


if __name__ == "__main__":
    main()
