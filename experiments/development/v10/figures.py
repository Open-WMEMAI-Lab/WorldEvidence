"""Plot V10 recorded forecast metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .real_v9 import digest


def main():
    p = argparse.ArgumentParser()
    for key in ("results", "audit", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    a = p.parse_args()
    report = json.loads(a.audit.read_text())
    complete = json.loads((a.results/"complete.json").read_text())
    summary = json.loads((a.results/"summary.json").read_text())
    if (report["status"] != "stored_v10_predictions_replayed"
            or complete["summary_sha"] != digest(a.results/"summary.json")
            or complete["contract_sha"] != digest(a.results/"contract.json")):
        raise RuntimeError("Completed audited evidence required")
    scopes = ("lift_within", "push_to_lift")
    methods = ("persistence", "constant_velocity", "random_robust", "conditional_robust",
               "gain_robust", "full_robust", "blind_robust")
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size":9, "axes.spines.top":False, "axes.spines.right":False,
                         "svg.fonttype":"none"})
    def save(fig, name):
        for ext in ("png", "svg"):
            fig.savefig(a.out/f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for scope, ax in zip(scopes, axes):
        robots = sorted(report["per_robot_m"][scope], key=int)
        for i,m in enumerate(methods):
            v = np.array([report["per_robot_m"][scope][r][m] for r in robots])*1000
            np.testing.assert_allclose(v.mean()/1000,summary["macro_m"][scope][m],rtol=2e-5,atol=1e-7)
            ax.scatter(v,np.full(len(v),i),s=20,alpha=.65,color="#466d88")
            ax.scatter(v.mean(),i,marker="D",s=42,color="#913f55")
        ax.set(title=scope.replace("_"," "),yticks=range(len(methods)),yticklabels=methods,
               xlabel="16-step Euclidean error (mm)")
        ax.invert_yaxis()
    save(fig,"v10-physical-robot-errors")
    fig, axes = plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
    controls = ("random_robust","conditional_robust","persistence")
    for scope, ax in zip(scopes, axes):
        for i,m in enumerate(controls):
            v = 1000*np.array(list(report["paired_gain_minus_control_m"][scope][m].values()))
            ax.scatter(v,np.full(len(v),i),s=20,color="#466d88",alpha=.65)
            ax.scatter(v.mean(),i,marker="D",s=42,color="#913f55")
        ax.axvline(0,ls="--",color="0.4")
        ax.set(title=scope.replace("_"," "),yticks=range(len(controls)),yticklabels=controls,
               xlabel="Gain minus control error (mm)")
        ax.invert_yaxis()
    save(fig,"v10-paired-contrasts")
    print("Exported two audited measured-data figures (PNG and SVG).")


if __name__ == "__main__":
    main()
