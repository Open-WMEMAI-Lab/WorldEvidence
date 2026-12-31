"""Summarize V10 prediction error by recorded camera confidence and delay.
Define thresholds using training robots and retain the fitted models."""
import argparse
from pathlib import Path
import numpy as np
from .real_v10 import dataset, read, check, ARMS, SEEDS
from .real_v9 import digest, write

BINS = ("neither", "low_confidence_only", "high_delay_only", "both")
METHODS = ("persistence", "constant_velocity") + tuple(
    f"{arm}_{kind}" for arm in ARMS for kind in ("ridge", "robust"))


def split_masks(train_x, test_x):
    # Both common-layout feature vectors start with 9 previous action values,
    # then recorded camera confidence and delay; no future labels used.
    check(train_x.shape[1] == test_x.shape[1] == 180, "Wrong common layout")
    for x in (train_x, test_x):
        check(np.isfinite(x[:, 9:11]).all(), "Nonfinite recorded camera metadata")
        check(np.all((x[:, 9] >= 0) & (x[:, 9] <= 1)), "Invalid confidence")
        check(np.all(x[:, 10] >= 0), "Invalid camera delay")
    confidence = float(np.quantile(train_x[:, 9], .25))
    delay = float(np.quantile(train_x[:, 10], .75))
    low = test_x[:, 9] <= confidence
    high = test_x[:, 10] >= delay
    masks = dict(zip(BINS, (~low & ~high, low & ~high, ~low & high, low & high)))
    check(np.all(np.sum(list(masks.values()), axis=0) == 1), "Strata overlap")
    return dict(confidence_q25=confidence, delay_q75_s=delay), masks


def run(push, lift, results, audit, out):
    p, l = dataset(push, True), dataset(lift)
    a = read(audit)
    complete = read(results / "complete.json")
    check(a["status"] == "stored_v10_predictions_replayed", "Complete V10 audit required")
    check(complete["summary_sha"] == digest(results/"summary.json")
          and complete["contract_sha"] == digest(results/"contract.json"), "Changed result receipt")
    contract = read(results/"contract.json")
    check(contract["push_sha"] == digest(push/"prepared.json")
          and contract["lift_sha"] == digest(lift/"prepared.json"), "Changed original inputs")
    report = {}
    for scope in ("lift_within", "push_to_lift"):
        source = l if scope == "lift_within" else p
        report[scope] = {}
        for r in sorted(map(int, np.unique(l["robot"]))):
            folder = results/scope/f"robot-{r}"
            mark = read(folder/"complete.json")
            check(mark["contract_sha"] == complete["contract_sha"]
                  and mark["hashes"]["predictions.npz"] == digest(folder/"predictions.npz"),
                  "Changed fold")
            v = mark["validation_robot"]
            tr = np.flatnonzero((source["robot"] != r) & (source["robot"] != v))
            te = np.flatnonzero(l["robot"] == r)
            thresholds, masks = split_masks(source["x"][tr], l["x"][te])
            with np.load(folder/"predictions.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["train"], tr)
                np.testing.assert_array_equal(z["episode"], l["episode"][te])
                np.testing.assert_array_equal(z["step"], l["step"][te])
                np.testing.assert_array_equal(z["actual"], l["y"][te])
                errors = {}
                for m in METHODS:
                    seeds = (0,) if m in ("persistence", "constant_velocity") else SEEDS
                    errors[m] = np.mean([np.linalg.norm(z[f"pred_{m}_{s}"]-z["actual"], axis=1)
                                         for s in seeds], axis=0)
                    check(np.isfinite(errors[m]).all(), "Nonfinite prediction errors")
                bins = {}
                for name, mask in masks.items():
                    count = int(mask.sum())
                    vals = {m:float(e[mask].mean(dtype=np.float64)) if count else None
                            for m,e in errors.items()}
                    bins[name] = dict(windows=count,
                        episodes=int(len(np.unique(l["episode"][te][mask]))),
                        mean_error_m=vals,
                        gain_minus_random_m=None if not count else
                        float((errors["gain_robust"][mask]-errors["random_robust"][mask]).mean(dtype=np.float64)),
                        gain_minus_persistence_m=None if not count else
                        float((errors["gain_robust"][mask]-errors["persistence"][mask]).mean(dtype=np.float64)))
            report[scope][str(r)] = dict(thresholds=thresholds, strata=bins)
    write(out, dict(status="observed_sensor_strata", source_audit_sha=digest(audit),
        result_contract_sha=complete["contract_sha"], per_robot=report,
        limits="Training-only quartile thresholds; descriptive within recorded camera confidence/delay regimes. Not noise injection, causal sensor effect, or safety guarantee. No fitting or test selection."))
    print(out.read_text(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("push", "lift", "results", "audit", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    a = p.parse_args()
    run(a.push, a.lift, a.results, a.audit, a.out)
