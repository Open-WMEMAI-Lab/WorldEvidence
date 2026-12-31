"""Budgeted data selection for state and torque prediction on TriFinger Push recordings."""
import argparse
import hashlib
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
from .trifinger_episodes import episode_bounds, window_steps

NAME = "trifinger-cube-push-real-mixed-v0"
BASE = "https://robots.real-robot-challenge.com/public/trifinger_rl_datasets/" + NAME + ".zarr/"
UPSTREAM = "f23729f90634f570d7c3dfc2fba5d8c0e838cf44"
HORIZONS = (4, 8, 16)
SEEDS = (11, 22, 33)
METHODS = ("random", "context", "marginal", "conditional", "full", "blind")
BUDGET = 8
LAMBDAS = (.0001, .001, .01, .1)
# Sorted flat observation layout in the pinned upstream sim_env.py.
# achieved_goal 0:3, action 3:12, camera confidence/delay 12:14,
# cube keypoints 14:38, quaternion 38:42, object_position 42:45,
# desired_goal 45:48, fingertip force/position/velocity 48:69,
# joint position 69:78, robot_id 78, torque 79:88, velocity 88:97.
POS = slice(42, 45)
ROBOT = 78


def digest(p, kind="sha256"):
    with p.open("rb") as f:
        return hashlib.file_digest(f, kind).hexdigest()


def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(obj, indent=2, allow_nan=False))
    os.replace(t, p)


def save(p, **arrays):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    with t.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(t, p)


def download(url, p, expected=None):
    if p.is_file() and (expected is None or digest(p, "md5") == expected):
        return
    t = p.with_suffix(".part")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as src, t.open("wb") as dst:
                shutil.copyfileobj(src, dst, 4 * 1024**2)
            if expected is not None and digest(t, "md5") != expected:
                raise RuntimeError("Publisher part MD5 mismatch")
            os.replace(t, p)
            return
        except (OSError, RuntimeError) as exc:
            t.unlink(missing_ok=True)
            if attempt == 3:
                raise RuntimeError(f"Official source unavailable or invalid: {url}") from exc
            time.sleep(2 ** attempt)


def source(root):
    import yaml
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "dataset.yaml"
    download(BASE + "dataset.yaml", manifest)
    m = yaml.safe_load(manifest.read_text())
    hashes = m["md5_hash_parts"]
    expected = m["md5_hash_complete"]
    if len(hashes) != m["n_parts"] or not hashes or len(expected) != 32:
        raise RuntimeError("Invalid publisher dataset manifest")
    p = root / "data.mdb"
    if p.is_file() and digest(p, "md5") == expected:
        print("Reusing checksum-verified original publisher data", flush=True)
        return p, manifest
    parts = []
    for i, h in enumerate(hashes):
        part = root / f"part_{i:03d}"
        download(BASE + part.name, part, h)
        parts.append(part)
        print("Verified publisher part", i + 1, "/", len(hashes), flush=True)
    t = p.with_suffix(".tmp")
    with t.open("wb") as dst:
        for part in parts:
            with part.open("rb") as src:
                shutil.copyfileobj(src, dst, 4 * 1024**2)
    if digest(t, "md5") != expected:
        t.unlink()
        raise RuntimeError("Complete publisher MD5 mismatch")
    os.replace(t, p)
    for part in parts:
        part.unlink()
    return p, manifest


def prepare(root, out):
    import zarr
    out.mkdir(parents=True, exist_ok=True)
    p, manifest = source(root)
    receipt = out / "prepared.json"
    contract = dict(dataset=NAME, url=BASE, upstream=UPSTREAM,
                    source_sha=digest(p), publisher_manifest_sha=digest(manifest),
                    code_sha=digest(Path(__file__)), horizons=list(HORIZONS),
                    stride=24, history=8, observation_dim=97, action_dim=9,
                    boundary_policy="publisher-timeouts-v2",
                    boundary_code_sha=digest(Path(__file__).with_name("trifinger_episodes.py")))
    target = out / "windows.npz"
    if receipt.exists():
        c = json.loads(receipt.read_text())
        if (c["contract"] != contract or digest(target) != c["windows_sha"]
                or digest(out / "episode-boundaries.json") != c["boundary_sha"]):
            raise RuntimeError("Prepared contract or bytes changed")
        print("Verified prepared original real-robot windows", flush=True)
        return
    # The publisher stores flattened observations in a Zarr LMDB database.
    store = zarr.LMDBStore(str(root), readonly=True, lock=False)
    try:
        db = zarr.open_group(store=store, mode="r")
        obs, act = db["observations"], db["actions"]
        n = len(obs)
        if obs.shape != (n, 97) or act.shape != (n, 9):
            raise RuntimeError("Unexpected original dataset schema")
        publisher_ends = db["episode_ends"][:] if "episode_ends" in db else None
        starts, ends, boundary = episode_bounds(db["timeouts"][:], n, publisher_ends)
        print("Original episode metadata:", json.dumps(boundary), flush=True)
        spans = [dict(episode=i, start=int(lo), end=int(hi), rows=int(hi-lo+1))
                 for i, (lo, hi) in enumerate(zip(starts, ends))]
        boundary_path = out / "episode-boundaries.json"
        write(boundary_path, dict(audit=boundary, spans=spans, status="metadata_checked"))
        if boundary["unmarked_tail_rows"] > .05 * n:
            raise RuntimeError("More than 5% of source rows lack a closing timeout")
        fields = {k: [] for k in ("x", "a", "y", "position", "episode", "robot", "step")}
        excluded = []
        for i, (lo, hi) in enumerate(zip(starts, ends)):
            s = np.asarray(obs[int(lo):int(hi)+1], dtype=np.float32)
            a = np.asarray(act[int(lo):int(hi)+1], dtype=np.float32)
            ids = s[:, ROBOT]
            span = spans[i]
            t = window_steps(len(s), horizon=max(HORIZONS))
            if not np.isfinite(s).all() or not np.isfinite(a).all():
                span.update(status="excluded", reason="nonfinite source episode")
                excluded.append(dict(episode=i, reason=span["reason"]))
                continue
            if not np.all(ids == ids[0]) or ids[0] != round(float(ids[0])) or not 1 <= ids[0] <= 20:
                raise RuntimeError(f"Invalid real robot ID at episode {i}")
            # Independent schema sanity check: the push achieved goal is cube position.
            np.testing.assert_allclose(s[:, :3], s[:, POS], atol=1e-5, rtol=0)
            if not np.allclose(s[:, 45:48], s[0, 45:48], atol=1e-6, rtol=0):
                raise RuntimeError(f"Desired goal changes inside timeout span {i}: {lo}:{hi}")
            span["robot"] = int(ids[0])
            if len(t) < BUDGET:
                span.update(status="excluded", reason="insufficient complete windows", windows=int(len(t)))
                excluded.append(dict(episode=i, reason=span["reason"]))
                continue
            if t[0]-8 < 0 or t[-1]+max(HORIZONS) >= len(s):
                raise RuntimeError("History or target crosses episode boundary")
            span.update(status="included", windows=int(len(t)))
            # Exclude robot identity and duplicated achieved goal from input.
            q = np.concatenate((s[:, 3:ROBOT], s[:, ROBOT+1:]), axis=1)
            x = np.concatenate((q[t], q[t]-q[t-8]), axis=1)
            u = a[t[:, None] + np.arange(16)].reshape(len(t), -1)
            y = np.stack([s[t+h, POS]-s[t, POS] for h in HORIZONS], axis=1)
            values = (x, u, y, s[t, POS], np.full(len(t), i),
                      np.full(len(t), int(ids[0])), t)
            for k, v in zip(fields, values):
                fields[k].append(v)
            if (i + 1) % 256 == 0:
                print("Verified physical episodes", i+1, "/", len(ends), flush=True)
        if not fields["x"] or len(excluded) > .05 * len(ends):
            raise RuntimeError("Excessive missing or invalid source episodes")
        d = {k: np.concatenate(v) for k, v in fields.items()}
        robots = np.unique(d["robot"])
        if len(robots) < 3:
            raise RuntimeError("Robot-disjoint training/validation/test needs at least 3 physical robots")
        write(boundary_path, dict(audit=boundary, spans=spans, status="validated",
                                  excluded_tail_rows=boundary["unmarked_tail_rows"]))
        save(target, **d)
        write(receipt, dict(contract=contract, windows_sha=digest(target), transitions=n,
                           boundary_sha=digest(boundary_path), boundary=boundary,
                           episodes=len(ends), included_episodes=len(np.unique(d["episode"])),
                           excluded=excluded, windows=len(d["x"]),
                           robots={str(int(r)): int(len(np.unique(d["episode"][d["robot"] == r])))
                                   for r in robots},
                           note="Real recorded state/torque data; no RGB pixels or online deployment."))
        print(receipt.read_text(), flush=True)
    finally:
        store.close()


def pca(x, train, dim):
    # Only training-pool covariates, never test statistics or target labels.
    mu = x[train].mean(0, dtype=np.float64)
    sd = np.maximum(x[train].std(0, dtype=np.float64), 1e-6)
    z = ((x-mu)/sd).astype(np.float32)
    cov = z[train].T @ z[train] / len(train)
    w, v = np.linalg.eigh(cov.astype(np.float64))
    mat = (v[:, -dim:] / np.sqrt(np.maximum(w[-dim:], .01))).astype(np.float32)
    return z @ mat, (mu, sd, mat)


def regression(x, y, penalty):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    g = x.T @ x / len(x)
    r = x.T @ y / len(x)
    reg = np.eye(g.shape[0]) * penalty
    reg[0, 0] = 0
    return np.linalg.solve(g + reg, r).astype(np.float32)


def ones(x):
    return np.column_stack((np.ones(len(x), np.float32), x))


def quadratic(x, cov):
    w, v = np.linalg.eigh(cov.astype(np.float64))
    mat = v / np.sqrt(np.maximum(w, 0.) + .05)
    return np.square(x @ mat).sum(1)


def scores(x, a, train, ep):
    # Cross-fit action expectation by complete training episode parity.
    # No outcome labels are used to choose the acquisition subset.
    c, u = x[train], a[train]
    res = np.empty_like(u)
    for parity in (0, 1):
        fit = ep[train] % 2 != parity
        val = ~fit
        if not fit.any() or not val.any():
            raise RuntimeError("Insufficient training episodes for cross-fitting")
        beta = regression(ones(c[fit]), u[fit], .01)
        res[val] = u[val] - ones(c[val]) @ beta
    res -= res.mean(0)
    return dict(context=np.square(c).sum(1),
                marginal=np.square(u).sum(1),
                conditional=quadratic(res, res.T @ res / len(res)))


def subset(train, ep, score, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    # Same labelled window count per episode in every reduced-data arm.
    episodes = ep[train]
    if np.any(np.diff(episodes) < 0):
        raise RuntimeError("Training episodes not contiguous")
    groups = np.split(np.arange(len(train)), np.flatnonzero(np.diff(episodes)) + 1)
    for j in groups:
        if len(j) < BUDGET:
            raise RuntimeError("Too few eligible windows in a training episode")
        j = rng.permutation(j)
        if score is not None:
            j = j[np.argsort(-score[j], kind="stable")]
        chosen.extend(train[j[:BUDGET]])
    return np.array(chosen, dtype=np.int64)


def basis(x, a, seed, blind):
    a = np.zeros_like(a) if blind else a
    z = np.column_stack((x, a)).astype(np.float32)
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 1/np.sqrt(z.shape[1]), (z.shape[1], 96)).astype(np.float32)
    b = rng.uniform(0, 2*np.pi, 96).astype(np.float32)
    return ones(np.column_stack((z, np.cos(z @ w + b))))


def interval(v):
    return dict(mean=float(v.mean()), count=len(v))


def fold(d, test_robot, validation_robot, out):
    ep, robot, y = d["episode"], d["robot"], d["y"]
    tr = np.flatnonzero((robot != test_robot) & (robot != validation_robot))
    va = np.flatnonzero(robot == validation_robot)
    te = np.flatnonzero(robot == test_robot)
    if not min(len(tr), len(va), len(te)):
        raise RuntimeError("Empty robot-disjoint partition")
    x, xp = pca(d["x"], tr, 48)
    a, ap = pca(d["a"], tr, 32)
    sc = scores(x, a, tr, ep)
    eids = np.unique(ep[te])
    arrays = dict(tr=tr, validation=va, test=te, episode=ep[te], step=d["step"][te],
                  actual=y[te], position=d["position"][te],
                  x_mean=xp[0], x_std=xp[1], x_pca=xp[2])
    action_features = {}
    for h in HORIZONS:
        if h == HORIZONS[-1]:
            ah, params = a, ap
        else:
            ah, params = pca(d["a"][:, :9*h], tr, 32)
        action_features[h] = ah
        for key, value in zip(("mean","std","pca"), params):
            arrays[f"a_{h}_{key}"] = value
    records = []
    def record(name, seed, prediction):
        err = np.linalg.norm(prediction-y[te], axis=-1)
        if not np.isfinite(err).all():
            raise RuntimeError("Nonfinite physical prediction")
        arrays[f"prediction_{name}_{seed}"] = prediction
        for i in eids:
            e = err[ep[te] == i].mean(0)
            records.append(dict(method=name, seed=seed, episode=int(i),
                                robot=int(test_robot), error_m=e.tolist()))
    record("persistence", 0, np.zeros_like(y[te]))
    for seed in SEEDS:
        # Fix selected labels once across horizons and fit each horizon
        # with only recorded actions up to its target time. The 16-step
        # forecast remains the primary endpoint.
        selected = {name: tr if name in ("full", "blind") else
                    subset(tr, ep, sc.get(name), seed) for name in METHODS}
        predictions = {name: [] for name in METHODS}
        for j, h in enumerate(HORIZONS):
            f = basis(x, action_features[h], seed, False)
            target = y[:, j]
            for name in METHODS:
                if name == "blind":
                    f = basis(x, action_features[h], seed, True)
                ids = selected[name]
                if name not in ("full", "blind") and len(ids) != BUDGET * len(np.unique(ep[tr])):
                    raise RuntimeError("Unmatched labelled data budget")
                best = None
                design = f[ids].astype(np.float64)
                gram = design.T @ design / len(ids)
                rhs = design.T @ target[ids].astype(np.float64) / len(ids)
                for lam in LAMBDAS:
                    reg = np.eye(len(gram)) * lam
                    reg[0, 0] = 0
                    beta = np.linalg.solve(gram+reg, rhs).astype(np.float32)
                    loss = np.linalg.norm(f[va]@beta-target[va], axis=-1).mean()
                    if best is None or loss < best[0]:
                        best = (float(loss), lam, beta)
                loss, lam, beta = best
                arrays[f"ids_{name}_{seed}"] = ids
                arrays[f"beta_{name}_{seed}_{h}"] = beta
                arrays[f"validation_{name}_{seed}_{h}"] = np.array([loss,lam])
                predictions[name].append(f[te]@beta)
                print("Robot", int(test_robot), name, seed, "horizon", h,
                      "labels", len(ids), "validation metres", loss, flush=True)
        for name in METHODS:
            record(name, seed, np.stack(predictions[name], axis=1))
    dest = out / f"robot-{int(test_robot)}"
    save(dest / "predictions.npz", **arrays)
    write(dest / "records.json", records)
    return dict(test_robot=int(test_robot), validation_robot=int(validation_robot),
                train_robots=sorted(map(int,np.unique(robot[tr]))),
                train_windows=len(tr), test_windows=len(te), test_episodes=len(eids),
                predictions_sha=digest(dest/"predictions.npz"), records_sha=digest(dest/"records.json"))


def evaluate(data, out, limit):
    out.mkdir(parents=True, exist_ok=True)
    prep = json.loads((data/"prepared.json").read_text())
    if (digest(data/"windows.npz") != prep["windows_sha"]
            or digest(data/"episode-boundaries.json") != prep["boundary_sha"]
            or prep["contract"]["code_sha"] != digest(Path(__file__))
            or prep["contract"]["boundary_code_sha"] != digest(Path(__file__).with_name("trifinger_episodes.py"))):
        raise RuntimeError("Original prepared windows, episode audit or code contract changed")
    with np.load(data/"windows.npz", allow_pickle=False) as z:
        d = {k:z[k] for k in z.files}
    robots = sorted(map(int,np.unique(d["robot"])))
    contract = dict(prepared_sha=digest(data/"prepared.json"), code_sha=digest(Path(__file__)),
                    methods=list(METHODS), seeds=list(SEEDS), label_budget_per_episode=BUDGET,
                    horizons=list(HORIZONS), lambdas=list(LAMBDAS), numpy=np.__version__,
                    horizon_fit="separate horizon-specific action-prefix features and validation penalty",
                    folds=[dict(test=r,validation=robots[(i+1)%len(robots)]) for i,r in enumerate(robots)],
                    primary="Final horizon mean Euclidean cube position error conditional vs random, marginal, context. Descriptive robot-level paired contrasts; no population guarantee.")
    cp = out/"contract.json"
    if cp.exists() and json.loads(cp.read_text()) != contract:
        raise RuntimeError("Different prospective fit contract")
    if not cp.exists():
        write(cp, contract)
    done = 0
    all_rows = []
    for f in contract["folds"]:
        dest = out/f"robot-{f['test']}"
        mark = dest/"complete.json"
        if mark.exists():
            m = json.loads(mark.read_text())
            if m["contract_sha"] != digest(cp) or m["predictions_sha"] != digest(dest/"predictions.npz") or m["records_sha"] != digest(dest/"records.json"):
                raise RuntimeError("Corrupt frozen fold")
        else:
            if done >= limit:
                return
            m = fold(d, f["test"], f["validation"], out)
            m["contract_sha"] = digest(cp)
            write(mark,m)
            done += 1
        all_rows.extend(json.loads((dest/"records.json").read_text()))
    report = {}
    for r in robots:
        rr = [v for v in all_rows if v["robot"] == r]
        report[str(r)] = {}
        for method in ("persistence", *METHODS):
            vals = [v["error_m"] for v in rr if v["method"] == method]
            expected = len(np.unique(d["episode"][d["robot"]==r]))*(1 if method=="persistence" else len(SEEDS))
            if len(vals) != expected:
                raise RuntimeError("Incomplete episode/seed coverage")
            report[str(r)][method] = np.mean(vals,axis=0).tolist()
    contrasts = {}
    for control in ("random","marginal","context","full","blind","persistence"):
        v = {str(r):report[str(r)]["conditional"][-1]-report[str(r)][control][-1] for r in robots}
        contrasts[control] = dict(per_robot_m=v, mean_robot_difference_m=float(np.mean(list(v.values()))),
                                  all_robots_improve=all(x<0 for x in v.values()))
    write(out/"summary.json",dict(per_robot_mean_error_m=report, contrasts=contrasts,
                                 note="Observed factual prediction; hardware-ID held-out, not novel embodiment. No causal or safety claim."))
    write(out/"complete.json",dict(status="physical_robot_offline_factual_evaluation",
                                  robots=robots,records=len(all_rows),contract_sha=digest(cp),
                                  summary_sha=digest(out/"summary.json")))
    print((out/"summary.json").read_text(),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",choices=("prepare","evaluate"),required=True)
    p.add_argument("--source",type=Path)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--limit",type=int,default=1)
    a=p.parse_args()
    if a.stage=="prepare":
        if a.source is None:
            p.error("--source required")
        prepare(a.source,a.data)
    else:
        if a.out is None or a.limit<1:
            p.error("--out and positive --limit required")
        evaluate(a.data,a.out,a.limit)


if __name__=="__main__":
    main()
