"""Evaluate the pinned RoboJEPA checkpoint on recorded physical trajectories for factual prediction, history and continual projection. State-delta actions encode measured motion; use the publisher environment."""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

UPSTREAM = "f93106f5f4a451fd526d51778aa8ab7c852eb824"
ENCODER_SOURCE = "204698b45b3712590f06245fbfba32d3be539812"
SIZES = ("22m", "50m", "100m", "300m", "1b", "2b")
DOMAINS = {
    "droid": ("Droid", "franka"),
    "bridge": ("OXE_Bridge2", "bridge"),
    "rt1": ("OXE_RT1", "google"),
    "so101": ("Lerobot", "so-101"),
    "agibot": ("AGIBot_robotiq", "agibot_robotic"),
}
ARMS = ("full", "current", "reverse", "early", "late", "uniform")
PREFIX, HORIZON = 8, 8
ROOT = Path("/tmp/worldevidence-robojepa")
OUT = Path("/kaggle/working/output/robojepa")


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text())


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def indices(arm):
    if arm == "full":
        return list(range(PREFIX))
    if arm == "current":
        return [PREFIX - 1] * PREFIX
    if arm == "reverse":
        return list(range(PREFIX - 2, -1, -1)) + [PREFIX - 1]
    schedules = {"early": (0, 1, 2, 7), "late": (0, 5, 6, 7), "uniform": (0, 2, 4, 7)}
    return [max(i for i in schedules[arm] if i <= t) for t in range(PREFIX)]


def order(schedule, n):
    names = list(DOMAINS)
    if schedule == "forward":
        return [(d, i) for d in names for i in range(n)]
    if schedule == "reverse":
        return [(d, i) for d in reversed(names) for i in range(n)]
    if schedule == "interleaved":
        return [(d, i) for i in range(n) for d in names]
    raise ValueError(schedule)


def verify_upstream(path, revision=UPSTREAM):
    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    require(head == revision, "Wrong publisher source revision")
    status = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True)
    require(not status.strip(), "Modified publisher source")


def fetch(url, path):
    path = Path(path)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-", "--output", str(tmp), url], check=True)
    os.replace(tmp, path)


def prepare(upstream, size):
    verify_upstream(upstream)
    encoder_source = ROOT / "vjepa2"
    verify_upstream(encoder_source, ENCODER_SOURCE)
    os.environ["VJEPA2_HUB_REPO"] = str(encoder_source)
    base = ROOT / "models" / ("wm-" + size)
    base.mkdir(parents=True, exist_ok=True)
    config = upstream / "configs/released" / ("wm-" + size) / "config.json"
    cfg = read(config)
    require(all(v[1] in cfg["embodiment_list"] for v in DOMAINS.values()), "Missing native embodiment")
    # Only the attention backend is set, matching the original evaluator.
    cfg["attn_impl"] = "sdpa"
    write(base / "config.json", cfg)
    name = f"cooldown_{size}_50k.pth.tar"
    url = f"https://dl.fbaipublicfiles.com/robojepa/wm/wm-{size}/{name}"
    encoder_url = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt"
    fetch(url, base / name)
    encoder = ROOT / "encoder.pth.tar"
    fetch(encoder_url, encoder)
    link = base / "encoder.pth.tar"
    if not link.exists():
        link.symlink_to(encoder)
    require(link.resolve() == encoder.resolve(), "Incorrect encoder path")
    lock = dict(source=UPSTREAM, encoder_source=ENCODER_SOURCE, checkpoint_url=url, encoder_url=encoder_url,
                predictor_sha256=sha(base / name), encoder_sha256=sha(encoder),
                config_sha256=sha(base / "config.json"), publisher_config_sha256=sha(config))
    dest = OUT / "locks" / (size + ".json")
    if dest.exists():
        require(read(dest) == lock, "Checkpoint lock changed")
    else:
        write(dest, lock)
    return base, name, lock


def load(upstream, size, device):
    import torch
    from app.robo_jepa.world_model import WorldModel
    base, name, lock = prepare(upstream, size)
    wm = WorldModel.load_pretrained(str(base), weights_filename=name, load_decoder=False,
                                    load_compiled=False, device=device)
    # Publisher loader is non-strict. Independently verify the predictor keys and
    # tensors so an uninitialized or missing native parameter cannot be accepted.
    raw = torch.load(base / name, map_location="cpu", weights_only=True)
    source = raw["predictor"] if "predictor" in raw else raw["model"]
    source = {k.replace("module.", ""): v for k, v in source.items()}
    actual = wm.transition_model.state_dict()
    require(set(source) == set(actual), "Incomplete native predictor load")
    for k, v in actual.items():
        require(v.shape == source[k].shape and torch.equal(v.detach().cpu(), source[k].to(v.dtype)),
                "Native predictor tensor mismatch: " + k)
    del raw, source, actual
    wm.transition_model.eval().requires_grad_(False)
    wm.encoder.eval().requires_grad_(False)
    require(all(not p.requires_grad for p in wm.encoder.parameters()), "Encoder must be frozen")
    return wm, lock


def dataset(upstream, domain, root):
    import yaml
    from app.robo_jepa.datasets.robot_video_dataset import RobotVideoDataset
    from app.robo_jepa.transforms import make_transforms
    key, embodiment = DOMAINS[domain]
    train = yaml.safe_load((upstream / "configs/scaling/wm_100m.yaml").read_text())["data"]["train"]
    cfg = dict(train[key])
    cfg.pop("s3_prefix")
    cfg.update(train["view_groups"]["one_view"]["dataset_overrides"].get(key, {}))
    require(cfg["embodiment_name"] == embodiment, "Wrong publisher embodiment")
    if domain == "droid":
        from scripts.evals.eval_droid_holdout import ensure_metadata
        ensure_metadata(str(root))
        cfg.update(raw_fps=15, fps=1.25, intermediate_frames_fps=7.5,
                   filter_samples_func_kwargs={"filter": {"labs": ["REAL"], "buildings": ["setup room"]}})
    from scripts.evals.eval_droid_holdout import EVAL_AUGS
    return RobotVideoDataset(dataset_name=key, data_path=None, s3_prefix=str(root) + "/",
                             s3_profile=None, pad_size=64, frames_per_clip=16,
                             min_length_to_drop=16, read_intermediate_frames=False,
                             transform=make_transforms(**EVAL_AUGS), **cfg)


def encode(wm, video, device, dtype):
    import einops
    import torch
    # Same framewise encoder operation as the publisher evaluation, one image
    # at a time to bound peak GPU memory. No future frames enter a prediction.
    b, _, v, t = video.shape[:4]
    require(b == 1 and v == 1 and t in (8,16), "Unexpected publisher clip geometry")
    patch = wm.encoder.vit.patch_size
    h, w = (s // patch for s in video.shape[-2:])
    flat = einops.rearrange(video, "b c v t h w -> (b t v) c h w")
    features = []
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        for img in flat:
            features.append(wm.encoder(img[None, :, None].to(device).float()).float().cpu())
    z = einops.rearrange(torch.cat(features), "(b t v) (h w) c -> b t v h w c", b=b,t=t,v=v,h=h,w=w)
    if wm.encoder_layernorm:
        z = torch.nn.functional.layer_norm(z, (z.size(-1),))
    require(torch.isfinite(z).all().item(), "Nonfinite native latent")
    return z


def clip_bank(upstream, wm, roots, ntrain, ntest, device, dtype, domains=None, keep_video=False):
    import torch
    banks, ledger = {}, {}
    for domain in (DOMAINS if domains is None else domains):
        root = Path(roots[domain]).resolve()
        require(root.is_relative_to(Path("/tmp")), "Raw recordings must be under /tmp")
        d = dataset(upstream, domain, root)
        names = d.samples.path.astype(str).tolist()
        require(len(names) == len(set(names)), "Duplicate source episode paths")
        ordered = sorted(range(len(names)), key=lambda i: hashlib.sha256((domain + ":20261203:" + names[i]).encode()).hexdigest())
        require(len(ordered) >= ntrain + ntest, "Insufficient source episodes: " + domain)
        # No replacement or success-based filtering; invalid registered clips fail.
        bank, records = [], []
        for j, ix in enumerate(ordered[:ntrain + ntest]):
            seed_all(20261203 + ix)
            video, _, actions, states, extrinsics, mask, views, dt, start, name, emb = d.load_element(d.samples.iloc[ix], ix)
            require(name == names[ix] and emb == DOMAINS[domain][1], "Native source identity mismatch")
            require(mask.numel() == 16 and bool(mask.bool().all()), "Registered clip has padding")
            require(actions.shape[0] >= 15 and states.shape[0] >= 15 and dt.shape[0] >= 15, "Short physical channels")
            path = (root / name).resolve()
            require(path.is_relative_to(root) and (path / "data.h5").is_file(), "Invalid episode directory")
            files = {str(p.relative_to(path)): sha(p) for p in sorted(path.rglob("*")) if p.is_file() and p.suffix in (".h5", ".mp4", ".json")}
            require(any(p.endswith(".mp4") for p in files), "No actual camera video")
            z = encode(wm, video.unsqueeze(0), device, dtype)
            tensors = dict(z=z, actions=actions.unsqueeze(0), states=states.unsqueeze(0),
                           views=views.unsqueeze(0), dt=dt.unsqueeze(0), embodiment=emb)
            for k in ("z", "actions", "states", "dt"):
                require(torch.isfinite(tensors[k]).all().item(), "Nonfinite recorded data")
            if keep_video:
                from worldevidence.physical_sensor_ood import digest
                tensors["video"] = video.detach().cpu().float().contiguous()
            bank.append(tensors)
            records.append(dict(episode=name, start=int(start), split="train" if j<ntrain else "test",
                                files=files, clip_hashes={k: hashlib.sha256(tensors[k].contiguous().numpy().tobytes()).hexdigest()
                                                        for k in ("actions","states","views","dt")}))
            if keep_video:
                records[-1]["native_rgb_sha256"] = digest(tensors["video"])
        banks[domain] = bank
        ledger[domain] = dict(index_sha256=sha(root / "dataset_index.csv"), episodes=records,
                              native_id=DOMAINS[domain][1])
    return banks, ledger


def predict(wm, clip, hist, action_stop, device, dtype):
    import torch
    # Only the provided prefix enters the model. Future visual targets are never
    # passed into forward. Future factual motion and proprioception are given
    # during the conditional rollout, so this is NOT open-loop planning.
    n = hist.shape[1]
    require(n == action_stop and n <= PREFIX + HORIZON - 1, "Invalid causal prefix")
    actions = clip["actions"][:, :n].to(device)
    states = clip["states"][:, :n].to(device)
    dt = clip["dt"][:, :n].to(device)
    ids = torch.tensor([list(wm.model.embodiment_list).index(clip["embodiment"])], device=device)
    with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        out, _, _, _ = wm.forward(hist.to(device), actions, states, None, view_map=clip["views"].to(device),
                                  embodiment_ids=ids, dt=dt)
    result = out[:, -1:].float()
    require(result.shape == hist[:, -1:].shape and torch.isfinite(result).all().item(), "Native prediction invalid")
    return result


def forecast(wm, clip, arm, device, dtype):
    import torch
    z = clip["z"].to(device)
    hist = z[:, indices(arm)]
    errors = []
    with torch.no_grad():
        for t in range(PREFIX, PREFIX + HORIZON):
            y = predict(wm, clip, hist, t, device, dtype)
            errors.append(float((y - z[:, t:t+1]).abs().mean()))
            hist = torch.cat((hist, y), dim=1)
    return errors


def evaluate(wm, banks, ntrain, device, dtype, arms):
    results = {}
    for domain, clips in banks.items():
        rows = []
        for i, clip in enumerate(clips[ntrain:]):
            z = clip["z"]
            scores = {a: forecast(wm, clip, a, device, dtype) for a in arms}
            scores["persistence"] = [float((z[:, PREFIX-1:PREFIX] - z[:, t:t+1]).abs().mean())
                                     for t in range(PREFIX, PREFIX+HORIZON)]
            rows.append(dict(test_index=i, errors=scores))
        results[domain] = rows
    return results


def train_projection(wm, banks, ntrain, schedule, device, dtype):
    import torch
    # Native released projection, not an added head or adapter. The rest of the
    # predictor and the encoder stay frozen. Equal clips and update counts.
    layer = wm.transition_model.predictor_proj
    require(isinstance(layer, torch.nn.Linear), "Unexpected native projection")
    params = list(layer.parameters())
    require(len(params) == 2, "Native projection W+b required")
    base = [p.detach().clone() for p in params]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.)
    results = [dict(updates=0, test=evaluate(wm,banks,ntrain,device,dtype,("full",)))]
    training = []
    try:
        for j, (domain, i) in enumerate(order(schedule, ntrain), 1):
            clip = banks[domain][i]
            z = clip["z"].to(device)
            opt.zero_grad(set_to_none=True)
            prediction = predict(wm, clip, z[:, :PREFIX], PREFIX, device, dtype)
            loss = (prediction - z[:, PREFIX:PREFIX+1]).abs().mean()
            loss.backward()
            require(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params), "Invalid native gradient")
            opt.step()
            require(all(torch.isfinite(p).all().item() for p in params), "Invalid native update")
            training.append(dict(domain=domain,train_index=i,loss=float(loss.detach())))
            if j % ntrain == 0:
                results.append(dict(updates=j,test=evaluate(wm,banks,ntrain,device,dtype,("full",))))
        return dict(schedule=schedule, training=training, retention=results,
                    parameter_count=sum(p.numel() for p in params))
    finally:
        with torch.no_grad():
            for p, b in zip(params, base):
                p.copy_(b)
                p.requires_grad_(False)
        require(all(torch.equal(p,b) for p,b in zip(params,base)), "Native restoration failed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "run", "audit"))
    p.add_argument("--upstream", type=Path, default=ROOT/"source")
    p.add_argument("--roots", type=Path, default=ROOT/"roots.json")
    p.add_argument("--size", choices=SIZES)
    p.add_argument("--precision", choices=("float32","float16","bfloat16"), default="float32")
    p.add_argument("--ntrain", type=int, default=4)
    p.add_argument("--ntest", type=int, default=8)
    a = p.parse_args()
    require(a.ntrain>0 and a.ntest>0, "Invalid sample size")
    if a.stage == "audit":
        q = {s: read(OUT/s/"results.json") for s in SIZES}
        first = q[SIZES[0]]
        for s, r in q.items():
            require(r["size"] == s and r["lock"] == read(OUT/"locks"/(s+".json")), "Checkpoint receipt changed")
            require(r["implementation"] == sha(Path(__file__)), "Source implementation changed")
            require(r["ledger"] == first["ledger"] and r["precision"] == first["precision"] and
                    r["ntrain"] == first["ntrain"] and r["ntest"] == first["ntest"], "Unmatched cohort")
            require(set(r["frozen"]) == set(DOMAINS) and set(r["continual"]) == {"forward","reverse","interleaved"}, "Missing experimental arm")
            for domain, rows in r["frozen"].items():
                require(len(rows) == r["ntest"] and all(set(x["errors"])==set(ARMS)|{"persistence"} for x in rows), "Missing frozen outcomes")
                require(all(len(v)==HORIZON and all(0<=e<float("inf") for e in v) for x in rows for v in x["errors"].values()), "Invalid forecast metric")
            for schedule, rec in r["continual"].items():
                require([(x["domain"],x["train_index"]) for x in rec["training"]] == order(schedule,r["ntrain"]), "Unmatched curriculum")
                require([x["updates"] for x in rec["retention"]]==list(range(0,5*r["ntrain"]+1,r["ntrain"])), "Missing retention phase")
                for phase in rec["retention"]:
                    require(set(phase["test"]) == set(DOMAINS), "Missing retention domain")
                    for rows in phase["test"].values():
                        require(len(rows) == r["ntest"] and all(set(x["errors"]) == {"full","persistence"} for x in rows), "Missing retention outcomes")
                        require(all(len(v)==HORIZON and all(0<=e<float("inf") for e in v) for x in rows for v in x["errors"].values()), "Invalid retention metric")
        from worldevidence.physical_forecast_stats import summarize
        contrasts={s:{d:summarize(q[s]["frozen"][d],"current") for d in DOMAINS} for s in SIZES}
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        fig,axs=plt.subplots(len(SIZES),len(DOMAINS),figsize=(16,14),sharex=True,squeeze=False)
        for i,s in enumerate(SIZES):
            for j,d in enumerate(DOMAINS):
                ax=axs[i,j]
                rows=q[s]["frozen"][d]
                for arm in (*ARMS,"persistence"):
                    ax.plot(range(1,HORIZON+1),np.mean([r["errors"][arm] for r in rows],axis=0),label=arm)
                ax.set_title(s+" / "+d,fontsize=9)
                if j==0: ax.set_ylabel("Latent L1")
        axs[0,0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(OUT/"factual_prediction_horizons.svg")
        plt.close(fig)
        fig,axs=plt.subplots(len(SIZES),3,figsize=(12,14),squeeze=False)
        for i,s in enumerate(SIZES):
            for j,schedule in enumerate(("forward","reverse","interleaved")):
                ax=axs[i,j]
                phases=q[s]["continual"][schedule]["retention"]
                for d in DOMAINS:
                    ax.plot([p["updates"] for p in phases],[np.mean([r["errors"]["full"] for r in p["test"][d]]) for p in phases],label=d)
                ax.set_title(s+" / "+schedule,fontsize=9)
                if j==0: ax.set_ylabel("Held-out latent L1")
        axs[0,0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(OUT/"native_projection_retention.svg")
        plt.close(fig)
        write(OUT/"audit.json",dict(status="matched_factual_native_prediction",results=q,primary_history_contrasts=contrasts,
            limits="Six RoboJEPA sizes, one architecture family; recorded motion conditioned, no counterfactual action truth, no hardware, no unseen-embodiment or necessity claim. Descriptive cohorts."))
        return
    require(a.size is not None, "Specify size")
    verify_upstream(a.upstream)
    sys.path.insert(0, str(a.upstream.resolve()))
    if a.stage == "prepare":
        prepare(a.upstream,a.size)
        return
    import torch
    require(torch.cuda.is_available(), "GPU required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    dtype = getattr(torch,a.precision)
    require(dtype != torch.bfloat16 or torch.cuda.is_bf16_supported(), "Native BF16 unsupported; choose precision explicitly for entire panel")
    roots = read(a.roots)
    require(set(roots) == set(DOMAINS), "Five real publisher-format corpus roots required")
    wm, lock = load(a.upstream,a.size,"cuda")
    banks, ledger = clip_bank(a.upstream,wm,roots,a.ntrain,a.ntest,"cuda",dtype)
    contract = dict(size=a.size,lock=lock,precision=a.precision,ntrain=a.ntrain,ntest=a.ntest,ledger=ledger,
                    implementation=sha(Path(__file__)))
    frozen = evaluate(wm,banks,a.ntrain,"cuda",dtype,ARMS)
    continual = {s: train_projection(wm,banks,a.ntrain,s,"cuda",dtype) for s in ("forward","reverse","interleaved")}
    write(OUT/a.size/"results.json",dict(**contract,frozen=frozen,continual=continual))


if __name__ == "__main__":
    main()
