"""Apply deterministic observation shifts before the native encoder while preserving future targets and physical conditioning."""
import hashlib

import torch
import torch.nn.functional as F

SHIFTS = ("clean", "dim", "noise", "blur", "occlusion", "delay")
PREFIX = 8


def digest(t):
    t = t.detach().cpu().contiguous()
    h = hashlib.sha256(str((tuple(t.shape), str(t.dtype))).encode())
    h.update(t.numpy().tobytes())
    return h.hexdigest()


def transform(video, shift, key):
    """CPU float32 normalized [C,V,T,H,W] tensor; no mutation of source."""
    if shift not in SHIFTS or video.device.type != "cpu" or video.dtype != torch.float32:
        raise ValueError("Invalid shift or publisher tensor dtype/device")
    if video.ndim != 5 or video.shape[0] != 3 or video.shape[2] != 16 or min(video.shape[-2:]) < 8:
        raise ValueError("Invalid native video shape")
    if not torch.isfinite(video).all():
        raise ValueError("Nonfinite native RGB")
    x = video[:, :, :PREFIX].clone()
    if shift == "clean":
        return x
    if shift == "delay":
        return x[:, :, [max(0, t-2) for t in range(PREFIX)]]
    mean = x.new_tensor((.485,.456,.406)).view(3,1,1,1,1)
    std = x.new_tensor((.229,.224,.225)).view(3,1,1,1,1)
    rgb = x*std+mean
    if rgb.min() < -1e-4 or rgb.max() > 1.0001:
        raise ValueError("Unexpected publisher pixel normalization")
    rgb = rgb.clamp(0,1)
    if shift == "dim":
        rgb = rgb * .5
    elif shift == "noise":
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
        rng = torch.Generator(device="cpu").manual_seed(seed)
        rgb = (rgb + .05*torch.randn(rgb.shape,generator=rng)).clamp(0,1)
    elif shift == "blur":
        c,v,t,h,w = rgb.shape
        images = rgb.permute(1,2,0,3,4).reshape(v*t,c,h,w)
        images = F.avg_pool2d(F.pad(images,(3,3,3,3),mode="reflect"),7,stride=1)
        rgb = images.reshape(v,t,c,h,w).permute(2,0,1,3,4)
    elif shift == "occlusion":
        h,w = rgb.shape[-2:]
        rgb[..., h//4:3*h//4, w//4:3*w//4] = .5
    return ((rgb-mean)/std).contiguous()


def advantage(control, factual):
    if not all(0 <= x < float("inf") for x in (control,factual)):
        raise ValueError("Invalid error")
    return 0.0 if control+factual == 0 else (control-factual)/(control+factual)


def regret(rows):
    """Source-only selected schedule evaluated on independent test rows.
    Each row is a complete schedule -> horizon-mean nonnegative error table.
    """
    arms = ("early","late","uniform")
    if not rows or any(set(r) != set(arms) for r in rows):
        raise ValueError("Incomplete schedule table")
    if any(not 0 <= x < float("inf") for r in rows for x in r.values()):
        raise ValueError("Invalid schedule error")
    means = {a:sum(r[a] for r in rows)/len(rows) for a in arms}
    return means


def select(source, test):
    a,b = regret(source),regret(test)
    chosen = min(a,key=a.get)
    best = min(b,key=b.get)
    return dict(selected=chosen, source_means=a, test_means=b,
                test_best=best, selection_regret=b[chosen]-b[best])
