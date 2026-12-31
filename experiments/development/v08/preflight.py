"""Restore V7 using the verified runtime and saved fits."""
import argparse
import json
import runpy
import subprocess
from pathlib import Path

import numpy as np
import torch

from .branch_model_v8 import WEIGHTS, PROBES, verify_v7
from .restore_v8 import restore
from .visual_dynamics import build, UPSTREAM


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    a = p.parse_args()

    # Invalidate a previous success receipt before checking this runtime.
    a.receipt.unlink(missing_ok=True)
    root = Path(__file__).resolve().parents[1]
    # Absolute path avoids conflicts with third-party packages named "tests".
    runpy.run_path(str(root / "tests" / "test_v8_metrics.py"), run_name="__main__")

    from transformers import Dinov2Model
    import matplotlib
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU before continuing V8")
    dev = torch.device("cuda:0")
    # Execute a CUDA operation, not merely a device-name lookup.
    x = torch.eye(8, device=dev)
    torch.testing.assert_close(x @ x, x)
    torch.cuda.synchronize(dev)
    print("CUDA execution verified:", torch.__version__, torch.cuda.get_device_name(dev), flush=True)

    restored = restore(a.input, a.out).resolve()
    verify_v7(restored)
    checked = []
    for name in WEIGHTS:
        ctx = int(name.split("-")[0].removeprefix("context"))
        model, _ = build(a.upstream, ctx)
        state = torch.load(restored / name / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(dev).eval()
        with np.load(restored / "evaluation" / (name + "-probe.npz"), allow_pickle=False) as z:
            for key, shape in {"mean": (128,), "scale": (128,), "beta": (129, 3)}.items():
                if z[key].shape != shape or not np.isfinite(z[key]).all():
                    raise RuntimeError(f"Invalid original probe: {name}/{key}")
            if np.any(z["scale"] <= 0):
                raise RuntimeError(f"Nonpositive probe scale: {name}")
        checked.append(name)
        print("Strict original V7 load:", name, flush=True)
        del model, state
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()

    receipt = dict(status="v8_preflight_passed", v7=str(restored),
                   weights=checked, probes=len(PROBES), torch=str(torch.__version__),
                   gpu=torch.cuda.get_device_name(dev), upstream=UPSTREAM,
                   git=subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
                   note="Runtime and original checkpoint checks only; no V8 research result.")
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2))
    tmp.replace(a.receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
