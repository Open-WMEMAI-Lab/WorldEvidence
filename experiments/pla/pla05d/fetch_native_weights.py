"""Retrieve the two pinned checkpoints and verify their hashes."""
import hashlib, os
from pathlib import Path
from huggingface_hub import hf_hub_download
import shutil
ROOT = Path(__file__).resolve().parent
ITEMS = [
    ("lerobot/vqbet_pusht", "7ce0176df21f24097fec4f1d3ffbb95573eaffc3", "model.safetensors", "vqbet/model.safetensors", "2b1f2e478621f91a00c36cfa0dc06bf8f5ab1cc7d1bc1d86f58e53fec33b866b"),
    ("quentinll/lewm-pusht", "22b330c28c27ead4bfd1888615af1340e3fe9052", "weights.pt", "lewm_ckpt/weights.pt", "48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607")
]
def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
for repo, rev, name, output, expected in ITEMS:
    path = ROOT/output
    if path.exists():
        if digest(path)!=expected:
            raise RuntimeError(f"Existing file differs: {path}; preserve it before resolving")
    else:
        downloaded = hf_hub_download(repo_id=repo, revision=rev, filename=name)
        if digest(downloaded)!=expected:
            raise RuntimeError("Downloaded content hash mismatch: "+repo)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp=path.with_suffix(path.suffix+".partial")
        shutil.copyfile(downloaded, tmp)
        os.replace(tmp,path)
    print("verified", output, expected)
