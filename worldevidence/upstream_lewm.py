"""Execute the original LeWM TwoRoom evaluation separately from V3."""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

CODE="8edfeb336732b5f3ce7b8b210d0ba370a09e2cac"
DATA="6903a2de048b13819d812da0b4dd661290bc01e4"
MODEL="77adaae0bc31deab21c93740d1f8bb947cd0bdec"
HF="quentinll/lewm-tworooms"

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""): h.update(b)
    return h.hexdigest()

def run(*a,cwd=None,env=None):
    subprocess.run(list(map(str,a)),cwd=cwd,env=env,check=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--work",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    work=args.work.resolve(); out=args.out.resolve()
    work.mkdir(parents=True,exist_ok=True); out.mkdir(parents=True,exist_ok=True)
    src=work/"le-wm"; home=work/"data"
    home.mkdir(exist_ok=True)
    os.environ.update(STABLEWM_HOME=str(home),HF_HOME=str(work/"hf"),MUJOCO_GL="egl",
                      MPLBACKEND="Agg", MPLCONFIGDIR=str(work/"mplconfig"))
    # Kaggle inherits its notebook-only inline backend into isolated Python.
    # Set a headless renderer before any indirect matplotlib import.
    (work/"mplconfig").mkdir(exist_ok=True)
    print("Headless backend:", os.environ["MPLBACKEND"], flush=True)
    # Resolve the complete HF compatibility set together, before evaluation.
    requirements=Path(__file__).resolve().parents[1]/"requirements-lewm-compat.txt"
    for line in requirements.read_text().splitlines():
        if not line.strip() or line.startswith("#"): continue
        name,version=line.split("==")
        if md.version(name)!=version:
            raise RuntimeError(f"{name}: expected {version}, found {md.version(name)}; install {requirements.name}")
        print(f"{name}=={version}", flush=True)
    (out/"complete.json").unlink(missing_ok=True)
    import torch
    import zstandard as zstd
    from huggingface_hub import hf_hub_download
    # Import optional IO directly: upstream otherwise suppresses ImportError.
    import h5py
    import hdf5plugin
    import imageio
    import imageio_ffmpeg
    from stable_worldmodel.data.formats.hdf5 import HDF5Dataset
    import stable_worldmodel as swm
    if swm.data.HDF5Dataset is not HDF5Dataset:
        raise RuntimeError("Upstream HDF5 reader not registered")
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    encoders=subprocess.check_output([ffmpeg,"-hide_banner","-encoders"],text=True,stderr=subprocess.STDOUT)
    if "libx264" not in encoders:
        raise RuntimeError("Original video writer requires FFmpeg libx264")
    print("Native HDF5 reader and FFmpeg libx264 available", flush=True)
    os.environ["HYDRA_FULL_ERROR"]="1"
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if not src.exists(): run("git","clone","https://github.com/lucas-maes/le-wm.git",src)
    run("git","checkout","--detach",CODE,cwd=src)
    if subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=src,text=True).strip():
        raise RuntimeError("Upstream tracked source modified")
    modeldir=work/"weights"; modeldir.mkdir(exist_ok=True)
    for name in ("config.json","weights.pt"):
        hf_hub_download(HF,name,revision=MODEL,local_dir=modeldir)
    # The released JSON is a Hydra object graph, not constructor kwargs.
    # eval.py already calls stable_worldmodel.wm.utils.load_pretrained.
    # Give that official loader the exact pinned local weights/config pair.
    weights=modeldir/"weights.pt"
    from stable_worldmodel.wm.utils import load_pretrained
    print("Checking pinned official checkpoint with native loader", flush=True)
    model=load_pretrained(str(weights))
    if not isinstance(model, torch.nn.Module) or not callable(getattr(model,"get_cost",None)):
        raise RuntimeError("Official checkpoint is not a planning cost model")
    # Native loader uses strict state_dict loading. Confirm keys and values
    # independently so a future loader change cannot silently skip weights.
    state=torch.load(weights,map_location="cpu",weights_only=True)
    actual=model.state_dict()
    if actual.keys()!=state.keys() or any(not torch.equal(actual[k].cpu(),v.cpu()) for k,v in state.items()):
        raise RuntimeError("Loaded model differs from the released state dict")
    print("Native checkpoint verified:", type(model).__module__, type(model).__name__, flush=True)
    del model, state, actual
    print("Checking original TwoRoom dataset", flush=True)
    archive=Path(hf_hub_download(HF,"tworoom.tar.zst",repo_type="dataset",revision=DATA,local_dir=work/"download"))
    h5=home/"tworoom.h5"; receipt=home/"dataset_receipt.json"
    archive_hash=sha(archive)
    if not receipt.exists():
        pending=h5.with_suffix(".partial")
        pending.unlink(missing_ok=True)
        with archive.open("rb") as raw, zstd.ZstdDecompressor().stream_reader(raw) as reader:
            with tarfile.open(fileobj=reader,mode="r|") as tar:
                found=False
                for item in tar:
                    if not item.isfile() or Path(item.name).name!="tworoom.h5": continue
                    if found: raise RuntimeError("Duplicate dataset")
                    if shutil.disk_usage(home).free<item.size+2**30:
                        raise RuntimeError(f"Not enough scratch space for {item.size} bytes")
                    with tar.extractfile(item) as inp, pending.open("wb") as f:
                        shutil.copyfileobj(inp,f,2**20)
                    if pending.stat().st_size!=item.size: raise RuntimeError("Incomplete extraction")
                    found=True
                if not found: raise RuntimeError("Official archive lacks tworoom.h5")
        pending.replace(h5)
        receipt.write_text(json.dumps(dict(archive_sha=archive_hash,h5_sha=sha(h5),revision=DATA)))
    rec=json.loads(receipt.read_text())
    if rec["revision"]!=DATA or rec["archive_sha"]!=archive_hash or rec["h5_sha"]!=sha(h5): raise RuntimeError("Dataset mismatch")
    # Support both the original and newer HDF5 cache layouts, without a copy.
    dataset_dir=home/"datasets"; dataset_dir.mkdir(exist_ok=True)
    link=dataset_dir/h5.name
    if not link.exists(): link.symlink_to(h5)
    if not link.samefile(h5): raise RuntimeError("Conflicting TwoRoom dataset")
    # Verify access to a released observation with the upstream reader.
    # Perform this I/O check before evaluation.
    reader=HDF5Dataset("tworoom",cache_dir=home)
    if not Path(reader.h5_path).samefile(h5):
        raise RuntimeError("Upstream reader resolved different data")
    required={"pixels","action","proprio","step_idx"}
    if not required.issubset(reader.column_names) or not ({"episode_idx","ep_idx"} & set(reader.column_names)):
        raise RuntimeError(f"Unexpected original dataset columns: {reader.column_names}")
    row=reader.get_row_data(0)
    print("Original dataset readable:", len(reader), "rows; pixels", row["pixels"].shape, flush=True)
    if reader.h5_file is not None: reader.h5_file.close()
    del reader, row
    meta=dict(matplotlib_backend=os.environ["MPLBACKEND"],upstream_commit=CODE,dataset_revision=DATA,model_revision=MODEL,
        dataset=rec,weights_sha=sha(weights),config_sha=sha(modeldir/"config.json"),
        checkpoint_loader="stable_worldmodel.wm.utils.load_pretrained",
        gpu=torch.cuda.get_device_name(0),packages=sorted(f"{d.metadata['Name']}=={d.version}" for d in md.distributions() if d.metadata["Name"]))
    (out/"provenance.json").write_text(json.dumps(meta,indent=2))
    result=modeldir/"tworoom_results.txt"
    (out/"complete.json").unlink(missing_ok=True)
    (out/result.name).unlink(missing_ok=True)
    result.unlink(missing_ok=True)
    cmd=[sys.executable,"-u","eval.py","--config-name=tworoom.yaml",f"policy={weights}"]
    print("Starting official 50-episode evaluation", flush=True)
    (out/"command.json").write_text(json.dumps(cmd,indent=2))
    with (out/"evaluation.log").open("w") as log:
        proc=subprocess.Popen(cmd,cwd=src,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout:
            log.write(line); log.flush(); print(line,end="",flush=True)
        if proc.wait(): raise RuntimeError("Official evaluation failed; inspect log")
    if not result.exists() or "==== RESULTS ====" not in result.read_text(): raise RuntimeError("Missing official metrics")
    shutil.copy2(result,out/result.name)
    (out/"complete.json").write_text(json.dumps(dict(status="official_pretrained_id_evaluation",result_sha=sha(out/result.name)),indent=2))
if __name__=="__main__": main()
