"""Export V6 matched rollout frames."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from matplotlib import font_manager

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def checked(p):
    if sha(p)!=json.loads(p.with_suffix(".json").read_text())["sha256"]:raise RuntimeError(f"Invalid shard {p}")
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def font(size,bold=False):
    return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",weight="bold" if bold else "normal")),size)
def main():
    ap=argparse.ArgumentParser()
    for k in ("data","rgb","figures","out"):ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--rendered",type=Path);ap.add_argument("--ffmpeg",required=True);a=ap.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    m=json.loads((a.data/"manifest.json").read_text());receipt=json.loads((a.figures/"complete.json").read_text())
    if receipt["physical_manifest_sha"]!=sha(a.data/"manifest.json") or receipt["rgb_manifest_sha"]!=sha(a.rgb/"manifest.json") or receipt["episodes_checked"]!=2560:raise RuntimeError("Full figure audit required")
    rendered=None
    if a.rendered:
        rendered=json.loads((a.rendered/"complete.json").read_text())
        if rendered["physical_manifest_sha"]!=receipt["physical_manifest_sha"] or rendered["episodes"]!=len(receipt["selected"]):raise RuntimeError("Wrong high-resolution render set")
    groups={}
    for row in receipt["selected"]:groups.setdefault((row["task"],row["split"],row["seed"]),[]).append(row)
    manifest=[]
    for (task,split,seed),rows in groups.items():
        if [r["method"] for r in rows]!=m["methods"]:raise RuntimeError("Method order mismatch")
        images=[];physical=[]
        for row in rows:
            rel=Path(task)/split/f'{seed}-{row["method"]}.npz';p=a.data/rel;rp=a.rgb/rel
            d=checked(p);r=checked(rp)["rgb"]
            if sha(p)!=row["physical_sha"] or sha(rp)!=row["rgb_sha"]:raise RuntimeError("Figure selection changed")
            if a.rendered:
                hp=a.rendered/rel;r=checked(hp)["rgb"]
                if json.loads(hp.with_suffix(".json").read_text())["physical_sha"]!=sha(p):raise RuntimeError("High-res source mismatch")
            if r.shape[0]!=15 or r.shape[-1]!=3 or r.dtype!=np.uint8:raise RuntimeError("RGB shape")
            images.append(r);physical.append(d)
        # All displayed frames are recorded states at 8-step intervals (0.32 s).
        size=384;W=960;H=960
        frames=[]
        for j,t in enumerate(m["frame_steps"]):
            canvas=Image.new("RGB",(W,H),"#ffffff");draw=ImageDraw.Draw(canvas)
            draw.text((24,12),f"{task}  |  {split}  |  seed {seed}",font=font(24,True),fill="#172033")
            draw.text((24,44),f"Recorded step {t}/112  •  {t*.04:.2f} s  •  {'before' if t<56 else 'after'} replanning",font=font(18),fill="#405068")
            for i,(row,d,r) in enumerate(zip(rows,physical,images)):
                x=44+(i%2)*460;y=80+(i//2)*438
                image=Image.fromarray(r[j]).resize((size,size),Image.Resampling.LANCZOS)
                canvas.paste(image,(x,y+26))
                dist=np.linalg.norm(d["raw"][t,3:5]-d["goal"])
                final="SUCCESS" if bool(d["success"]) else "FAILURE"
                draw.text((x,y),f'{row["method"].upper()}  |  goal distance {100*dist:.1f} cm',font=font(16,True),fill="#172033")
                draw.text((x,y+412),f'Final U={float(d["utility"]):.3f}  |  {final}',font=font(15),fill="#405068")
            frames.append(np.asarray(canvas).tobytes())
        dst=out/f"{task}-{split}-{seed}.mp4"
        cmd=[a.ffmpeg,"-v","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size",f"{W}x{H}","-framerate","25/8","-i","-","-an","-c:v","libx264","-preset","medium","-crf","18","-pix_fmt","yuv420p","-r","25","-movflags","+faststart",str(dst)]
        subprocess.run(cmd,input=b"".join(frames),check=True)
        if not dst.is_file() or not dst.stat().st_size:raise RuntimeError("Missing video")
        subprocess.run([a.ffmpeg,"-v","error","-i",str(dst),"-f","null","-"],check=True)
        poster=Image.new("RGB",(W*3,H),"white")
        for col,j in enumerate((0,7,14)):poster.paste(Image.frombytes("RGB",(W,H),frames[j]),(W*col,0))
        poster_path=dst.with_suffix(".png");poster.save(poster_path)
        manifest.append(dict(file=dst.name,sha256=sha(dst),poster=poster_path.name,poster_sha256=sha(poster_path),task=task,split=split,seed=seed,methods=m["methods"],source_resolution=list(images[0].shape[1:3]),recorded_frames=15,steps=m["frame_steps"],seconds_per_recorded_frame=.32))
        print("Actual matched video:",dst.name,flush=True)
    (out/"complete.json").write_text(json.dumps(dict(status="actual_v6_matched_videos",physical_manifest_sha=receipt["physical_manifest_sha"],videos=manifest,selection="fixed first test seed per task/cohort, all four methods",note="Videos use saved states. Each observation is held for 0.32 s; no interpolated robot states. Goal distance is evaluator-only. Final outcome labels are retrospective."),indent=2))
if __name__=="__main__":main()
