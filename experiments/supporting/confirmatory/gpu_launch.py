"""Run native adaptation and MPC across two GPUs, validating each subprocess and its outputs."""
from pathlib import Path
import argparse,hashlib,json,os,sys,shutil,subprocess,zipfile,time
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
def digest(f):
 with Path(f).open('rb') as b:return hashlib.file_digest(b,'sha256').hexdigest()
def verify_protocol(p):
 assert digest(p/'protocol.json')==(p/'protocol_frozen.sha256').read_text().split()[0]
def run(args,log=None,env=None,cwd=None):
 args=[str(x) for x in args]
 if log is None:subprocess.run(args,check=True,env=env,cwd=cwd);return
 with Path(log).open('a') as f:
  f.write('\nCOMMAND '+str(args)+'\n');f.flush()
  subprocess.run(args,check=True,stdout=f,stderr=subprocess.STDOUT,env=env,cwd=cwd)
def change_once(path,old,new):
 s=path.read_text();assert s.count(old)==1,(str(path),old);path.write_text(s.replace(old,new))
def setup(args):
 """Create fresh stage workspace. GPU code is the native CPU harness, with fail-closed atomic writes."""
 plan=json.loads((ROOT/'gpu_plan.json').read_text())
 src=ROOT/('planning' if args.stage=='planning' else 'correspondence');verify_protocol(src)
 dst=args.out/args.stage
 if dst.exists():
  verify_protocol(dst);return dst
 dst.mkdir(parents=True)
 for p in src.iterdir():
  if p.is_file() and p.suffix in {'.py','.yaml','.json'} and p.name not in {'planning_analysis.json'}:shutil.copy2(p,dst/p.name)
 cfg=json.loads((src/'protocol.json').read_text())
 if args.stage=='planning':
  cfg['gpu_budget'].update({k:v for k,v in plan['planning'].items() if k in ['max_iter','n_taken_actions','horizon','num_samples','topk','opt_steps','mechanism_switch_raw_steps']})
  # Make any newly written receipt atomic; only skip valid result/evidence pairs on resume.
  f=dst/'native_mpc.py'
  change_once(f,'if (out/"result.json").exists():continue','if (out/"result.json").exists():\n                    with np.load(out/"evidence.npz",allow_pickle=False) as check:\n                        assert len(check["states"])==json.loads((out/"result.json").read_text())["raw_actions"]+1\n                    continue')
  # Native planner source unmodified. Seed per context and GPU process.
  for path in [f]:
   s=path.read_text().replace('import argparse,csv,json,hashlib,os,random,time,sys,platform','import argparse,csv,json,hashlib,os,random,time,sys,platform')
   s=s.replace('torch.set_num_threads(a.threads)','torch.set_num_threads(a.threads)\n    torch.backends.cuda.matmul.allow_tf32=False\n    torch.backends.cudnn.allow_tf32=False\n    torch.backends.cudnn.benchmark=False')
   path.write_text(s)
 else:
  if args.stage=='correspondence96':cfg['test_seeds']=cfg['gpu_test_seeds']
  cfg['stage']='Native GPU independent '+args.stage+' cohort; same estimator, separate device.'
  f=dst/'generate.py'
  change_once(f,'if dest.exists():continue','if dest.exists():\n            with np.load(dest,allow_pickle=False) as check:assert int(check["seed"])==s\n            continue')
  change_once(f,'z=generate(s,i);np.savez_compressed(dest,**z)','z=generate(s,i);tmp=dest.with_suffix(".tmp")\n        with tmp.open("wb") as f:np.savez_compressed(f,**z)\n        tmp.replace(dest)')
  f=dst/'native.py'
  change_once(f,"if dest.exists():continue","if dest.exists():\n            with np.load(dest,allow_pickle=False) as check:assert str(check['data_sha256'])==digest(a.data/f'{seed}.npz')\n            continue")
  change_once(f,"np.savez_compressed(dest,**out);print('NATIVE_COMPLETE',a.split,seed,round(time.perf_counter()-start,2),flush=True)","tmp=dest.with_suffix('.tmp')\n        with tmp.open('wb') as f:np.savez_compressed(f,**out)\n        tmp.replace(dest);print('NATIVE_COMPLETE',a.split,seed,round(time.perf_counter()-start,2),flush=True)")
  change_once(f,'torch.set_num_threads(a.threads)','torch.set_num_threads(a.threads)\n    torch.backends.cuda.matmul.allow_tf32=False\n    torch.backends.cudnn.allow_tf32=False\n    torch.backends.cudnn.benchmark=False')
 (dst/'protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
 (dst/'protocol_frozen.sha256').write_text(digest(dst/'protocol.json')+'  protocol.json\n')
 (dst/'gpu_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
 return dst
def gpu_info():
 import torch
 assert torch.cuda.is_available() and torch.cuda.device_count()==2,'Select Kaggle GPU T4 x2. No CPU fallback.'
 g=[]
 for i in range(2):
  p=torch.cuda.get_device_properties(i);assert 'T4' in p.name and p.total_memory>14*1024**3,(i,p)
  g.append({'index':i,'name':p.name,'memory_bytes':p.total_memory,'capability':torch.cuda.get_device_capability(i)})
 return {'torch':torch.__version__,'cuda':torch.version.cuda,'gpus':g}
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--stage',required=True,choices=['correspondence96','correspondence48','planning'])
 p.add_argument('--source-ada',type=Path,required=True);p.add_argument('--source-optta',type=Path,required=True)
 p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--batch-start',type=int,default=0);p.add_argument('--batches',type=int,default=1);p.add_argument('--prepare-only',action='store_true')
 args=p.parse_args()
 dst=setup(args)
 if args.prepare_only:print('Prepared only; no model execution.',dst);return
 info=gpu_info();args.out.mkdir(parents=True,exist_ok=True);(dst/'gpu_info.json').write_text(json.dumps(info,indent=2)+'\n')
 cfg=json.loads((dst/'protocol.json').read_text());assert digest(args.checkpoint)==cfg['checkpoint_sha256']
 parts=16 if args.stage=='planning' else 12
 assert args.batch_start>=0 and args.batches>=1 and (args.batch_start+args.batches)*2<=parts
 def worker(part,gpu):
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
  log=dst/f'part_{part:02d}.log'
  if args.stage=='planning':
   for backend,source in [('ada',args.source_ada),('optta',args.source_optta)]:
    run([sys.executable,dst/'native_mpc.py','--source',source,'--checkpoint',args.checkpoint,'--backend',backend,'--split','test','--device','cuda:0','--threads',2,'--part',part,'--parts',parts,'--gpu-budget'],log,env,cwd=dst)
  else:
   run([sys.executable,dst/'generate.py','--source',args.source_ada,'--split','test','--part',part,'--parts',parts],log,env,cwd=dst)
   run([sys.executable,dst/'native.py','--source',args.source_ada,'--checkpoint',args.checkpoint,'--split','test','--device','cuda:0','--threads',2,'--part',part,'--parts',parts],log,env,cwd=dst)
  return part
 for batch in range(args.batch_start,args.batch_start+args.batches):
  print('START',args.stage,'batch',batch,flush=True)
  with ThreadPoolExecutor(max_workers=2) as pool:
   fs=[pool.submit(worker,2*batch+gpu,gpu) for gpu in range(2)]
   for f in fs:print('COMPLETE part',f.result(),flush=True)
  if args.stage=='planning':script=[sys.executable,dst/'analyze_planning.py','--gpu-budget','--allow-partial']
  else:script=[sys.executable,dst/'analyze_confirm.py','--allow-partial']
  run(script,cwd=dst,log=dst/'analysis_progress.log')
  # Hash completed stage files; export after every batch so quota interruption does not require starting over.
  with (dst/'GPU_SHA256SUMS').open('w') as f:
   for path in sorted(dst.rglob('*')):
    if path.is_file() and path.name!='GPU_SHA256SUMS' and '__pycache__' not in path.parts:f.write(f'{digest(path)}  {path.relative_to(dst)}\n')
  out=args.out/f'{args.stage}_checkpoint'
  tmp=shutil.make_archive(str(out)+'_tmp','zip',root_dir=args.out,base_dir=dst.name)
  Path(tmp).replace(str(out)+'.zip')
  print('SAFE BATCH CHECKPOINT',str(out)+'.zip',flush=True)
if __name__=='__main__':main()
