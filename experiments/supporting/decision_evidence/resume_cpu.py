"""Resume the fixed CPU test cohorts and reject incomplete measurements."""
import argparse,concurrent.futures,os,sys,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--confirmatory',type=Path,required=True);p.add_argument('--ada',type=Path,required=True);p.add_argument('--optta',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--stage',required=True,choices=['correspondence','planning']);p.add_argument('--workers',type=int,default=2);p.add_argument('--threads',type=int,default=2);a=p.parse_args()
 assert a.workers>0 and a.threads>0
 root=a.confirmatory.resolve();stage=root/a.stage;env=os.environ.copy();env.update(OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1')
 def run(args,log=None):
  args=[str(x) for x in args]
  if log is None:subprocess.run(args,check=True,env=env,cwd=stage);return
  with (stage/log).open('a') as f:
   f.write('\nRESUME '+str(args)+'\n');f.flush();subprocess.run(args,check=True,env=env,cwd=stage,stdout=f,stderr=subprocess.STDOUT)
 # Existing partial records must pass analysis integrity checks before native code skips files.
 if a.stage=='correspondence':
  run([sys.executable,stage/'analyze_confirm.py','--allow-partial'])
  jobs=[([sys.executable,stage/'native.py','--source',a.ada.resolve(),'--checkpoint',a.checkpoint.resolve(),'--split','test','--part',i,'--parts',a.workers,'--threads',a.threads],f'cpu_resume_part{i}.log') for i in range(a.workers)]
 else:
  run([sys.executable,stage/'analyze_planning.py','--allow-partial'])
  jobs=[([sys.executable,stage/'native_mpc.py','--source',source.resolve(),'--checkpoint',a.checkpoint.resolve(),'--backend',b,'--split','test','--threads',a.threads],f'cpu_resume_{b}.log') for b,source in [('ada',a.ada),('optta',a.optta)]]
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as e:
  fs=[e.submit(run,args,log) for args,log in jobs]
  for f in fs:f.result()
 if a.stage=='correspondence':
  run([sys.executable,stage/'analyze_confirm.py'])
  run([sys.executable,HERE/'score_native.py','--source',stage])
 else:run([sys.executable,stage/'analyze_planning.py'])
if __name__=='__main__':main()
