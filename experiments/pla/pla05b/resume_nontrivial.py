"""Resume the original experiment with one prediction worker, retaining its frozen models, data, controls and criteria. Regenerated inputs must match the original archive hash."""
from pathlib import Path
import hashlib, numpy as np, joblib, nontrivial
ROOT=Path(__file__).resolve().parent
expected={n.strip().removeprefix('./'):h for h,n in (line.split(maxsplit=1) for line in (ROOT/'SHA256SUMS').read_text().splitlines())}
old_gen=nontrivial.gen
old_load=joblib.load

def gen(name,args):
 p=ROOT/(name+'.npz')
 if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==expected.get(p.name):
  with np.load(p,allow_pickle=False) as d:result={k:d[k] for k in d.files}
  assert len(result['seed'])==len(args)
  print('Reuse exact original data',name,flush=True);return result
 return old_gen(name,args)
def load(*args,**kwargs):
 result=old_load(*args,**kwargs)
 if isinstance(result,list):
  for model in result:
   if hasattr(model,'n_jobs'):model.n_jobs=1
 return result
nontrivial.gen=gen
joblib.load=load
if __name__=='__main__':nontrivial.main()
