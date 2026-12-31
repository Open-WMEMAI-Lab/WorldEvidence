"""Audit nested source budgets and the instrumented shared beam implementation."""
import ctypes as ct, json, sys, hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from experiment import SIZES,fit_ridge,BEAM,hashfile
from physics import ACTIONS
def main():
    out=ROOT/'run'
    original=np.load(ROOT.parent/'run/weights.npz')
    with np.load(ROOT.parent/'run/train.npz') as source: data={key:source[key] for key in ('x','y','mode')}
    with np.load(ROOT.parent/'run/development.npz') as source: dev={key:source[key] for key in ('x','y','mode')}
    lock=json.loads((out/'training_lock.json').read_text())
    assert hashfile(ROOT.parent/'run/train.npz')==lock['training_sha256']
    assert hashfile(ROOT.parent/'run/development.npz')==lock['development_sha256']
    previous=set()
    records={}
    for z in SIZES:
        with np.load(out/f'weights_{z}.npz') as a:
            idx=a['indices'];x=data['x'][idx];y=data['y'][idx];m=data['mode'][idx]
            assert len(idx)==len(set(idx))==z
            assert previous.issubset(set(idx));previous=set(idx)
            for k in range(4):
                take=m==k
                assert take.sum()==z//4
                np.testing.assert_array_equal(idx[take],np.flatnonzero(data['mode']==k)[:z//4])
                np.testing.assert_array_equal(a['bank'][k],fit_ridge(x[take],y[take]))
                residual=dev['x'][dev['mode']==k]@a['bank'][k]-dev['y'][dev['mode']==k]
                scale=np.maximum(np.sqrt(np.mean(residual*residual,axis=0)),[.005,.005,.05,.05])
                np.testing.assert_array_equal(a['scale'][k],scale)
            np.testing.assert_array_equal(a['pooled'],fit_ridge(x,y))
            if z==9600:
                for key in ('bank','pooled','scale'):np.testing.assert_array_equal(a[key],original[key])
        assert hashfile(out/f'weights_{z}.npz')==lock['weights'][str(z)]['weights_sha256']
        records[str(z)]={'complete_trajectories_per_mode':z//80,'locked_fit_exact':True}
    ref=ct.CDLL(str(ROOT.parent/'depth_study/beam.so')).bank_beam
    ref.argtypes=BEAM.argtypes;ref.restype=ct.c_int
    rng=np.random.default_rng(19261227);n=0
    for i in rng.integers(0,len(dev['x']),512):
        s=np.ascontiguousarray(dev['x'][i,1:5],dtype=np.float64)
        w=np.ascontiguousarray(original['bank'][int(dev['mode'][i])],dtype=np.float64)
        H=int(rng.integers(1,11));g=np.ascontiguousarray(rng.uniform([.1,-.2],[.33,.2],(H,2)),dtype=np.float64)
        pause=np.ascontiguousarray(rng.integers(0,2,H),dtype=np.int32)
        menu=np.ascontiguousarray(ACTIONS,dtype=np.float64)
        for mode in [0,1,2]:
            info=np.zeros(5,np.int32);check=np.zeros(3,np.int32)
            args=(s.ctypes.data,menu.ctypes.data,w.ctypes.data,g.ctypes.data,pause.ctypes.data,H,mode)
            a=BEAM(*args,info.ctypes.data);b=ref(*args,check.ctypes.data)
            assert a==b and np.array_equal(info[:3],check)
            n+=1
    record={'nested_training':records,'parent_full_source_weights_exact':True,'shared_beam_equivalence_queries':n,'shared_beam_action_and_original_diagnostics_exact':True}
    (out/'source_verification.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))
if __name__=='__main__':main()
