import json,sys
import numpy as np
from generate import ROOT,load,target
def qualification(split):
    ds=list(load(split));assert len(ds)>0
    y=np.stack([target(d) for d in ds]);diff=y[:,1]-y[:,0];idx=[np.argmin(abs(ds[0]['actions']-a)) for a in [.06,.10,.14]]
    maxcenter=float(abs(diff[:,0,:,:3]).max());exact=int(sum(np.array_equal(d['prior'][0],d['prior'][1]) for d in ds));effect=np.mean(abs(diff[:,2,idx,2]),axis=-1)*1000
    result={'split':split,'contexts':len(ds),'center_max_pose_diff_m':maxcenter,'identical_prior_pairs':exact,'mean_true_yaw_contrast_mm':float(effect.mean()),'min_true_yaw_contrast_mm':float(effect.min()),'oracle':{}}
    for j,off in enumerate(ds[0]['offsets']):
        goals=np.array([.04,.08,.12]) if j==0 else -np.sign(off)*.1*np.array([.08,.16])
        pred=y[:,:,j,:,0 if j==0 else 2];err=abs(pred[...,None]-goals).min(axis=2)
        ok=(err<=(.005 if j==0 else .003)).mean(axis=(0,2))
        result['oracle'][str(float(off))]={'success_per_width':ok.tolist(),'mean_error_mm':float(err.mean()*1000)}
    result['qualification']=bool(maxcenter<=1e-7 and exact==len(ds) and effect.mean()>=5 and min(result['oracle']['0.0']['success_per_width'])>=.9 and min(result['oracle']['0.024']['success_per_width'])>=.9)
    return result
if __name__=='__main__':
    r=qualification(sys.argv[1]);print(json.dumps(r,indent=2));(ROOT/f'qualification_{sys.argv[1]}.json').write_text(json.dumps(r,indent=2)+'\n')
