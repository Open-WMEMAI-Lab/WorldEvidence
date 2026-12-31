import json, pathlib, numpy as np
R=pathlib.Path(__file__).resolve().parent/'results/cube_gripper_carry'
p=R/'harder_appearance';s=json.loads((p/'result.json').read_text());d=np.load(p/'predictions.npz')
f=np.load(R/'brightness_confirmation/fit_hashes.npz');t=np.load(R/'test_predictions.npz');c=np.load(R/'brightness_confirmation/predictions.npz')
assert not set(d['ids'])&(set(f['train_ids'])|set(f['dev_ids'])|set(t['ids'])|set(c['ids']))
assert not set(d['query_hash'])&(set(f['train_hash'])|set(f['dev_hash'])|set(t['hashes'])|set(c['query_hash']))
b=d['target'];q=d['current']
for name,v in s['metrics'].items():
 a=d[name]
 ll=np.square(a[:,0]-b[:,0]).mean(-1);lh=np.square(a[:,0]-b[:,1]).mean(-1)
 hl=np.square(a[:,1]-b[:,0]).mean(-1);hh=np.square(a[:,1]-b[:,1]).mean(-1)
 t=b[:,1]-b[:,0];u=a[:,1]-a[:,0]
 values={'accuracy':np.r_[ll<lh,hh<hl].mean(),'history_win':np.r_[ll<hl,hh<lh].mean(),'nre':np.square(u-t).sum()/np.square(t).sum(),'endpoint_ratio':np.square(a-b).sum()/np.square(q-b).sum()}
 for k,x in values.items():assert np.isclose(x,v[k],rtol=1e-10,atol=1e-12),(name,k,x,v[k])
print('PASS 8 harder-appearance method-condition records; exact hashes and IDs disjoint.')
(p/'verification.json').write_text(json.dumps({'method_condition_records':8,'disjoint':True,'source_sha256_receipt':s['source']['sha256']},indent=2))
