"""Independently replay stored arrays and compute context-level metrics."""
import os,json,hashlib,argparse
from pathlib import Path
os.environ['SDL_VIDEODRIVER']='dummy'
import numpy as np
import gymnasium as gym
import gym_pusht
import joblib
R=Path(__file__).resolve().parent
P=json.loads((R/'protocol.json').read_text())
T=P['decision_times']
def openenv(seed):
    e=gym.make('gym_pusht/PushT-v0',obs_type='state',render_mode='rgb_array')
    o,i=e.reset(seed=seed)
    i['coverage']=e.unwrapped._get_coverage()
    return e,o,i,e.unwrapped.k_p
def state(i):return np.r_[i['pos_agent'],i['block_pose'],i['coverage']]
def step(e,o,k,t,c,row,verify=True):
    if c=='switch':f=1 if t<40 else .5 if t<100 else 1 if t<160 else .75
    elif c.startswith('ood'):f=1 if t<25 else .65 if t<95 else .35 if t<155 else .85
    else:f=1
    e.unwrapped.k_p=k*f
    if c.startswith('ood') and t>=95:
        for b in (e.unwrapped.agent,e.unwrapped.block):
            for s in b.shapes:s.friction=.7
    if verify:
        assert row[20]==f or abs(row[20]-f)<1e-12
        assert (row[6:8]>=0).all() and (row[6:8]<=512).all()
        pause=(80<=t<90) or (150<=t<160)
        assert row[17]==pause
        if pause:np.testing.assert_allclose(row[6:8],o[:2],rtol=0,atol=1e-9)
    o,_,_,_,i=e.step(row[6:8])
    if verify:
        np.testing.assert_allclose(state(i),row[:6],rtol=0,atol=1e-9)
        assert i['is_success']==row[18] and i['n_contacts']==row[19]
    return o,i
def play(seed,c,trace,initial,verify=True):
    e,o,i,k=openenv(seed)
    if verify:np.testing.assert_allclose(state(i),initial,rtol=0,atol=1e-9)
    res=[]
    for t,row in enumerate(trace):
        o,i=step(e,o,k,t,c,row,verify);res.append(state(i))
    e.close();return np.array(res)
def verify_branch(path):
    seed,c=path.stem.split('_',1);seed=int(seed)
    z=np.load(path);prefix=z['prefix'];b=z['branches'];n=0
    assert prefix.shape==(171,21) and b.shape==(3,2,60,21)
    e,o,i,k=openenv(seed)
    np.testing.assert_allclose(state(i),z['initial'],atol=1e-9,rtol=0)
    for t,row in enumerate(prefix):
        if t in T:np.testing.assert_array_equal(z['images'][T.index(t)],e.unwrapped._render())
        o,i=step(e,o,k,t,c,row);n+=1
    e.close()
    for j,t in enumerate(T):
        for m in range(2):
            e,o,i,k=openenv(seed)
            for s,row in enumerate(prefix[:t]):o,i=step(e,o,k,s,c,row);n+=1
            np.testing.assert_array_equal(z['images'][j],e.unwrapped._render())
            for s,row in enumerate(b[j,m],t):o,i=step(e,o,k,s,c,row);n+=1
            e.close();assert b[j,m,:,15].sum()==12
            assert np.array_equal(b[j,m,:,16],np.r_[np.full(20,m),np.zeros(40)])
    return n
def verify_exec(path,models):
    seed,c,m=path.stem.split('_',2); # ood_contrast is special
    if c=='ood' and m.startswith('contrast_'):c='ood_contrast';m=m[9:]
    seed=int(seed);z=np.load(path);a=z['trace'];assert a.shape==(230,21)
    assert a[:,15].sum()==46
    for j,t in enumerate(T):
        score=z['scores'][j]
        assert score[0]==t
        if m in models:
            x=z['features'][j:j+1]
            if m=='delayed_state':x=x[:,:38]
            s=float(models[m].predict(x)[0]);np.testing.assert_allclose(s,score[1],rtol=0,atol=1e-12)
        else:s=float(m=='always')
        assert score[2]==(s>0)
        assert np.all(a[t:t+20,16]==(s>0))
    e,o,i,k=openenv(seed);np.testing.assert_allclose(state(i),z['initial'],atol=1e-9,rtol=0)
    for t,row in enumerate(a):
        if t in T:np.testing.assert_array_equal(z['images'][T.index(t)],e.unwrapped._render())
        o,i=step(e,o,k,t,c,row)
    e.close();return len(a)
def boot(x):
    x=np.asarray(x,dtype=float)
    if not len(x):return None
    rng=np.random.default_rng(508)
    return {'n':len(x),'mean':float(x.mean()),'ci95':np.quantile(x[rng.integers(len(x),size=(10000,len(x)))].mean(1),[.025,.975]).tolist()}
def analyze():
    models={k:joblib.load(R/(k+'.joblib')) for k in ('early','delayed','delayed_state')}
    br={}
    for group,seeds,conds in [('train',P['training_seeds'],P['training_conditions']),('test',P['branch_test_seeds'],P['branch_test_conditions'])]:
        for c in conds:
            paths=[R/'branch'/f'{s}_{c}.npz' for s in seeds]
            paths=[p for p in paths if p.exists()]
            if not paths:continue
            b=np.stack([np.load(p)['branches'] for p in paths])
            X=np.concatenate([np.load(p)['features'] for p in paths])
            sh=(b[:,:,1,19,5]-b[:,:,0,19,5]);lo=(b[:,:,1,-10:,5].mean(2)-b[:,:,0,-10:,5].mean(2))
            both=(abs(sh)>.01)&(abs(lo)>.01);signflip=(sh*lo<0)
            pr={}
            for m,model in models.items():
                yhat=model.predict(X[:,:38] if m=='delayed_state' else X).reshape(lo.shape)
                pr[m]={'short_MAE':float(abs(yhat-sh).mean()),'delayed_MAE':float(abs(yhat-lo).mean()),'realized_delayed_gain':boot((lo*(yhat>0)).mean(1))}
            br[group+'_'+c]={'contexts':len(paths),'pairs':sh.size,'immediate_gain':boot(sh.mean(1)),'delayed_gain':boot(lo.mean(1)),'both_abs_gt_1pp':int(both.sum()),'sign_flips':int((both&signflip).sum()),'predicted_gate':pr}
    ex={};qual={}
    for c in P['execution_conditions']:
        complete=[];vals={m:[] for m in P['methods']}
        for s in P['execution_seeds']:
            paths=[R/'execute'/f'{s}_{c}_{m}.npz' for m in P['methods']]
            if not all(p.exists() for p in paths):continue
            complete.append(s);zf=[np.load(p) for p in paths]
            for z in zf[1:]:np.testing.assert_allclose(z['initial'],zf[0]['initial'],rtol=0,atol=1e-9)
            for m,z in zip(P['methods'],zf):
                a=z['trace'];vals[m].append([a[-20:,5].mean(),a[-1,5],a[:,5].max(),a[:,18].max(),a[-1,18],a[-20:,18].mean(),a[:,19].sum(),np.max(np.linalg.norm(np.diff(a[:,2:4],axis=0),axis=1)),np.sum((a[:,2:4]<50)|(a[:,2:4]>462)),np.mean(a[:,14]),np.max(np.linalg.norm(a[[89,159],2:4]-a[[79,149],2:4],axis=1)),z['scores'][:,2].sum()])
        if complete:
            vals={m:np.array(v) for m,v in vals.items()}
            ex[c]={'complete_contexts':complete,'columns':['last20_coverage','final_coverage','max_coverage','ever_success','final_success','last20_success_fraction','contact_count','max_object_step_displacement_px','object_center_boundary_coordinate_excursion_count','tracking_residual','max_hold_object_displacement_px','compensate_decisions'],'means':{m:v.mean(0).tolist() for m,v in vals.items()},'delayed_minus_early':boot(vals['delayed'][:,0]-vals['early'][:,0]),'delayed_minus_native':boot(vals['delayed'][:,0]-vals['native'][:,0]),'delayed_minus_always':boot(vals['delayed'][:,0]-vals['always'][:,0]),'delayed_minus_state':boot(vals['delayed'][:,0]-vals['delayed_state'][:,0])}
    # Intervention test from completed OOD native runs: compare SAME commands neutral vs modified mechanics.
    ds=[]
    for s in P['execution_seeds']:
        path=R/'execute'/f'{s}_ood_native.npz'
        if path.exists():
            z=np.load(path);a=z['trace'];control=play(s,'nominal',a,z['initial'],False)
            ds.append([s,float(np.linalg.norm(control[:,2:4]-a[:,2:4],axis=1).max())])
    qual['physical_same_command_deltas']=ds
    qual['contrast_is_render_only_by_code']=True
    result={'branch':br,'execution':ex,'qualification':qual,'total_branch_files':len(list((R/'branch').glob('*.npz'))),'total_execution_files':len(list((R/'execute').glob('*.npz')))}
    (R/'analysis.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['analyze','verify']);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--kind',choices=['all','branch','execute'],default='all');a=p.parse_args()
    if a.mode=='analyze':analyze()
    else:
        models={k:joblib.load(R/(k+'.joblib')) for k in ('early','delayed','delayed_state')}
        paths=[]
        if a.kind in ('all','branch'):paths+=sorted((R/'branch').glob('*.npz'))
        if a.kind in ('all','execute'):paths+=sorted((R/'execute').glob('*.npz'))
        output={}
        for f in paths[a.worker::a.workers]:
            if f.name.endswith('.tmp.npz'):continue
            n=verify_branch(f) if f.parent.name=='branch' else verify_exec(f,models)
            output[str(f.relative_to(R))]={'sha256':hashlib.file_digest(f.open('rb'),'sha256').hexdigest(),'replayed_steps':n}
            print(f.name,n,flush=True)
            (R/f'verified_{a.kind}_{a.worker}.json').write_text(json.dumps(output,indent=2))
