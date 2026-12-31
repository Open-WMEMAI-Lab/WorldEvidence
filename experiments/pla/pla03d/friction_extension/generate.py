"""Generate independently randomized 2x2 physical interventions, support and query experiments."""
from pathlib import Path
import argparse,json,sys,os
import numpy as np
from previous_native_loader import digest
HERE=Path(__file__).parent;P=json.loads((HERE/'protocol.json').read_text())
def sim(init,act,friction,damping,shape,seed):
    from env.pusht.pusht_env import PushTEnv
    e=PushTEnv(with_velocity=True,with_target=True,shape=shape,reset_to_state=init.copy(),damping=damping)
    try:
        e.seed(seed);o,s=e.reset()
        for shp in e.agent.shapes:shp.friction=1.0
        for shp in e.block.shapes:shp.friction=friction
        physics=np.array([e.block.mass,e.block.moment,e.space.damping,friction])
        states=[s];vis=[o['visual']];pro=[o['proprio']];contacts=[]
        for t,a in enumerate(act):
            o,_,_,info=e.step(a);states.append(info['state']);contacts.append(info['n_contacts'])
            if (t+1)%P['frameskip']==0:vis.append(o['visual']);pro.append(o['proprio'])
        return dict(state=np.stack(states),visual=np.stack(vis),proprio=np.stack(pro),contacts=np.array(contacts),physics=physics)
    finally:e.close()
def generate(seed,shape):
    rng=np.random.default_rng(seed);r=P['factor_ranges']
    ml,mh,dl,dh=[rng.uniform(*r[k]) for k in ['friction_low','friction_high','damping_low','damping_high']]
    regime=np.array([[ml,dh],[ml,dl],[mh,dh],[mh,dl]])
    cx,cy=rng.uniform(205,265,2);ang=rng.uniform(-.25,.25)
    support_init=np.array([cx-65,cy+rng.uniform(-9,9),cx,cy,ang,0,0])
    qx,qy=rng.uniform(205,265,2)
    query_init=np.array([qx-63,qy+rng.uniform(-14,14),qx,qy,rng.uniform(-.36,.36),0,0])
    # Alternating approach, release and push segments, no candidate query action reused.
    amp=rng.uniform(.19,.25);theta=rng.uniform(-.16,.16)
    chunks=np.array([[amp,theta*amp],[amp,theta*amp],[.08,-.05],[.0,.0],[amp,-theta*amp],[-.09,.02]],np.float32)
    support=np.repeat(chunks,5,axis=0)
    # Three angles x two amplitude ranges, all action choices withheld from adaptation.
    qa=[]
    for mag in [.15,.30]:
      for deg in [-25,0,25]:
        t=np.deg2rad(deg);v=np.array([mag*np.cos(t),mag*np.sin(t)],np.float32)
        a=np.zeros((25,2),np.float32);a[:20]=v
        qa.append(a)
    query=np.stack(qa)
    ss=[];qq=[]
    for friction,damp in regime:
        ss.append(sim(support_init,support,friction,damp,shape,seed))
        qq.append([sim(query_init,a,friction,damp,shape,seed+1) for a in query])
    data={('support_'+k):np.stack([x[k] for x in ss]) for k in ss[0]}
    data.update({('query_'+k):np.stack([np.stack([x[k] for x in z]) for z in qq]) for k in qq[0][0]})
    for k in ['visual','proprio','state']:
        a=data['query_'+k][:,:,0]
        assert np.array_equal(a,np.broadcast_to(a[0,0],a.shape)),k
        a=data['support_'+k][:,0]
        assert np.array_equal(a,np.broadcast_to(a[0],a.shape)),k
    data.update(regime=regime,support_action=support,query_action=query,support_init=support_init,query_init=query_init,seed=seed,shape=shape)
    return data
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,default=HERE/'data');p.add_argument('--split',choices=['development','calibration','test'],required=True);a=p.parse_args()
    import subprocess
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==P['commit']
    sys.path.insert(0,str(a.source.resolve()));a.out.mkdir(parents=True,exist_ok=True)
    for i,s in enumerate(P[a.split+'_seeds']):
        dest=a.out/f'{s}.npz'
        if dest.exists():continue
        z=generate(s,P['shapes'][i%2]);np.savez_compressed(dest,**z)
        print('GENERATED',a.split,s,z['shape'], 'support contact',z['support_contacts'].sum(axis=1).tolist(),flush=True)
if __name__=='__main__':main()
