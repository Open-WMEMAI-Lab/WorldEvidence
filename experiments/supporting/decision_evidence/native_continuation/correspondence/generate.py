"""Fresh paired real physics evidence for each phase; query counterfactuals held out."""
from pathlib import Path
import argparse,json,sys,subprocess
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
        assert all(x.friction==friction for x in e.block.shapes)
        assert all(x.friction==1 for x in e.agent.shapes)
        physics=np.array([e.block.mass,e.block.moment,e.space.damping,next(iter(e.block.shapes)).friction])
        states=[s];vis=[o['visual']];pro=[o['proprio']];contacts=[]
        for t,a in enumerate(act):
            o,_,_,info=e.step(a);states.append(info['state']);contacts.append(info['n_contacts'])
            if (t+1)%P['frameskip']==0:vis.append(o['visual']);pro.append(o['proprio'])
        return dict(state=np.stack(states),visual=np.stack(vis),proprio=np.stack(pro),contacts=np.array(contacts),physics=physics)
    finally:e.close()
def generate(seed,index):
    rng=np.random.default_rng(seed);r=P['factor_ranges'];shape=['T','I'][(index//8)%2]
    fl,fh,dl,dh=[rng.uniform(*r[k]) for k in ['friction_low','friction_high','damping_low','damping_high']]
    regime=np.array([[fl,dh],[fl,dl],[fh,dh],[fh,dl]])
    start=(index//2)%4;flip=1 if index%2==0 else 2
    phases=np.array([start,start^flip,start^3,start])
    si=[];sa=[];ss=[]
    for p in range(4):
        cx,cy=rng.uniform(205,265,2);ang=rng.uniform(-.3,.3)
        init=np.array([cx-60,cy+rng.uniform(-12,12),cx,cy,ang,0,0]);si.append(init)
        amp=rng.uniform(.19,.25);lat=rng.uniform(.055,.10)
        # both realized schedules share approach; middle segments differ in order, equal multiset
        ch=np.array([[amp,0.],[amp,lat],[.10,-lat],[.0,.0]],np.float32)
        b=ch[[0,2,1,3]]
        acts=np.stack([np.repeat(ch,5,0),np.repeat(b,5,0)]);sa.append(acts)
        ss.append([[sim(init,a,f,d,shape,seed+10+p) for a in acts] for f,d in regime])
    qx,qy=rng.uniform(205,265,2)
    qi=np.array([qx-63,qy+rng.uniform(-14,14),qx,qy,rng.uniform(-.36,.36),0,0])
    qa=[]
    for mag in [.16,.29]:
      for deg in [-27,27]:
        t=np.deg2rad(deg);v=np.array([mag*np.cos(t),mag*np.sin(t)],np.float32)
        a=np.zeros((20,2),np.float32);a[:15]=v;qa.append(a)
    qa=np.stack(qa);qq=[[sim(qi,a,f,d,shape,seed+100) for a in qa] for f,d in regime]
    data={('support_'+k):np.stack([np.stack([np.stack([x[k] for x in z]) for z in row]) for row in ss]) for k in ss[0][0][0]}
    data.update({('query_'+k):np.stack([np.stack([x[k] for x in z]) for z in qq]) for k in qq[0][0]})
    for k in ['visual','proprio','state']:
        a=data['query_'+k][:,:,0];assert np.array_equal(a,np.broadcast_to(a[0,0],a.shape)),k
        a=data['support_'+k][:,:,:,0];assert np.array_equal(a,np.broadcast_to(a[:,0:1,0:1],a.shape)),k
    data.update(regime=regime,phase_regime=phases,support_action=np.stack(sa),query_action=qa,support_init=np.stack(si),query_init=qi,seed=seed,shape=shape,index=index)
    return data
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,default=HERE/'data');p.add_argument('--split',choices=['development','calibration','test'],required=True);p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1);a=p.parse_args()
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==P['commit']
    sys.path.insert(0,str(a.source.resolve()));a.out.mkdir(parents=True,exist_ok=True)
    for i,s in enumerate(P[a.split+'_seeds']):
        if i % a.parts != a.part:continue
        dest=a.out/f'{s}.npz'
        if dest.exists():continue
        z=generate(s,i);np.savez_compressed(dest,**z)
        print('GENERATED',a.split,s,z['shape'],z['phase_regime'].tolist(), 'contact',float((z['support_contacts'].sum(-1)>0).mean()),flush=True)
if __name__=='__main__':main()
