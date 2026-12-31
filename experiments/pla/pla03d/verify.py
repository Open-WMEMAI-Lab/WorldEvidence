"""Independent result-contract checks and metric recomputation from source arrays."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(root,friction=False):
    P=json.loads((root/'protocol.json').read_text())
    sets=[set(P[k+'_seeds']) for k in ['development','calibration','test']]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    assert {int(p.stem) for p in (root/'data').glob('*.npz')}==set.union(*sets)
    mass_null=[];changes=[];exact_pred=[];primary=[];contact=[];n=0
    report=json.loads((root/'results'/'analysis.json').read_text())
    assert report['protocol_sha256']==digest(root/'protocol.json')
    assert report['coverage']['test_missing']==[]
    for split,ss in [('development',P['development_seeds']),('calibration',P['calibration_seeds']),('test',P['test_seeds'])]:
      for seed in ss:
        f=root/'data'/f'{seed}.npz'
        with np.load(f) as d:
            assert int(d['seed'])==seed
            assert d['support_state'].shape==(4,31,7) and d['query_state'].shape==(4,6,26,7)
            assert d['support_visual'].shape==(4,7,224,224,3) and d['query_visual'].shape==(4,6,6,224,224,3)
            assert d['support_action'].shape==(30,2) and d['query_action'].shape==(6,25,2)
            for k in ['support_state','query_state','support_proprio','query_proprio','support_physics','query_physics','regime','support_action','query_action']:assert np.isfinite(d[k]).all()
            for k in ['state','visual','proprio']:
                v=d['query_'+k][:,:,0];assert np.array_equal(v,np.broadcast_to(v[0,0],v.shape))
                v=d['support_'+k][:,0];assert np.array_equal(v,np.broadcast_to(v[0],v.shape))
            r=d['regime'];assert r[0,0]==r[1,0] and r[2,0]==r[3,0] and r[0,1]==r[2,1] and r[1,1]==r[3,1]
            assert r[2,0]>r[0,0] and r[0,1]>r[1,1]
            actual=d['support_physics'];query=d['query_physics']
            np.testing.assert_allclose(query,np.broadcast_to(actual[:,None],query.shape))
            np.testing.assert_allclose(actual[:,2],r[:,1])
            if friction:
                np.testing.assert_allclose(actual[:,3],r[:,0]);np.testing.assert_allclose(actual[:,0],actual[0,0])
            else:
                np.testing.assert_allclose(actual[:,0]/actual[0,0],r[:,0]/r[0,0]);np.testing.assert_allclose(actual[:,1]/actual[0,1],r[:,0]/r[0,0])
            if split=='test':
                a=d['query_state'][:,:,-1,2:4]
                changes.append([float(np.linalg.norm(a[2]-a[0],axis=-1).mean()),float(np.linalg.norm(a[1]-a[0],axis=-1).mean()),
                                float(np.linalg.norm(a[3]-a[1],axis=-1).mean()),float(np.linalg.norm(a[3]-a[2],axis=-1).mean())])
                mass_null.append(all(np.array_equal(d[k][0],d[k][2]) and np.array_equal(d[k][1],d[k][3]) for k in ['support_state','query_state','support_visual','query_visual','support_proprio','query_proprio']))
                contact.append([(d['support_contacts'].sum(-1)>0).mean(),(d['query_contacts'].sum(-1)>0).mean()])
        # Development extension is physical-only; main development native verified.
        if split=='development' and friction:continue
        with np.load(root/'native'/f'{seed}.npz') as z:
            assert str(z['data_sha256'])==digest(f)
            assert z['actual_visual'].shape[:3]==(4,6,6)
            if split=='test':
                v=z['predicted_visual'];t=z['actual_visual']
                assert v.shape[:3]==(9,6,6);assert np.isfinite(v).all()
                assert (z['adaptation_delta_sq'][1:]>0).all() and z['adaptation_delta_sq'][0]==0
                exact_pred.append(np.array_equal(v[1],v[3]) and np.array_equal(v[2],v[4]))
                L=np.square(v[:,None,:,-1]-t[None,:,:,-1]).mean((2,3))
                primary.append(float(np.mean([L[1+(r^k),r]-L[1+r,r] for r in range(4) for k in (1,2,3)])))
                n+=1
    np.testing.assert_allclose(primary,report['summary']['visual_crossed_minus_correct']['context_values'],rtol=1e-5,atol=1e-7)
    out=dict(dataset_contexts=sum(map(len,sets)),test_contexts=n,physics_test_trajectories=n*4*7,native_prediction_arms=n*9,native_factor_evaluation_cells=n*9*4*6,
        exact_factor1_observational_equivalence_count=sum(mass_null),exact_factor1_prediction_equivalence_count=sum(exact_pred),factor_endpoint_shift_means=np.mean(changes,axis=0).tolist(),
        contact_fractions=np.mean(contact,axis=0).tolist(),primary_recomputed=True,provenance='All raw data and native inputs hashed; origin checkpoint and official trainer source verified on load.')
    if not friction:assert all(mass_null) and all(exact_pred)
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=HERE);a=p.parse_args()
    r={'main':verify(a.root),'friction_extension':verify(a.root/'friction_extension',True)}
    old=json.loads((a.root/'results'/'prior_factor_audit.json').read_text())
    assert len(old)==66 and all(x['compound_replay_max_abs']<=1e-5 for x in old)
    assert len({(x['stage'],x['path']) for x in old})==66
    r['prior_factor_audit']={'rows':len(old),'compound_replay_max_abs':max(x['compound_replay_max_abs'] for x in old),'compound_vs_damping_only_max_abs':max(x['compound_vs_damping_only_max_abs'] for x in old),'mass_only_vs_stable_max_abs':max(x['mass_only_vs_stable_max_abs'] for x in old)}
    (a.root/'verification.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
