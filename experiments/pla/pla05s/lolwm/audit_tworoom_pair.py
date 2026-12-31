import json,pathlib,argparse,math,hashlib
import numpy as np
p=argparse.ArgumentParser();p.add_argument('results',type=pathlib.Path);a=p.parse_args()
r=pathlib.Path(__file__).resolve().parent
suite=json.loads((r.parent/'figure_q/pla05q_audit/source/suites/tworoom_2d_compound_crossdoor_glass.json').read_text())['tasks']
m=json.loads((a.results/'manifest.json').read_text()); rows=json.loads((a.results/'episodes.json').read_text()); s=json.loads((a.results/'summary.json').read_text());frames=np.load(a.results/'frames.npz')
assert len(rows)==4 and s['frozen_tensor_hash_match'] and m['protocol']['cases']==[0,1]
assert {(e['case'],e['planner']) for e in rows}=={(i,k) for i in (0,1) for k in ('native_hierarchy','low_level_only')}
for e in rows:
 c=e['case']; task=suite[c]; st=np.asarray(e['state_trace']); act=np.asarray(e['action_trace']); hit=np.asarray(e['contact_flags'])
 assert st.shape==(101,2) and act.shape==(100,2) and hit.shape==(100,)
 assert np.array_equal(st[0],np.asarray(task['start'],dtype=np.float32)) and np.isfinite(st).all() and np.isfinite(act).all() and np.all(abs(act)<=1.)
 assert sum(hit)==e['obstacle_hits'] and np.array_equal(st[1:][hit],st[:-1][hit]) and e['rollback_probe']
 g=np.asarray(task['goal'],dtype=np.float32); err=np.linalg.norm(st-g,axis=1)
 assert math.isclose(e['final_px'],err[-1],abs_tol=3e-5) and math.isclose(e['minimum_px'],err.min(),abs_tol=3e-5)
 assert e['terminal_16px']==bool(err[-1]<16) and e['ever_16px']==bool(err.min()<16)
 assert bool(sum(e['native_high_level_replans']))==(e['planner']=='native_hierarchy')
 f=frames[f"{c}_compound_glass_{e['planner']}"]; assert f.shape==(6,224,224,3)
 assert hashlib.sha256(f[0].tobytes()).hexdigest()==e['start_frame_sha256'] and hashlib.sha256(f[-1].tobytes()).hexdigest()==e['goal_frame_sha256']
for i in (0,1):
 pair=[e for e in rows if e['case']==i]
 for k in ('start_frame_sha256','goal_frame_sha256','obstacle_box','wall_x','door_y','model_seed'):assert pair[0][k]==pair[1][k]
for planner in ('native_hierarchy','low_level_only'):
 ep=[e for e in rows if e['planner']==planner]; o=s['metrics'][f'compound_glass_{planner}']
 for k in ('final_px','minimum_px'):assert math.isclose(o['mean_'+k],np.mean([e[k] for e in ep]),abs_tol=1e-10)
 for k in ('ever_16px','terminal_16px'):assert o[k]==sum(e[k] for e in ep)
 assert o['high_level_replans']==sum(sum(e['native_high_level_replans']) for e in ep)
print(json.dumps({'status':'PASS','episodes':len(rows),'cases':2,'commands_per_episode':100,'checks':'fixed source states; paired source parameters, seed and actual frames; same command bounds; rollback on all recorded hits; independent per-episode and aggregate distances and threshold; replan distinction; frozen checkpoint flag'},indent=2))
