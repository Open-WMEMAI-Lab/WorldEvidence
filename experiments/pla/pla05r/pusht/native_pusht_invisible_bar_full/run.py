"""Full official PushT invisible-bar suite, matched nominal/shift native checkpoint baseline."""
import pathlib,sys,json,hashlib,time,argparse,numpy as np,torch
R=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'matched_pusht'));import run_pusht as native
P=json.loads((R/'protocol.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
S=native.A/'source/suites'/P['source_suite'];assert sha(S)==P['source_sha256'] and sha(native.wrapper)==P['source_wrapper_sha256'] and sha(native.R/'run_pusht.py')==P['original_runner_sha256'];tasks=json.loads(S.read_text())['tasks'];assert len(tasks)==50
@torch.inference_mode()
def episode(m,name,t,case,condition,mu,sd):
 raw=native.PushT(resolution=224);env=native.ood.OODPushTWrapper(raw)
 try:
  env.reset(seed=P['seed'],options={'state':np.asarray(t['start_state'],float),'goal_state':np.asarray(t['goal_state'],float)})
  cfg={k:t[k] for k in ('bar_center','bar_normal','half_len','half_thick','mass_mult')}
  if condition=='nominal':cfg['bar_center']=None;cfg['bar_normal']=None
  env.configure_ood(**cfg)
  start=raw._get_obs().copy();goal=np.array(t['goal_state']);assert np.all(np.isfinite(start)) and np.linalg.norm(start[:4]-np.asarray(t['start_state'])[:4])<10.
  goalimg=raw._goal.copy();rgb=raw.render().copy();z=native.latent(m,rgb,name);zg=native.latent(m,goalimg,name)
  st=[start.tolist()];controls=[];rows=[];hits=[];contacts=[];film=[rgb];last=(torch.tensor(np.asarray(t['init_prev_actions_raw']).flatten(),dtype=torch.float32)-mu)/sd;wall=0.
  for g in range(4):
   now=time.perf_counter();plan,scores,chosen=native.choose(m,z,zg,name,case,g,1.,mu,sd,last,rgb,goalimg);wall+=time.perf_counter()-now;assert torch.isfinite(plan).all()
   for b,cmd in enumerate(plan):
    action=(cmd*sd+mu).reshape(5,2).clamp(-1,1).numpy();executed=(torch.tensor(action.flatten())-mu)/sd
    before=z;original=m.predict(before[None,None],m.action_encoder(executed[None,None]))[0,-1]
    for ac in action:
     h=env.ood_hits;env.step(ac.astype(np.float32));controls.append(ac.tolist());st.append(raw._get_obs().tolist());hits.append(env.ood_hits-h);contacts.append(int(raw.n_contact_points))
    rgb=raw.render().copy();z=native.latent(m,rgb,name)
    rows.append(dict(group=g,block=b,latent_native_mse=float((original-z).square().mean()),candidate_scores=scores if b==0 else None,chosen_candidate=chosen if b==0 else None,normalized_plan_block=cmd.tolist()))
    last=executed
   film.append(rgb)
  assert len(controls)==100 and len(st)==101
  ss=np.asarray(st);pos=np.linalg.norm(ss[:,:4]-goal[:4],axis=1);ang=np.abs((ss[:,4]-goal[4]+np.pi)%(2*np.pi)-np.pi);success=(pos<20)&(ang<np.pi/9);assert np.array_equal(success,[raw.eval_state(goal,q)[0] for q in ss])
  return dict(model=name,case=case,method='native_random',condition=condition,source_bar={k:t[k] for k in ('bar_center','bar_normal','half_len','half_thick','mass_mult')},applied_bar=cfg,actual_mass=raw.block.mass,actual_moment=raw.block.moment,requested_source_start=t['start_state'],source_start=start.tolist(),source_goal=goal.tolist(),states=st,controls=controls,hits=hits,contacts=contacts,physical_success_final=bool(success[-1]),physical_success_ever=bool(success.any()),physical_success_sustained_final10=bool(success[-10:].all()),terminal_joint_position_error_px=float(pos[-1]),terminal_block_center_error_px=float(np.linalg.norm(ss[-1,2:4]-goal[2:4])),terminal_block_angle_error_rad=float(ang[-1]),planning_wall_seconds=wall,model_rollout_candidates_per_plan=8,model_rollout_blocks_per_plan=5,model_replans=4,diagnostic_predictions=20,rows=rows),np.stack(film+[goalimg])
 finally:env.close()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',choices=P['model_order'],required=True);args=ap.parse_args();name=args.model
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 m,p=native.build(name);h=native.frozen(m);expected={'lewm':'5589632959b98370ad96001523025bc265686e82b87376d327da18cbd555f879','golewm':'1bb7c4009fd5e77095cadd8835f8de8888d7321f0f254f507d90ab3d32a6697f'};assert h==expected[name]
 s=json.loads(native.stats.read_text())['pusht'];mu=torch.tensor(s['action_mean'],dtype=torch.float32).repeat(5);sd=torch.tensor(s['action_scale'],dtype=torch.float32).repeat(5)
 out=R/'results'/name;out.mkdir(parents=True,exist_ok=True)
 receipt=dict(model=name,checkpoint_sha256=native.sha(p),frozen_hash=h,parameters=sum(v.numel() for v in m.parameters()),config_sha256=native.sha(p.parent/'config.json'),source_sha256=sha(S),normalizer_sha256=native.sha(native.stats),wrapper_sha256=sha(native.wrapper),protocol_sha256=sha(R/'protocol.json'),runner_sha256=sha(R/'run.py'),original_runner_sha256=sha(native.R/'run_pusht.py'))
 (out/'receipt.json').write_text(json.dumps(receipt,indent=2));print('verified',receipt,flush=True)
 for i in P['cases']:
  for c in P['conditions']:
   path=out/f'{c}_{i:02d}.json'
   if path.exists():continue
   torch.manual_seed(20261225)
   result,frames=episode(m,name,tasks[i],i,c,mu,sd);assert native.frozen(m)==h
   np.savez_compressed(path.with_suffix('.npz'),frames=frames);path.write_text(json.dumps(result));print(name,c,i,result['terminal_joint_position_error_px'],result['physical_success_final'],result['physical_success_ever'],result['physical_success_sustained_final10'],sum(result['hits']),flush=True)
if __name__=='__main__':main()
