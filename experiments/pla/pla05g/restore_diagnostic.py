from native_replay import *
p=json.loads((ROOT/'restore_protocol.json').read_text())
suite=benchmark.get_benchmark('libero_10')()
meta=json.loads((ROOT/'source/dataset.json').read_text())
sel=json.loads((ROOT/'selection.json').read_text())
out=ROOT/'results/restore';out.mkdir(exist_ok=True)
for tid in range(10):
 group=next(g for g in sel if g['context']['task_id']==tid)
 ctx=group['context']; row=group['samples'][0];task=next(t for t in suite.tasks if t.language==meta['tasks'][tid]['prompt'])
 path=out/f'task{tid:02d}.npz'
 if path.exists(): continue
 env=ControlEnv(bddl_file_name=str(ROOT/'native/LIBERO/libero/libero/bddl_files'/task.problem_folder/task.bddl_file),
 has_offscreen_renderer=False,use_camera_obs=False,has_renderer=False,ignore_done=True,hard_reset=True,control_freq=20)
 with np.load(ROOT/'data'/ctx['path']) as f: state=f['simulator_state']
 with np.load(ROOT/'data'/row['path']) as f: actions=f['future_actions'][:p['duration']];ref=f['observation.state'][:p['duration']+1]
 traces=[]; full=[]; cache=[]; goal=[]; actual=[]; models=[]
 for mode in p['conditions']:
  for seed in p['reset_seeds']:
   env.seed(seed); env.reset()
   env.sim.set_state_from_flattened(state.copy());env.sim.forward()
   ctr=env.robots[0].controller
   site=env.sim.data.site_xpos[env.sim.model.site_name2id(ctr.eef_name)].copy()
   if mode=='controller_refresh': ctr.update(force=True);ctr.reset_goal()
   exact=env.sim.get_state().flatten().copy()
   assert np.array_equal(exact,state)
   cache.append(np.asarray(ctr.ee_pos).copy());goal.append(np.asarray(ctr.goal_pos).copy());actual.append(site)
   models.append(hashlib.sha256(env.sim.model.get_xml().encode()).hexdigest() if hasattr(env.sim.model,'get_xml') else '')
   env.env._update_observables(force=True)
   q=[observe(env)];s=[exact]
   for a in actions:
    obs,_,_,_=env.step(a.astype(np.float32,copy=False));q.append(vec(obs));s.append(env.sim.get_state().flatten().copy())
   traces.append(q);full.append(s)
 arr=np.array(traces).reshape(2,2,len(actions)+1,8);full=np.array(full).reshape(2,2,len(actions)+1,-1)
 np.savez_compressed(path,q=arr,full=full,ref=ref,actions=actions,cache=np.array(cache).reshape(2,2,3),goal=np.array(goal).reshape(2,2,3),physical_site=np.array(actual).reshape(2,2,3),model_hash=np.array(models).reshape(2,2))
 dif=np.linalg.norm(arr[:,0,:,:3]-arr[:,1,:,:3],axis=-1).max(axis=1)
 errs=np.linalg.norm(arr[:,:,:, :3]-ref[None,None,:,:3],axis=-1).max(axis=2)
 rec={'task':tid,'context':ctx['context_id'],'sample':row['sample_id'],'max_eef_seed_difference_m':dif.tolist(),'source_position_error_max_m':errs.tolist(),'cache_offset_m':np.linalg.norm(np.array(cache)-np.array(actual),axis=-1).reshape(2,2).tolist()}
 path.with_suffix('.json').write_text(json.dumps(rec,indent=2));print(rec,flush=True)
 env.close()
