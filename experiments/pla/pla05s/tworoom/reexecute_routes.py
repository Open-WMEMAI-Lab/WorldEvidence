from source_init import *
torch.set_num_threads(1)
a=np.load(R/'route_memory_results.npz');tasks,sha=suite();assert sha==str(a['source_sha'])
env=new_env();n=0;maxerr=0.
for k,m in enumerate(a['modes']):
 for i,t in enumerate(tasks):
  p,_=reset(env,t,blocked=(m!='clean'))
  assert np.array_equal(p,a['paths'][k,i,0])
  for j,c in enumerate(a['commands'][k,i]):
   p=step(env,c);err=float(np.max(np.abs(p-a['paths'][k,i,j+1])));maxerr=max(maxerr,err);n+=1;assert err<1e-5,(m,i,j,err)
 print(m,n,flush=True)
env.close()
(R/'route_reexecution.json').write_text(json.dumps({'status':'PASS','cases':50,'arms':4,'reexecuted_controls':n,'max_position_difference_px':maxerr},indent=2)+'\n')
