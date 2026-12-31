import json,pathlib,numpy as np,hashlib
R=pathlib.Path(__file__).resolve().parent
P=R.parent/'preplay_reacher'
t=json.loads((P/'data/reacher_2c_ood_2x_damping.json').read_text())['tasks']
s=json.loads((R/'summary.json').read_text());e=json.loads((R/'episodes.json').read_text());r=json.loads((R/'rows.json').read_text())
assert len(e)==16 and len(r)==320
assert {x['task'] for x in e}==set(range(8))
assert {x['method'] for x in e}=={'native_direct','observed_gain'}
for x in e:
 p=np.asarray(x['state_trace']);g=np.asarray(t[x['task']]['goal_qpos']);d=np.linalg.norm((p-g+np.pi)%(2*np.pi)-np.pi,axis=1)
 assert p.shape==(21,2) and np.array_equal(p[0],t[x['task']]['start_qpos'])
 assert abs(d[-1]-x['final_qpos_error_rad'])<1e-12 and abs(d.min()-x['min_qpos_error_rad'])<1e-12
 assert x['final_success_at_0p15rad']==bool(d[-1]<=.15) and x['ever_success_at_0p15rad']==bool(d.min()<=.15)
 rows=[rr for rr in r if rr['task']==x['task'] and rr['method']==x['method']]
 assert len(rows)==20 and np.array_equal(p[1:],np.asarray([rr['qpos'] for rr in rows]))
 assert all(np.asarray(rr['action_raw']).shape==(5,2) and np.max(np.abs(rr['action_raw']))<=1.00001 for rr in rows)
 assert np.max(np.abs(np.array([rr['goal_qpos_error_rad'] for rr in rows])-d[1:]))<1e-12
 for j,rr in enumerate(rows): assert rr['group']==j//5 and rr['block']==j%5
for m in s['methods']:
 ee=[x for x in e if x['method']==m];rr=[x for x in r if x['method']==m]
 for k,v in s['methods'][m].items(): assert abs(v-np.mean([x[k] for x in (rr if 'transition_mse' in k else ee)]))<1e-12
for i in range(8):
 a=[x for x in r if x['task']==i and x['method']=='native_direct' and x['group']==0]
 b=[x for x in r if x['task']==i and x['method']=='observed_gain' and x['group']==0]
 assert np.allclose([x['action_raw'] for x in a],[x['action_raw'] for x in b],atol=1e-5,rtol=0),i
 assert np.allclose([x['qpos'] for x in a],[x['qpos'] for x in b],atol=1e-5,rtol=0),i
d=np.array([e[2*i]['final_qpos_error_rad']-e[2*i+1]['final_qpos_error_rad'] for i in range(8)])
boot=np.random.default_rng(20261225).choice(d,(20000,8),replace=True).mean(axis=1)
assert np.allclose(d,s['paired_reduction_rad']['all_pairs'])
assert np.allclose(np.quantile(boot,[.025,.975]),s['paired_reduction_rad']['ci95'])
print('PASS all 16 episodes, 320 measured macrosteps, 1600 primitive commands, exact source starts, bound controls, identical first group, all task scores, MSE summaries and paired bootstrap.')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
cols=['#486779','#C05E47'];names=['Native Direct','Observed gain']
fig,ax=plt.subplots(figsize=(5.2,3.0),layout='constrained')
for i in range(8):
 a,b=e[2*i],e[2*i+1];y=[a['final_qpos_error_rad'],b['final_qpos_error_rad']]
 ax.plot([0,1],y,color='#9C9D9E',lw=.9,alpha=.75);ax.scatter([0,1],y,c=cols,s=23,zorder=3,edgecolor='white',linewidth=.4)
for k,m in enumerate(s['methods']):
 a=s['methods'][m]['final_qpos_error_rad'];ax.scatter(k,a,c=cols[k],marker='D',s=68,zorder=4,edgecolor='white',linewidth=1)
ax.axhline(.15,color='#333333',ls=':',lw=.9,label='Local success threshold')
ax.set_xticks([0,1],names);ax.set_xlim(-.35,1.35);ax.set_ylabel('Terminal joint error (rad)');ax.legend(frameon=False,loc='lower center',fontsize=8)
fig.savefig(R/'paired_terminal.pdf');fig.savefig(R/'paired_terminal.png',dpi=600)
f=np.load(R/'frames.npz');fig,axs=plt.subplots(2,6,figsize=(10.4,3.65),layout='constrained',gridspec_kw={'wspace':.05,'hspace':.08})
for i,m in enumerate(s['methods']):
 for j in range(6):
  img=f[m][j] if j<5 else f['goal'];axs[i,j].imshow(img);axs[i,j].set_xticks([]);axs[i,j].set_yticks([])
  for sp in axs[i,j].spines.values():sp.set_visible(False)
  if i==0:axs[i,j].set_title(f'Step {25*j}' if j<5 else 'Goal',fontsize=9)
 axs[i,0].set_ylabel(names[i],fontsize=9,color=cols[i])
fig.savefig(R/'native_frames.pdf');fig.savefig(R/'native_frames.png',dpi=600)
