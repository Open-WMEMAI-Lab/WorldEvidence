"""Verify saved measurements and generate figures from native frames."""
import json,pathlib,numpy as np,hashlib
R=pathlib.Path(__file__).resolve().parent
P=R.parent/'figure_q'/'pla05q_audit'/'source'/'suites'/'tworoom_2d_compound_crossdoor_glass.json'
t=json.loads(P.read_text())['tasks'];assert hashlib.sha256(P.read_bytes()).hexdigest()=='d88e1a0212e1912c53b6fb4659575f45198855edb3bb778fddbca92a08a6d1b1'
s=json.loads((R/'summary.json').read_text());e=json.loads((R/'episodes.json').read_text());r=json.loads((R/'rows.json').read_text())
assert len(e)==8 and len(r)==160
assert {x['task'] for x in e}==set(range(4))
assert {x['method'] for x in e}=={'native_direct','observed_gain'}
for x in e:
 p=np.asarray(x['primitive_state_trace']);g=np.asarray(t[x['task']]['goal']);d=np.linalg.norm(p-g,axis=1)
 assert p.shape==(101,2) and np.array_equal(p[0],t[x['task']]['start'])
 assert abs(d[-1]-x['final_goal_error_px'])<1e-12 and abs(d.min()-x['min_goal_error_px'])<1e-12
 assert x['final_success_at_16px']==bool(d[-1]<16) and x['ever_success_at_16px']==bool(d.min()<16)
 a=np.asarray(x['primitive_controls']);c=np.asarray(x['contacts'])
 assert a.shape==(100,2) and np.max(np.abs(a))<=1.00001 and c.shape==(100,) and np.all(np.isin(c,[0,1]))
 assert x['glass_hits']==int(c.sum()) and np.array_equal(p[1:][c==1],p[:-1][c==1])
 assert x['wall_crossed']==bool(any((p[:,0]-112)*(p[0,0]-112)<0))
 assert np.array_equal(np.asarray(x['state_trace']),p[::5])
 rows=[rr for rr in r if rr['task']==x['task'] and rr['method']==x['method']]
 assert len(rows)==20 and np.array_equal(p[5::5],np.asarray([rr['position'] for rr in rows]))
 assert np.array_equal(a,np.concatenate([rr['action_raw'] for rr in rows]))
 assert np.max(np.abs(np.array([rr['goal_error_px'] for rr in rows])-d[5::5]))<1e-5
 for j,rr in enumerate(rows): assert rr['group']==j//5 and rr['block']==j%5
for m in s['methods']:
 ee=[x for x in e if x['method']==m];rr=[x for x in r if x['method']==m]
 for k,v in s['methods'][m].items(): assert abs(v-np.mean([x[k] for x in (rr if 'transition_mse' in k else ee)]))<1e-12
for i in range(4):
 a,b=e[2*i],e[2*i+1]
 assert np.allclose(a['primitive_controls'][:25],b['primitive_controls'][:25],atol=1e-5,rtol=0)
 assert np.allclose(a['primitive_state_trace'][:26],b['primitive_state_trace'][:26],atol=1e-4,rtol=0)
d=np.array([e[2*i]['final_goal_error_px']-e[2*i+1]['final_goal_error_px'] for i in range(4)])
boot=np.random.default_rng(20261225).choice(d,(20000,4),replace=True).mean(axis=1)
assert np.allclose(d,s['paired_reduction_px']['all_pairs'])
assert np.allclose(np.quantile(boot,[.025,.975]),s['paired_reduction_px']['ci95'])
print('PASS all 8 episodes, 160 blocks, 800 executed primitive actions, committed source positions, equal first 25 actions, all collision rollbacks, raw action bounds, metric arithmetic and bootstrap.',flush=True)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
cols=['#486779','#C05E47'];names=['Native Direct','Observed gain']
fig,ax=plt.subplots(figsize=(5.2,3.0),layout='constrained')
for i in range(4):
 a,b=e[2*i],e[2*i+1];y=[a['final_goal_error_px'],b['final_goal_error_px']]
 ax.plot([0,1],y,color='#9C9D9E',lw=.9,alpha=.75);ax.scatter([0,1],y,c=cols,s=23,zorder=3,edgecolor='white',linewidth=.4)
for k,m in enumerate(s['methods']):
 a=s['methods'][m]['final_goal_error_px'];ax.scatter(k,a,c=cols[k],marker='D',s=68,zorder=4,edgecolor='white',linewidth=1)
ax.axhline(16,color='#333333',ls=':',lw=.9,label='Native success threshold')
ax.set_xticks([0,1],names);ax.set_xlim(-.35,1.35);ax.set_ylabel('Terminal goal distance (pixels)');ax.legend(frameon=False,loc='lower center',fontsize=8)
fig.savefig(R/'paired_terminal.pdf');fig.savefig(R/'paired_terminal.png',dpi=600)
f=np.load(R/'frames.npz');fig,axs=plt.subplots(2,6,figsize=(10.4,3.65),layout='constrained',gridspec_kw={'wspace':.05,'hspace':.08})
for i,m in enumerate(s['methods']):
 for j in range(6):
  img=f[m][j] if j<5 else f['goal'];axs[i,j].imshow(img);axs[i,j].set_xticks([]);axs[i,j].set_yticks([])
  for sp in axs[i,j].spines.values():sp.set_visible(False)
  if i==0:axs[i,j].set_title(f'Step {25*j}' if j<5 else 'Goal',fontsize=9)
 axs[i,0].set_ylabel(names[i],fontsize=9,color=cols[i])
fig.savefig(R/'native_frames.pdf');fig.savefig(R/'native_frames.png',dpi=600)
