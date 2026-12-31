"""Recompute source-aligned outcomes from stored trajectories and native frames."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
D=np.load(R/'route_memory_results.npz'); p=D['paths'];g=D['goals']; commands=D['commands'];blocked=D['blocked'];modes=D['modes']
assert p.shape==(4,50,101,2) and commands.shape==(4,50,100,2)
assert np.equal(p[:, :, 0],p[0,:,0]).all() and np.max(np.abs(commands))<=1
d=np.linalg.norm(p-g[None,:,None,:],axis=-1)
hit=(d<16).any(-1);end=d[:,:,-1]; b=blocked.sum(-1)
assert (np.linalg.norm(np.diff(p,axis=2),axis=-1)<=5.001).all()
assert np.allclose(np.diff(p,axis=2)[blocked],0,atol=1e-5)
rng=np.random.default_rng(20261225);i=rng.integers(0,50,(10000,50))
def ci(x):return np.quantile(x[i].mean(1),[.025,.975]).tolist()
out={'cases':50,'commands_per_case':100,'matched_arms':4,'actual_commands':20000,'threshold_px':16,'source_sha256':str(D['source_sha']),'metrics':{str(m):{'first_hit':int(hit[k].sum()),'mean_terminal_px':float(end[k].mean()),'mean_blocked':float(b[k].mean()),'mean_minimum_px':float(d[k].min(-1).mean())}for k,m in enumerate(modes)},'paired_memory_minus_direct_success_pp':float((hit[3].astype(float)-hit[1]).mean()*100),'ci_pp':ci((hit[3].astype(float)-hit[1])*100),'paired_memory_terminal_reduction_px':float((end[1]-end[3]).mean()),'ci_terminal_reduction_px':ci(end[1]-end[3]),'limits':'State-feedback A* on publicly known wall/door geometry and actual position; not a visual checkpoint repair. Published analytic obstacle rollback, no contact-force or hardware evidence. All cases included.'}
(R/'route_memory_summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
colors=['#AAB8C2','#B77F75','#D4AF6D','#28627D'];names=['Clean','Direct','One-edge','Retained']
fig,axs=plt.subplots(1,3,figsize=(8.4,2.8),layout='constrained')
for ax,vals,title,ylab in zip(axs,[hit.mean(1)*100,end.mean(1),b.mean(1)],['(a) First-hit success','(b) Terminal error','(c) Blocked commands'],['Success (%)','Distance (px)','Count / episode']):
 bars=ax.bar(range(4),vals,color=colors,width=.65);ax.set_xticks(range(4),names,fontsize=7);ax.set_title(title,loc='left',fontsize=10);ax.set_ylabel(ylab);ax.grid(axis='y',alpha=.15);ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=8);ax.set_ylim(0,max(max(vals)*1.24,1))
fig.savefig(R/'route_memory_metrics.pdf');fig.savefig(R/'route_memory_metrics.png',dpi=600)
fs=D['case0_frames'];fig,axs=plt.subplots(4,6,figsize=(8.5,5.2),layout='constrained',squeeze=False)
for a in range(4):
 for t in range(6):
  ax=axs[a,t];ax.imshow(fs[a,t],interpolation='none');ax.set_xticks([]);ax.set_yticks([]);[sp.set_visible(False)for sp in ax.spines.values()]
  if a==0:ax.set_title(str(t*20),fontsize=9)
  if t==0:ax.set_ylabel(names[a].replace('\n',' '),fontsize=8)
fig.savefig(R/'route_memory_frames.pdf');fig.savefig(R/'route_memory_frames.png',dpi=600);plt.close('all')
