import json,pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
r=pathlib.Path(__file__).resolve().parent;o=r/'results';e=json.loads((o/'episodes.json').read_text())
suite=json.loads((r.parent/'figure_q/pla05q_audit/source/suites/tworoom_2d_compound_crossdoor_glass.json').read_text())['tasks']
f=np.load(o/'frames.npz');fig,axs=plt.subplots(1,2,figsize=(9,3.6))
for i,a in enumerate(axs):
 for row,col,label in zip([q for q in e if q['case']==i],['#28578c','#b44833'],['Native hierarchy','High-level disabled']):
  d=np.linalg.norm(np.asarray(row['state_trace'])-np.asarray(suite[i]['goal']),axis=1);a.plot(d,label=label,c=col)
 a.axhline(16,linestyle=':',color='black');a.set(title=f'Source case {i+1}',xlabel='Simulator commands');a.grid(alpha=.2)
axs[0].set_ylabel('Goal distance (px)');axs[0].legend(frameon=False);fig.tight_layout();fig.savefig(o/'tworoom_error.pdf');fig.savefig(o/'tworoom_error.png',dpi=200);plt.close(fig)
fig,axes=plt.subplots(4,6,figsize=(9,6.5))
for i,row in enumerate(e):
 for j,im in enumerate(f[f"{row['case']}_compound_glass_{row['planner']}"]):
  a=axes[i,j];a.imshow(im);a.set_xticks([]);a.set_yticks([])
  if i==0:a.set_title(['Start','25','50','75','100','Goal'][j],fontsize=9)
  if j==0:a.set_ylabel(f"Case {row['case']+1}\n"+('Hierarchy' if i%2==0 else 'High-level off'),rotation=0,labelpad=29,va='center',fontsize=8)
fig.tight_layout();fig.savefig(o/'tworoom_frames.pdf');fig.savefig(o/'tworoom_frames.png',dpi=200)
