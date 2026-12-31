import json,pathlib,numpy as np
import matplotlib.pyplot as plt
R=pathlib.Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'grid.color':'#e1e5e8','grid.linewidth':.55,'pdf.fonttype':42})
s=json.loads((R/'state_detour_summary.json').read_text());e=json.loads((R/'state_detour_episodes.json').read_text())
colors=['#ffffff','#4c7091'];labels=['Direct','Stall reversal'];keys=['direct','stall_reverse'];x=np.arange(2)
f,axs=plt.subplots(1,3,figsize=(7.1,2.4),layout='constrained')
for ax,metric,title,ylabel in zip(axs,['final_qpos_error_rad','contacts','final_success_count'],['(a) Terminal error','(b) Contacts','(c) Final success'],['Joint error (rad)','Contacts / episode','Success (%)']):
 vals=[s['methods'][k][metric]*(2 if metric=='final_success_count' else 1) for k in keys]
 ax.bar(x,vals,color=colors,edgecolor='#34495a',width=.62)
 ax.set_xticks(x,labels,fontsize=9);ax.set_title(title,weight='bold',fontsize=10);ax.set_ylabel(ylabel,fontsize=10)
 ax.set_ylim(0,max(vals)*1.25 if metric!='final_success_count' else 100);ax.grid(axis='y');ax.set_axisbelow(True)
 for i,v in enumerate(vals):ax.text(i,v+max(vals)*.035,f'{v:.2f}' if metric!='final_success_count' else f'{v:.0f}',ha='center',fontsize=10)
f.savefig(R/'state_detour_metrics.pdf');f.savefig(R/'state_detour_metrics.png',dpi=600);plt.close(f)
p=np.load(R/'state_detour_frames.npz');f,a=plt.subplots(2,6,figsize=(7.1,2.5),layout='constrained')
for j,m in enumerate(keys):
 for k in range(6):
  a[j,k].imshow(p[m][k] if k<5 else p['goal'],interpolation='nearest')
  a[j,k].set_xticks([]);a[j,k].set_yticks([])
  for spine in a[j,k].spines.values():spine.set_visible(True);spine.set_color('#cfd5da');spine.set_linewidth(.5)
  if j==0:a[j,k].set_title(str(k*30) if k<5 else 'Goal',fontsize=10)
  if k==0:a[j,k].set_ylabel(labels[j],fontsize=10)
f.savefig(R/'state_detour_frames.pdf');f.savefig(R/'state_detour_frames.png',dpi=600);plt.close(f)
p=np.load(R/'example_frames.npz');f,a=plt.subplots(1,2,figsize=(3.3,1.65),layout='constrained')
for ax,k,title in zip(a,['reported_state','actual_postrollback'],['(a) Returned state','(b) Actual state']):
 ax.imshow(p[k],interpolation='nearest');ax.set_xticks([]);ax.set_yticks([]);ax.set_title(title,fontsize=10)
f.savefig(R/'wrapper_audit_frames.pdf');f.savefig(R/'wrapper_audit_frames.png',dpi=600);plt.close(f)
