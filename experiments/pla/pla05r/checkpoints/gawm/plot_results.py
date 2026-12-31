from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
colors=['#9BAABD','#2C647E'];plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':9})
names=[m for m in ['LeWM','GAWM'] if (R/f'{m}_summary.json').exists()]
assert len(names)==2
fig,ax=plt.subplots(1,2,figsize=(7.5,2.6),layout='constrained')
for i,name in enumerate(names):
 d=json.loads((R/f'{name}_summary.json').read_text())[name]
 for j,method in enumerate(['native','gain']):
  for a,metric in zip(ax,['regret_rad','terminal_error_rad']):
   y=d[method][metric]; x=i+(j-.5)*.31;a.bar(x,y,.29,color=colors[j],label=['Native','Observed gain'][j] if i==0 else None)
   a.annotate(f'{y:.2f}',(x,y),xytext=(0,3),textcoords='offset points',ha='center',fontsize=8)
for a,title in zip(ax,['(a) Executed menu regret','(b) Executed terminal error']):
 a.set_xticks(range(2),names);a.set_ylabel('Joint-position error (rad)');a.set_title(title,loc='left',fontweight='bold');a.grid(axis='y',alpha=.2);a.set_axisbelow(True);a.set_ylim(bottom=0,top=1.15*a.get_ylim()[1]);a.legend(frameon=False,fontsize=8)
fig.savefig(R/'common_menu_results.pdf',bbox_inches='tight');fig.savefig(R/'common_menu_results.png',dpi=400,bbox_inches='tight');plt.close(fig)
d=np.load(R/'branches.npz');fig,axes=plt.subplots(4,7,figsize=(8.2,4.35),layout='constrained')
for i,model in enumerate(names):
 rows=json.loads((R/f'{model}_case_results.json').read_text())
 for j,method in enumerate(['native','gain']):
  row=next(r for r in rows if r['task']==8 and r['method']==method);a=axes[2*i+j];frames=d['case0_frames'][row['chosen']]
  for k,f in enumerate(frames):a[k].imshow(f);a[k].set_axis_off()
  a[6].imshow(d['goals'][0]);a[6].set_axis_off()
  a[0].text(-.04,.5,f'{model}\n{method}',transform=a[0].transAxes,ha='right',va='center',fontsize=8,fontweight='medium')
  if i+j==0:
   for k,label in enumerate(['0','5','10','15','20','25','Goal']):a[k].set_title(label,fontsize=8)
fig.savefig(R/'common_menu_source_frames.pdf',bbox_inches='tight');fig.savefig(R/'common_menu_source_frames.png',dpi=400,bbox_inches='tight')
