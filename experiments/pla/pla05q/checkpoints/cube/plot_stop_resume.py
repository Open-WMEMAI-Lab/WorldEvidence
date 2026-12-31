import pathlib,json,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=pathlib.Path(__file__).resolve().parent;F=R/'figures';F.mkdir(exist_ok=True)
s=json.loads((R/'stop_resume_summary.json').read_text())['groups']
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'pdf.fonttype':42,'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5})
fig,axs=plt.subplots(1,3,figsize=(7.0,2.55),layout='constrained')
colors=['#aab0b2','#34698b'];names=['Unfiltered','Arbiter']
for ax,metric,label,lim,mul in [(axs[0],'hold_motion_violation_steps','Motion command violations',(0,112),10),(axs[1],'hold_effector_path_mm','Effector travel during hold (mm)',(0,210),1),(axs[2],'hold_cube_path_mm','Cube travel during hold (mm)',(0,220),1)]:
 vals=[s[k][metric]*mul for k in ['unfiltered','hold']]
 bs=ax.bar(range(2),vals,color=colors,edgecolor='#34434d',linewidth=.65,width=.62)
 ax.set_ylim(*lim);ax.set_ylabel(label);ax.set_xticks(range(2),names);ax.grid(axis='y',color='#e3e5e6',lw=.55);ax.set_axisbelow(True)
 for b,v in zip(bs,vals):ax.text(b.get_x()+b.get_width()/2,v+lim[1]*.018,f'{v:.0f}' if mul==10 else f'{v:.1f}',ha='center',va='bottom',fontsize=8)
fig.savefig(F/'cube_stop_resume.pdf',bbox_inches='tight',pad_inches=.04);fig.savefig(F/'cube_stop_resume.png',dpi=400,bbox_inches='tight',pad_inches=.04)
