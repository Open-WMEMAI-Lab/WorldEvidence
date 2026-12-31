import numpy as np,json,pathlib
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=pathlib.Path(__file__).resolve().parent;F=R/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'pdf.fonttype':42,'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5})
s=json.loads((R/'verified_summary.json').read_text())['groups']
keys=['clean_direct','wall_direct','wall_drop_plan','wall_detour'];names=['Clean\ndirect','Wall\ndirect','Discard\nroute','Retain\nroute'];colors=['white','#a3a8ac','#dceeef','#386a8a']
fig,axs=plt.subplots(1,3,figsize=(7.2,2.65),layout='constrained',gridspec_kw={'width_ratios':[1,1,1]})
for ax,metric,ylab,lim,fmt in [(axs[0],'success','First-hit success (%)',(0,110),'.0f'),(axs[1],'mean_terminal_distance_mm','Goal distance (mm)',(0,290),'.1f'),(axs[2],'mean_wall_interventions','Wall interventions',(0,175),'.1f')]:
 vals=[s[k][metric]*(2 if metric=='success' else 1) for k in keys]
 bars=ax.bar(range(4),vals,color=colors,edgecolor='#34434d',linewidth=.65,width=.7)
 ax.set_ylim(*lim);ax.set_ylabel(ylab);ax.set_xticks(range(4),names);ax.grid(axis='y',color='#e3e5e6',lw=.55);ax.set_axisbelow(True)
 for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+(lim[1]-lim[0])*.018,format(v,fmt),ha='center',va='bottom',fontsize=7)
 for x in ax.spines.values():x.set_linewidth(.6)
fig.savefig(F/'cube_wall_results.pdf',bbox_inches='tight',pad_inches=.04);fig.savefig(F/'cube_wall_results.png',dpi=400,bbox_inches='tight',pad_inches=.04);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(5.5,2.2),layout='constrained')
for ax,metric,ylab,lim,fmt in [(axs[0],'success','First-hit success (%)',(0,112),'.0f'),(axs[1],'mean_terminal_distance_mm','Goal distance (mm)',(0,39),'.1f')]:
 vals=[s[k][metric]*(2 if metric=='success' else 1) for k in ['mass1','mass2.5','mass4']]
 bars=ax.bar(range(3),vals,color=['white','#91a7b6','#386a8a'],edgecolor='#34434d',linewidth=.65,width=.65)
 ax.set_ylim(*lim);ax.set_ylabel(ylab);ax.set_xticks(range(3),['1×','2.5×','4×']);ax.set_xlabel('Native cube mass scale'); ax.grid(axis='y',color='#e3e5e6',lw=.55);ax.set_axisbelow(True)
 for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+(lim[1]-lim[0])*.018,format(v,fmt),ha='center',va='bottom',fontsize=7)
fig.savefig(F/'cube_mass_results.pdf',bbox_inches='tight',pad_inches=.04);fig.savefig(F/'cube_mass_results.png',dpi=400,bbox_inches='tight',pad_inches=.04);plt.close(fig)
if not (F/'replay_receipt.json').exists():raise SystemExit('Replay receipt absent: result plots saved; source frame panel still pending.')
rows=['clean_direct','wall_direct','wall_drop_plan','wall_detour'];rowlab=['Clean direct','Wall direct','Discard route','Retain route'];rep=json.loads((F/'replay_receipt.json').read_text())
fig,axs=plt.subplots(4,5,figsize=(7.2,5.6),layout='constrained',gridspec_kw={'wspace':.015,'hspace':.06})
for i,(key,label) in enumerate(zip(rows,rowlab)):
 f=np.load(F/(key+'_replay_frames.npz'));ims=f['rgb'];st=f['steps'];assert len(ims)==5
 for j,ax in enumerate(axs[i]):
  ax.imshow(ims[j],interpolation='none');ax.set_xticks([]);ax.set_yticks([]);ax.set_frame_on(False)
  ax.text(.97,.04,f'{st[j]}',transform=ax.transAxes,ha='right',va='bottom',fontsize=7,color='#111',bbox=dict(fc='white',ec='none',alpha=.85,pad=1))
  if j==0:ax.set_ylabel(label,fontsize=8.5,rotation=90,labelpad=2)
  if i==0:ax.set_title(['Start','25%','50%','75%','End'][j],fontsize=8,pad=2)
fig.savefig(F/'cube_case0_native_steps.pdf',bbox_inches='tight',pad_inches=.04);fig.savefig(F/'cube_case0_native_steps.png',dpi=400,bbox_inches='tight',pad_inches=.04)
