"""Publication-sized vector metric plots and original source RGB frame grid."""
import pathlib,json,numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R=pathlib.Path(__file__).resolve().parent
O=R/'results';F=R/'figures';F.mkdir(exist_ok=True)
m=json.loads((O/'test.json').read_text())['metrics']
a=np.load(O/'test.npz')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'pdf.fonttype':42})
fig,ax=plt.subplots(2,4,figsize=(7.2,3.4),gridspec_kw={'wspace':.05,'hspace':.08})
frames=a['example']
for j,label in enumerate(('Initial','Interaction','Matched query','Future')):
 ax[0,j].set_title(label,size=9,loc='center',pad=3)
 for i in range(2):
  ax[i,j].imshow(frames[i,j],interpolation='nearest')
  ax[i,j].set_xticks([]);ax[i,j].set_yticks([])
  for sp in ax[i,j].spines.values():sp.set_visible(False)
ax[0,0].set_ylabel('Branch A',size=8);ax[1,0].set_ylabel('Branch B',size=8)
fig.savefig(F/'golewm_contextworld_cube_frames.pdf',bbox_inches='tight',pad_inches=.08,dpi=300)
fig.savefig(F/'golewm_contextworld_cube_frames.png',bbox_inches='tight',pad_inches=.08,dpi=300)
plt.close(fig)
labels=['Frozen slot readout','Frozen global branch','Direct residual','Paired residual']
keys=['slot_readout','global_pred','direct_residual','paired_residual'];colors=['#65758B','#A8B5C2','#468E88','#234F67']
fig,ax=plt.subplots(1,3,figsize=(7.2,2.65),gridspec_kw={'wspace':.40})
for i,(k,title,scale,ref) in enumerate([('accuracy','Future discrimination (%)',100,50),('nre','Response error',1,1),('endpoint_ratio','Endpoint error ratio',1,1)]):
 v=[m[z][k]*scale for z in keys]
 bars=ax[i].bar(range(4),v,color=colors,width=.65,linewidth=0)
 ax[i].axhline(ref,color='#7B8791',linestyle='--',linewidth=.8,zorder=0)
 ax[i].set_title(title,size=8,loc='left')
 ax[i].set_xticks(range(4));ax[i].set_xticklabels(['S','G','D','P'],size=8)
 ax[i].tick_params(length=2);ax[i].set_ylim(0,max(max(v),ref)*1.22)
 for b,n in zip(bars,v):ax[i].text(b.get_x()+b.get_width()/2,n+max(max(v),ref)*.035,f'{n:.1f}' if k=='accuracy' else f'{n:.2f}',ha='center',size=7)
 handles=[plt.Rectangle((0,0),1,1,color=c,linewidth=0,label=f'{l}: {n}') for c,l,n in zip(colors,['S','G','D','P'],labels)]
fig.legend(handles=handles,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,-.06),fontsize=7)
fig.subplots_adjust(bottom=.24)
fig.savefig(F/'golewm_contextworld_cube_metrics.pdf',bbox_inches='tight',pad_inches=.08)
fig.savefig(F/'golewm_contextworld_cube_metrics.png',bbox_inches='tight',pad_inches=.08,dpi=350)
