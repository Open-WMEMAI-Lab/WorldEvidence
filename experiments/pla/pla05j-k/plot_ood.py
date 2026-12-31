import json,pathlib,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=pathlib.Path(__file__).resolve().parent;s=json.loads((R/'results/ood/support_summary.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18})
tasks=['contact_friction','action_strength','motion_damping'];labs=['Contact\nfriction','Action\nstrength','Motion\ndamping'];keys=['zero_shot','support_only','source_plus_residual'];names=['Zero target examples','32 support pairs only','Source + residual'];cols=['#999999','#7d9cb4','#2b587b'];fig,ax=plt.subplots(1,3,figsize=(10.2,3.15),layout='constrained')
for a,m,t,y in zip(ax,['accuracy','nre','endpoint_ratio'],['(a) Future discrimination','(b) Conditional response','(c) Endpoint error'],['Accuracy (%)','Normalized response error','Error / persistence']):
 for j,(k,n) in enumerate(zip(keys,names)):
  v=[s[t]['metrics'][k][m]*(100 if m=='accuracy' else 1) for t in tasks];a.bar(np.arange(3)+(j-1)*.22,v,width=.22,color=cols[j],edgecolor='#404040',lw=.4,label=n,zorder=3)
 a.set_xticks(range(3),labs);a.set_title(t);a.set_ylabel(y)
 if m=='accuracy':a.set_ylim(0,103);a.axhline(50,color='#777',ls='--',lw=.7)
 elif m=='endpoint_ratio':a.set_yscale('log');a.set_ylim(.003,5)
 else:a.axhline(1,c='#777',ls='--',lw=.7)
ax[0].legend(frameon=False,fontsize=7,loc='lower left')
fig.savefig(R/'figures/ood_transfer.pdf',bbox_inches='tight',pad_inches=.05);fig.savefig(R/'figures/ood_transfer.png',dpi=300,bbox_inches='tight',pad_inches=.05)
