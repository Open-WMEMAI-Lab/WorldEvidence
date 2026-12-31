import json,pathlib,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=pathlib.Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'savefig.dpi':300})
def save(fig,name):
    fig.savefig(R/'figures'/f'{name}.pdf',bbox_inches='tight',pad_inches=.05)
    fig.savefig(R/'figures'/f'{name}.png',bbox_inches='tight',pad_inches=.05);plt.close(fig)
s=json.loads((R/'results/fresh_confirmation.json').read_text());tasks=['contact_friction','action_strength','motion_damping'];labs=['Contact\nfriction','Action\nstrength','Motion\ndamping'];keys=['legacy_pair_centered','history_kernel','paired_kernel'];names=['PLA05I pair-centred','History kernel','Paired kernel'];cols=['#9e9e9e','#86a3bb','#335e81']
fig,axs=plt.subplots(1,3,figsize=(10.4,3.3),layout='constrained')
for a,m,yl,title in zip(axs,['accuracy','nre','endpoint_ratio'],['Accuracy (%)','Normalized response error','Error / persistence'],['(a) Future discrimination','(b) Conditional response','(c) Endpoint error']):
 for j,(k,name) in enumerate(zip(keys,names)):
  yy=[s[t]['metrics'][k][m]*(100 if m=='accuracy' else 1) for t in tasks];xs=np.arange(3)+(j-1)*.23
  bars=a.bar(xs,yy,width=.23,color=cols[j],edgecolor='#404040',lw=.4,label=name,zorder=3)
  for i,t in enumerate(tasks):
   if s[t]['selected']==k:a.scatter(xs[i],yy[i],marker='*',s=75,c='#c25237',zorder=4,clip_on=False)
 a.set_xticks(range(3),labs);a.set_ylabel(yl);a.set_title(title)
 if m=='accuracy':a.set_ylim(0,107)
 elif m=='endpoint_ratio':a.set_yscale('log');a.set_ylim(5e-4,3)
 else:a.axhline(1,c='#888',lw=.75,ls='--')
axs[0].legend(frameon=False,fontsize=7,loc='lower left')
save(fig,'fresh_contextworld')
def plot_ctrl(npz,methods,labels,name):
 d=np.load(R/'results'/npz);dist=d['distances_mm'];end=dist[:,:,-1]
 rng=np.random.default_rng(819);boot=rng.integers(0,len(end),(2000,len(end)))
 fig,ax=plt.subplots(1,2,figsize=(8.7,3.3),layout='constrained')
 x=np.arange(len(methods));means=end.mean(0);ci=np.quantile(end[boot].mean(1),[.025,.975],axis=0)
 col=['#a9a9a9','#a5b5c2','#7b9cb5','#41678a','#2d725e','#dadada'][:len(methods)]
 ax[0].bar(x,means,color=col,edgecolor='#444',lw=.5,yerr=np.maximum(0,np.array([means-ci[0],ci[1]-means])),capsize=2,zorder=3);ax[0].set_ylabel('Terminal distance (mm)')
 ok=end<=10;acc=ok.mean(0)*100;ac=np.quantile(ok[boot].mean(1)*100,[.025,.975],axis=0);ax[1].bar(x,acc,color=col,edgecolor='#444',lw=.5,yerr=np.maximum(0,np.array([acc-ac[0],ac[1]-acc])),capsize=2,zorder=3);ax[1].set_ylabel('Success within 10 mm (%)')
 for a in ax:a.set_xticks(x,labels,fontsize=8)
 save(fig,name)
plot_ctrl('closed_loop.npz',['fixed','all','unmasked','recent','ensemble','oracle'],['Fixed','All history','Unmasked','Recent','Ensemble','Oracle'],'closed_loop_results')
if (R/'results/menu.npz').exists():plot_ctrl('menu.npz',['fixed_const','observer_const','fixed_div','obs_div','oracle_div'],['Fixed\nconstant','Observer\nconstant','Fixed\ndiverse','Observer\ndiverse','Oracle\ndiverse'],'menu_results')
