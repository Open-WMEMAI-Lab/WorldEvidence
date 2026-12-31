import json,pathlib,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
R=pathlib.Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15,'savefig.dpi':300})
tasks=['contact_friction','action_strength','motion_damping'];labels=['Contact\nfriction','Action\nstrength','Motion\ndamping']
names=['persistence','query_only_ridge','history_ridge','pair_centered'];mn=['Persistence','Query-only ridge','History ridge','Pair-centred']
s=[json.loads((R/'results'/t/'test.json').read_text()) for t in tasks]
def save(fig,name):
 fig.savefig(R/'figures'/f'{name}.pdf',bbox_inches='tight',pad_inches=.05)
 fig.savefig(R/'figures'/f'{name}.png',bbox_inches='tight',pad_inches=.05)
 plt.close(fig)
fig,ax=plt.subplots(1,3,figsize=(10.8,3.55),layout='constrained')
colors=['#b0b1b2','#dedede','#7996af','#265879']
for a,metric,title,unit in zip(ax,['accuracy','nre','endpoint_ratio'],['(a) Future discrimination','(b) Response error','(c) Endpoint error'],['Accuracy (%)','Normalized response error','Error / persistence']):
 x=np.arange(3); width=.19
 for j,(name,label) in enumerate(zip(names,mn)):
  y=[z[name][metric]*(100 if metric=='accuracy' else 1) for z in s]
  a.bar(x+(j-1.5)*width,y,width=width,color=colors[j],edgecolor='#404040',linewidth=.45,label=label,zorder=3)
 a.set_xticks(x,labels);a.set_ylabel(unit);a.set_title(title)
 if metric=='accuracy':a.set_ylim(0,105)
 else:a.axhline(1,color='#787878',lw=.8,ls='--')
ax[0].legend(frameon=False,fontsize=7.5,loc='upper right')
save(fig,'contextworld_results')
fig,axs=plt.subplots(6,4,figsize=(8,9.1),layout='constrained')
for i,task in enumerate(tasks):
 im=np.asarray(Image.open(R/'results'/task/'actual_example.png'))
 for j in range(2):
  for k in range(4):
   a=axs[2*i+j,k];a.imshow(im[j*224:(j+1)*224,k*224:(k+1)*224],interpolation='nearest')
   a.set_xticks([]);a.set_yticks([]);a.grid(False)
   for sp in a.spines.values():sp.set_visible(False)
   if i==j==0:a.set_title(f'Step {k*5}')
   if k==0:a.set_ylabel(f'{labels[i].replace(chr(10)," ")} · {chr(65+j)}',fontsize=8)
save(fig,'contextworld_source_steps')
r=json.loads((R/'remedy/results/summary.json').read_text());keys=['zero','last_command','nominal_filter','all_history_fit','recent_contact_free_observer','oracle'];lab=['Zero','Last\ncommand','Nominal\nfilter','All\nhistory','Recent\nobserver','Oracle']
fig,ax=plt.subplots(1,2,figsize=(8.4,3.1),layout='constrained')
for a,metric,ylabel in zip(ax,['mean_regret_mm','failures'],['Mean source menu regret (mm)','Incorrect choices / 1,152']):
 a.bar(np.arange(len(keys)),[r[k][metric] for k in keys],color=['#a7a7a7']*2+['#7b9eba','#99b3c4','#265879','#ffffff'],edgecolor='#444444',linewidth=.6,zorder=3)
 a.set_xticks(np.arange(len(keys)),lab,fontsize=9);a.set_ylabel(ylabel)
save(fig,'native_observer_results')
