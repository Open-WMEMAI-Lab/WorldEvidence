import json,pathlib,numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
R=pathlib.Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'pdf.fonttype':42,'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5})
tasks=['robot_arm_mass','cube_gripper_carry'];labels=['Reacher: arm mass','Cube: gripper carry'];colors=['white','#869ba9','#356a91']
methods=['query_kernel','history_kernel','paired_kernel'];names=['Query only','History','Paired response']
fig=plt.figure(figsize=(7.0,5.5),layout='constrained')
outer=fig.add_gridspec(3,2,height_ratios=[1.9,1.2,1.2],hspace=.14)
for col,(task,label) in enumerate(zip(tasks,labels)):
    gs=outer[0,col].subgridspec(2,4,wspace=.02,hspace=.03)
    f=np.load(R/'results'/task/'example.npz');m=json.loads((R/'results'/task/'test.json').read_text())['metrics']
    for i in range(2):
      for j in range(4):
        ax=fig.add_subplot(gs[i,j]);ax.imshow(f['frames'][i,j],interpolation='none')
        ax.set_xticks([]);ax.set_yticks([]);ax.set_frame_on(False)
        if i==0:ax.set_title(['Initial','History','Query','Target'][j],fontsize=7,pad=2)
        if j==0:ax.set_ylabel((['Heavier','Lighter'] if col==0 else ['Can hold','Cannot hold'])[i],rotation=90,fontsize=7,labelpad=2)
    # Source images directly embedded from original released PNGs.
    for row,(metric,ylabel) in enumerate([('accuracy','Accuracy (%)'),('nre','Response error (NRE)')],start=1):
      ax=fig.add_subplot(outer[row,col])
      vals=[m[k+'__clean__correct'][metric]*(100 if metric=='accuracy' else 1) for k in methods]
      bars=ax.bar(np.arange(3),vals,color=colors,edgecolor='#25313b',linewidth=.65,width=.65)
      ax.set_ylim(0,108 if metric=='accuracy' else 1.14)
      if row==1:ax.set_title(label,fontweight='bold',fontsize=10)
      ax.set_ylabel(ylabel if col==0 else '')
      ax.set_xticks(np.arange(3),names if row==2 else ['']*3)
      ax.grid(axis='y',color='#e4e6e8',linewidth=.5,zorder=0)
      ax.set_axisbelow(True)
      for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+(.025 if metric=='nre' else 1.6),f'{v:.2f}' if metric=='accuracy' else f'{v:.3f}',ha='center',va='bottom',fontsize=7,fontweight='medium')
fig.savefig(R/'results'/'publisher_reacher_cube.pdf',bbox_inches='tight',pad_inches=.025)
fig.savefig(R/'results'/'publisher_reacher_cube.png',dpi=400,bbox_inches='tight',pad_inches=.025)
