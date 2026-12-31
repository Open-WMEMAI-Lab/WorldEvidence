"""Generate publication panels from the test summaries."""
from pathlib import Path
import json,numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
mpl.rcParams.update({"font.family":"serif","font.serif":["STIX Two Text","STIXGeneral","DejaVu Serif"],"mathtext.fontset":"stix","font.size":9,"axes.labelsize":9.5,"axes.titlesize":10,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.75,"xtick.major.size":3,"ytick.major.size":3,"pdf.fonttype":42,"ps.fonttype":42,"figure.dpi":160})
labels=['Nominal','Parameter\nshift','Compound\nshift']
cols=['#436D9D','#E6A154','#8375AE']
def plot_one(ax,data,arms,metric,title):
    keys=['nominal','parameter','compound'];x=np.arange(len(keys));w=.24
    for i,(a,lab) in enumerate(arms):
        vals=[data['results'][k][a]['mean'][metric] for k in keys]
        ax.bar(x+(i-1)*w,vals,width=w*.90,color=cols[i],edgecolor='white',linewidth=.5,label=lab,zorder=3)
    ax.set_xticks(x,labels);ax.set_ylim(0,1.05);ax.set_yticks(np.arange(0,1.01,.25));ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.grid(axis='y',alpha=.18,zorder=0);ax.set_title(title,pad=9,loc='left',fontweight='semibold')
def main():
    here=Path(__file__).resolve().parent
    a=json.loads((here/'prospective_results/test.json').read_text());b=json.loads((here/'pause_results/test.json').read_text())
    aa=[('expected','Expected loss'),('worst_cost','Worst loss'),('relative_regret','Relative regret')]
    bb=[('endpoint','Endpoint'),('hold_only','Hold only'),('joint_hold','Joint hold')]
    fig,axs=plt.subplots(2,3,figsize=(7.25,4.65))
    plot_one(axs[0,0],a,aa,0,'(a)  Safe stages')
    plot_one(axs[0,1],a,aa,1,'(b)  All eight stages')
    plot_one(axs[0,2],a,aa,2,'(c)  Any violation')
    plot_one(axs[1,0],b,bb,0,'(d)  Safe stages')
    plot_one(axs[1,1],b,bb,1,'(e)  All eight stages')
    plot_one(axs[1,2],b,bb,2,'(f)  Any violation')
    for ax in axs.flat:
        ax.tick_params(axis='x',labelsize=7.5);ax.tick_params(axis='y',labelsize=8)
    ax=axs[0,1];ax.legend(loc='upper center',bbox_to_anchor=(.5,1.49),ncol=3,frameon=False,fontsize=8,handlelength=1.2,columnspacing=1.2)
    ax=axs[1,1];ax.legend(loc='upper center',bbox_to_anchor=(.5,1.49),ncol=3,frameon=False,fontsize=8,handlelength=1.2,columnspacing=1.2)
    fig.subplots_adjust(left=.07,right=.99,bottom=.10,top=.84,hspace=1.05,wspace=.38)
    fig.savefig(here/'prospective_control.pdf',bbox_inches='tight',pad_inches=.06)
    fig.savefig(here/'prospective_control.png',bbox_inches='tight',pad_inches=.06,dpi=600)
if __name__=='__main__': main()
