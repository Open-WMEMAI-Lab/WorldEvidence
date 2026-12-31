"""Vector publication figures from the locked test receipts."""
from pathlib import Path
import json, argparse
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
mpl.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':9,'axes.titlesize':10,'axes.labelsize':9.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42})
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures'
REACHER_ROOT=ROOT/'published_reacher_transfer'
C=['#9AA2AD','#436D9D','#E6A154','#8375AE']
def grouped(ax,streams,arms,metric,labels,title,colors,percent=False,mult=1.):
    x=np.arange(len(streams));w=.76/len(arms)
    for i,(k,label) in enumerate(arms):
        v=[s[k]['mean'][metric]*mult for s in streams]
        ax.bar(x+(i-(len(arms)-1)/2)*w,v,width=w*.91,color=colors[i],edgecolor='white',linewidth=.5,label=label,zorder=3)
    ax.set_xticks(x,labels);ax.set_title(title,loc='left',fontweight='semibold',pad=7);ax.grid(axis='y',alpha=.19,zorder=0)
    if percent: ax.set_ylim(0,1.10);ax.set_yticks([0,.25,.5,.75,1]);ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.07)
    fig.savefig(OUT/(name+'.png'),bbox_inches='tight',pad_inches=.07,dpi=600)
def data_figure():
    x=json.load(open(ROOT/'settling_results/test.json'))['results'];streams=[x['cylinder'],x['tether']]
    arms=[('source_only','Source only'),('pre_wait','Pre-wait'),('interleaved','Interleaved'),('settling','Settling')]
    f,ax=plt.subplots(1,2,figsize=(7.15,2.7))
    grouped(ax[0],streams,arms,0,['Untethered','Tethered'],'(a)  Executed menu regret',C,mult=1000)
    ax[0].set_ylabel('Goal cost regret (mm-equivalent)')
    grouped(ax[1],streams,arms,2,['Untethered','Tethered'],'(b)  Constraint-qualified goals',C,percent=True)
    handles,labels=ax[0].get_legend_handles_labels();f.legend(handles,labels,loc='upper center',ncol=4,bbox_to_anchor=(.5,.99),frameon=False,fontsize=8.5,columnspacing=1.3)
    f.subplots_adjust(left=.10,right=.99,top=.79,bottom=.17,wspace=.30)
    save(f,'settling_evidence')
def phase_figure():
    x=json.load(open(ROOT/'results/test.json'))['results'];d=json.load(open(ROOT/'new_dwell.json'))['results']
    arms=[('endpoint','Endpoint'),('joint','Joint'),('phase','Phase-specific')]
    streams=[x['parameter'],x['compound']];ds=[d['parameter'],d['compound']]
    f,ax=plt.subplots(2,2,figsize=(7.15,4.75))
    grouped(ax[0,0],streams,arms,0,['Parameter shift','Compound shift'],'(a)  Safe stages',C[1:],percent=True)
    grouped(ax[0,1],streams,arms,1,['Parameter shift','Compound shift'],'(b)  Full eight-stage completion',C[1:],percent=True)
    grouped(ax[1,0],ds,arms,1,['Parameter shift','Compound shift'],'(c)  Full-hold safe dwell',C[1:],percent=True)
    grouped(ax[1,1],streams,arms,2,['Parameter shift','Compound shift'],'(d)  Episodes with a violation',C[1:],percent=True)
    handles,labels=ax[0,0].get_legend_handles_labels();f.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,.99),frameon=False,fontsize=9,columnspacing=1.8)
    f.subplots_adjust(left=.09,right=.99,top=.88,bottom=.09,hspace=.55,wspace=.28)
    save(f,'phase_scoring')
def reacher():
    r=json.load(open(REACHER_ROOT/'test/receipt.json'))['results']
    keys=['nominal','damping_ood','compound_ood'];labels=['Nominal','Damping ×2','Mass and damping'];arms=[('endpoint','Endpoint'),('hold_only','Hold only'),('joint','Joint hold')]
    f,axs=plt.subplots(1,2,figsize=(7.15,2.7));x=np.arange(3);w=.24
    for ax,k,title in [(axs[0],'terminal_mm','(a)  Terminal goal error'),(axs[1],'maxhold_mm','(b)  Maximum error during hold')]:
        for i,(a,l) in enumerate(arms):
            v=[r[c][a][k] for c in keys];ax.bar(x+(i-1)*w,v,width=.91*w,color=C[i+1],edgecolor='white',linewidth=.5,label=l,zorder=3)
        ax.set_xticks(x,labels,fontsize=8);ax.set_title(title,loc='left',pad=8,fontweight='semibold');ax.set_ylabel('Distance (mm)');ax.grid(axis='y',alpha=.19,zorder=0)
    handles,labels=axs[0].get_legend_handles_labels();f.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,.99),frameon=False,fontsize=9,columnspacing=1.8)
    f.subplots_adjust(left=.09,right=.99,top=.79,bottom=.18,wspace=.28);save(f,'reacher_hold_transfer')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT);parser.add_argument('--reacher-root',type=Path,default=REACHER_ROOT);a=parser.parse_args();OUT=a.out;REACHER_ROOT=a.reacher_root;OUT.mkdir(parents=True,exist_ok=True);data_figure();phase_figure();reacher()
