"""Publication vector plot of retention qualification and twenty-step forecasting."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
from matplotlib.ticker import MaxNLocator
from memory_study import ROOT,COHORTS,metrics
def ci(x):
    n=len(x); return t.ppf(.975,n-1)*np.std(x,axis=0,ddof=1)/np.sqrt(n)
def main():
    plt.rcParams.update({'font.family':'serif','font.serif':['Nimbus Roman','Liberation Serif','DejaVu Serif'],'font.size':9,'axes.labelsize':9,'xtick.labelsize':8.1,'ytick.labelsize':8.5,'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'figure.dpi':180})
    names=['Nominal','Cue shift','Parameter','Tether','Compound']
    ret=[];fore=[]
    for c in COHORTS:
        r=[];f=[]
        for p in sorted((ROOT/'runs'/c).glob('*.npz')):
            with np.load(ROOT/'gate_runs'/c/p.name) as g:
                r.append(g['errors_mm'][-1].mean(axis=(1,2,3)))
            with np.load(p) as z:
                _,_,med,_,_,_=metrics(z);f.append(med[0,:2,-1])
        ret.append(np.array(r));fore.append(np.array(f))
    fig,ax=plt.subplots(1,2,figsize=(7.18,2.95),gridspec_kw={'wspace':.29})
    color=['#b6c5df','#e9aa8f','#b7d8bc']; edge=['#647ea0','#b36348','#649b76']
    x=np.arange(5);w=.235
    for i,label in enumerate(['Frozen bank','Online bank','Validity-gated bank']):
        means=np.array([r[:,i].mean() for r in ret]);radii=np.array([ci(r[:,i]) for r in ret])
        ax[0].bar(x+(i-1)*w,means,width=w,color=color[i],edgecolor=edge[i],linewidth=.55,label=label,zorder=3)
        ax[0].errorbar(x+(i-1)*w,means,yerr=radii,capsize=2.1,fmt='none',color=edge[i],elinewidth=.8,capthick=.8,zorder=4)
    ax[0].set_xticks(x,names,rotation=24,ha='right');ax[0].set_ylabel('Probe position error (mm)');ax[0].set_title('(a) Retained-update validity',loc='left',fontweight='semibold',fontsize=9.3)
    ax[0].set_ylim(0,10);ax[0].yaxis.set_major_locator(MaxNLocator(5));fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.52,.995),ncol=3,frameon=False,handlelength=1.3,columnspacing=1.4)
    for i,label in enumerate(['Frozen bank','Online bank']):
        means=np.array([r[:,i].mean() for r in fore]);radii=np.array([ci(r[:,i]) for r in fore])
        ax[1].bar(x+(i-.5)*.32,means,width=.32,color=color[i],edgecolor=edge[i],linewidth=.55,label=label,zorder=3)
        ax[1].errorbar(x+(i-.5)*.32,means,yerr=radii,capsize=2.1,fmt='none',color=edge[i],elinewidth=.8,capthick=.8,zorder=4)
    ax[1].set_xticks(x,names,rotation=24,ha='right');ax[1].set_ylabel('H=20 endpoint error (mm)');ax[1].set_title('(b) Multi-step forecast',loc='left',fontweight='semibold',fontsize=9.3);ax[1].set_ylim(bottom=0)
    for a in ax:a.set_axisbelow(True);a.grid(axis='y',color='#d7dce3',linewidth=.5,alpha=.8);a.margins(x=.04);a.tick_params(width=.6,length=3)
    fig.subplots_adjust(left=.075,right=.985,bottom=.25,top=.80)
    p=ROOT/'figures';p.mkdir(exist_ok=True);fig.savefig(p/'memory_validity_forecast.pdf',bbox_inches='tight',pad_inches=.03);fig.savefig(p/'memory_validity_forecast.png',dpi=600,bbox_inches='tight',pad_inches=.03)
if __name__=='__main__':main()
