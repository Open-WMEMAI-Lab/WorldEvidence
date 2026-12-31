"""Render native metric plots from signed aggregate receipts."""
import json,pathlib,sys
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t, beta
P=pathlib.Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'serif','font.serif':['STIX Two Text','STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
cols=['#637F9B','#D79C59','#7566AB']; arms=['endpoint','hold_only','joint']; pretty=['Endpoint','Hold only','Joint']
def panel(ax, rows, conditions, metric, title, ylabel, factor=1):
 x=np.arange(len(conditions)); w=.22
 for j,(arm,c) in enumerate(zip(arms,cols)):
  vs=[np.array([r[metric] for r in rows if r['arm']==arm and r.get('condition','source')==cond])*factor for cond in conditions]
  m=np.array([v.mean() for v in vs]); ci=np.array([t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)) for v in vs])
  ax.bar(x+(j-1)*w,m,w,color=c,label=pretty[j],edgecolor='white',linewidth=.35)
  if metric in ('sustained','sustained_joint'):
   intervals=[]
   for v in vs:
    k=int(np.sum(v>0)); n=len(v);lo=0 if k==0 else beta.ppf(.025,k,n-k+1);hi=1 if k==n else beta.ppf(.975,k+1,n-k);intervals.append((100*lo,100*hi))
   yerr=np.maximum(0,np.stack((m-np.array(intervals)[:,0],np.array(intervals)[:,1]-m)))
  else:yerr=ci
  ax.errorbar(x+(j-1)*w,m,yerr=yerr,fmt='none',ecolor='#292929',capsize=2,lw=.8)
 ax.set_xticks(x,('Nominal','Damping\nshift','Compound\nshift') if len(x)==3 else ('Source damping',));ax.set_title(title,loc='left',fontweight='semibold',pad=7);ax.set_ylabel(ylabel);ax.grid(axis='y',color='#e4e6ec',lw=.5);ax.set_axisbelow(True)
def main(split):
 data=json.loads((P/split/'receipt.json').read_text());rows=data['rows']; cond=['nominal','damping_ood','compound_ood'] if split=='test' else ['source']
 fig,axs=plt.subplots(1,3,figsize=(7.0,2.6),layout='constrained')
 if split=='test':
  metrics=[('sustained','(a) Sustained goal','Success (%)',100),('terminal_mm','(b) Terminal error','Distance (mm)',1),('maxhold_mm','(c) Maximum hold error','Distance (mm)',1)]
 else:
  metrics=[('sustained_joint','(a) Sustained goal','Success (%)',100),('terminal_rad','(b) Terminal error','Angle (rad)',1),('drift_rad','(c) Hold drift','Angle (rad)',1)]
 for ax,(metric,title,ylabel,fac) in zip(axs,metrics):panel(ax,rows,cond,metric,title,ylabel,fac)
 axs[0].set_ylim(0,110)
 h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,ncol=3,loc='outside upper center',frameon=False)
 for ext in ['pdf','png']:fig.savefig(P/f'{split}_transfer.{ext}',dpi=600,bbox_inches='tight')
if __name__=='__main__':main(sys.argv[1])
