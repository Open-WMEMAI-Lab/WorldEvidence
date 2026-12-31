import argparse,hashlib,json,pathlib,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
R=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R))
from run_native import model,trace,MODES,A,OFF
import mujoco
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'pdf.fonttype':42,'savefig.dpi':320})
s=json.loads((R/'results/summary.json').read_text())
def save(fig,name):
    fig.savefig(R/'figures'/f'{name}.pdf',bbox_inches='tight',pad_inches=.05)
    fig.savefig(R/'figures'/f'{name}.png',bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
def lines(ax,rows,h,keys,metric,scale=1.,labels=None):
    colors=['#999999','#C36A42','#587E9F','#0B3C66','#2D866D','#6B568D']
    for k,color in zip(keys,colors):
        y=np.array([np.nan if d[metric] is None else d[metric] for d in rows[k]])*scale
        ax.plot(h,y,'o-',lw=1.8,ms=5,label=(labels or {}).get(k,k.replace('_',' ')),color=color)
        if metric=='risk':
            ci=np.array([[np.nan,np.nan] if d['risk_ci'] is None else d['risk_ci'] for d in rows[k]])*scale
            ax.fill_between(h,ci[:,0],ci[:,1],color=color,alpha=.13,lw=0)
    ax.set_xticks(h);ax.set_xlabel('Horizon (steps)');ax.set_ylim(-2,103)
fig,ax=plt.subplots(1,3,figsize=(11.7,3.15),layout='constrained')
keys=['zero','last_control','mean','consensus']
lines(ax[0],s['native'],s['horizons_steps'],keys,'risk',100);ax[0].set_ylabel('Regret > 0.5 mm (%)');ax[0].set_title('(a) Native intervention')
ax[0].legend(frameon=False,fontsize=8,loc='upper left')
lines(ax[1],s['archived']['analysis'],s['archived']['horizons'],keys,'risk',100,{'zero':'ordinary replay','last_control':'refreshed replay','mean':'mean cost','consensus':'consensus'});ax[1].legend(frameon=False,fontsize=8,loc='upper right');ax[1].set_title('(b) CF64k archive');ax[1].set_ylabel('Regret > 0.5 mm (%)')
keys=['consensus','pair_calibration','endpoint_calibration']
lines(ax[2],s['archived']['analysis'],s['archived']['horizons'],keys,'coverage',100);ax[2].set_title('(c) CF64k coverage');ax[2].set_ylabel('Queries selected (%)');ax[2].legend(frameon=False,fontsize=8)
save(fig,'replay_consensus')
# Render a recorded native trajectory, explicitly selected as largest false-consensus regret.
p=np.load(R/'results/native_rollouts.npz');d=np.load(R/'results/native_decisions.npz')
cost=d['costs'];agree=d['agree'][:,-1];reg=d['zero_regret'][:,-1]
i,g=np.unravel_index(np.argmax(np.where(agree,reg,-np.inf)),agree.shape)
c=int(cost[1,i,:,-1,g].argmin());opt=int(cost[0,i,:,-1,g].argmin())
m=model(*p['test_params'][i]);data=mujoco.MjData(m)
r=mujoco.Renderer(m,height=540,width=720)
fig,ax=plt.subplots(4,3,figsize=(7.8,5.3),layout='constrained')
for row,(mode,action,label) in enumerate([('zero',c,'Zero activation'),('last_control',c,'Last command'),('source',c,'Source: selected'),('source',opt,'Source: optimal')]):
    q,ss=trace(m,data,p['test_state'][i],mode,A[action],frames=True)
    expected=p['test_qpos'][i,MODES.index(mode),action]
    assert np.array_equal(q,expected)
    for col,t in enumerate([0,60,120]):
        from run_native import set_
        set_(m,data,ss[t]);r.update_scene(data,camera='overview')
        frame=r.render().copy();ax[row,col].imshow(frame[125:415,85:655]);ax[row,col].set_xticks([]);ax[row,col].set_yticks([]);ax[row,col].grid(False)
        for spine in ax[row,col].spines.values(): spine.set_visible(False)
        if row==0:ax[row,col].set_title(f'{t*.004:.2f} s')
        if col==0:ax[row,col].set_ylabel(label,fontsize=9)
r.close();save(fig,'native_frames')
(R/'results/frame_selection.json').write_text(json.dumps({'test_context_index':int(i),'goal_index':int(g),'selected_action_index':c,'oracle_action_index':opt,'source_regret_mm':float(reg[i,g]),'selection':'largest false-agreement regret at 120 steps; illustrative, not representative','horizon_seconds':[0,.24,.48]},indent=2))
# Load original RGB observations from the two source arrays.
ap=argparse.ArgumentParser();ap.add_argument('--archive-root',type=pathlib.Path,required=True);args=ap.parse_args()
sel=json.loads((args.archive_root/'selection.json').read_text());sha={v['sample_id']:v['sha256'] for c in sel for v in c['samples']}
fig,ax=plt.subplots(2,4,figsize=(7.9,4.0),layout='constrained')
for j,sample in enumerate([26111,54438]):
    fp=args.archive_root/'data/samples'/f'{sample:05}.npz';assert hashlib.sha256(fp.read_bytes()).hexdigest()==sha[sample]
    x=np.load(fp,allow_pickle=False)
    for k,t in enumerate([0,32,64,128]):
        ax[j,k].imshow(x['observation.images.agentview_rgb'][t],interpolation='nearest');ax[j,k].set_xticks([]);ax[j,k].set_yticks([]);ax[j,k].grid(False)
        for sp in ax[j,k].spines.values():sp.set_visible(False)
        if j==0:ax[j,k].set_title(f'Step {t}',fontsize=9)
        if k==0:ax[j,k].set_ylabel(f'ID {sample}',fontsize=9)
save(fig,'cf64k_source_frames')
