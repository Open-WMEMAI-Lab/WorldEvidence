"""Explore previously scored fixed GAWM menus using native latent, state-probe and angular-only endpoint objectives. All scores use the frozen model and the first four sine/cosine channels for the angular endpoint."""
from score import ROOT,R,gawm,torch,np,encode,pack,pred,frozen,sha
import json
from scipy.stats import spearmanr
@torch.inference_mode()
def run():
 torch.set_num_threads(2);torch.set_num_interop_threads(1); m=gawm();h=frozen(m);print('GAWM checkpoint loaded',flush=True)
 stats=json.loads((R/'data/action_scalers_and_stats.json').read_text())['reacher'];mu=torch.tensor(stats['action_mean'],dtype=torch.float32).repeat(5);sd=torch.tensor(stats['action_scale'],dtype=torch.float32).repeat(5);d=np.load(ROOT/'branches.npz'); rows=[];arr=[]
 for i,idx in enumerate(d['ids']):
  z=[encode(m,p) for p in d['pixels'][i]];zg=encode(m,d['goals'][i]);a=pack(d['probes'],mu,sd);bank=pack(d['bank'][i],mu,sd)
  zh=torch.stack(z)[None].expand(25,-1,-1).clone();uh=a[None].expand(25,-1,-1).clone()
  for t in range(5):
   u=torch.cat([uh,bank[:,t:t+1]],dim=1);q=pred(m,zh,u);zh=torch.cat([zh[:,1:],q[:,None]],dim=1);uh=u[:,1:]
  zp=zh[:,-1];goal=m.decode_state(zg[None]);phys=m.decode_state(zp);assert goal.shape==(1,8) and phys.shape==(25,8)
  P=torch.nn.functional.normalize(phys[:,:4].reshape(25,2,2),dim=-1);G=torch.nn.functional.normalize(goal[:,:4].reshape(1,2,2),dim=-1)
  for method,sc in [('author_state_cost',(phys-goal).square().sum(-1)),('angular_only',(P-G).square().sum((-1,-2)))]:
   s=sc.cpu().numpy();actual=d['errors'][i];chosen=int(np.argmin(s));best=int(np.argmin(actual))
   rows.append({'task':int(idx),'method':method,'chosen':chosen,'terminal_error_rad':float(actual[chosen]),'regret_rad':float(actual[chosen]-actual[best]),'rho':float(spearmanr(s,actual).statistic)});arr.append(s)
  print('scored',idx,flush=True)
 assert h==frozen(m)
 (ROOT/'exploratory_state_case_results.json').write_text(json.dumps(rows,indent=2));np.save(ROOT/'exploratory_state_scores.npy',np.array(arr))
 native=json.loads((ROOT/'GAWM_case_results.json').read_text());ans={}
 for method in ('author_state_cost','angular_only'):
  r=[x for x in rows if x['method']==method];b=np.array([x['regret_rad'] for x in native if x['method']=='native']);v=np.array([x['regret_rad'] for x in r]);diff=b-v;boot=np.random.default_rng(20261225).integers(0,len(diff),(20000,len(diff)))
  ans[method]={k:float(np.mean([x[k] for x in r])) for k in ('terminal_error_rad','regret_rad','rho')};ans[method]['paired_regret_reduction_rad']=float(diff.mean());ans[method]['paired_ci95_rad']=np.quantile(diff[boot].mean(1),[.025,.975]).tolist()
 (ROOT/'exploratory_state_summary.json').write_text(json.dumps(ans,indent=2));print(json.dumps(ans,indent=2))
if __name__=='__main__':run()
