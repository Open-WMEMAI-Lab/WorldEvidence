"""Native frozen GAWM/LeWM predictors, same physics menus. Safe globals allowlist exact inspected official classes."""
import sys,pathlib,json,hashlib,importlib
from run_common_physics import ROOT,R,build,encode,torch,np,frozen,sha,wrap,source
from scipy.stats import spearmanr
sys.path.insert(0,str(ROOT/'source'))
# Explicitly listed from torch checkpoint static audit; import only known official modules/classes.
GAWM_GLOBALS = ['transformers.models.vit.modeling_vit.ViTLayer','transformers.models.vit.modeling_vit.ViTPatchEmbeddings','transformers.models.vit.modeling_vit.ViTMLP','torch.nn.modules.activation.Softmax','torch.nn.modules.linear.Linear','module.Attention','transformers.models.vit.modeling_vit.ViTAttention','jepa.JEPA','module.ConditionalBlock','module.FeedForward','transformers.models.vit.modeling_vit.ViTEmbeddings','transformers.activations.GELUActivation','module.ARPredictor','module.Embedder','torch.nn.modules.conv.Conv2d','module.MLP','torch.nn.modules.batchnorm.BatchNorm1d','torch.nn.modules.container.ModuleList','torch._C._nn.gelu','torch.nn.modules.activation.GELU','torch.nn.modules.normalization.LayerNorm','module.Transformer','torch.nn.modules.container.Sequential','torch.nn.modules.dropout.Dropout','torch.nn.modules.activation.SiLU','torch.nn.modules.linear.Identity','transformers.models.vit.configuration_vit.ViTConfig','transformers.models.vit.modeling_vit.ViTModel','torch.nn.modules.conv.Conv1d','module.StateProbe']
def gawm():
 p=ROOT/'gawm_reacher_object.ckpt';assert sha(p)=='c143efb709e7dcac9ac49593242b58c3c1cb2d27ce7c657227a9d0a748fadd3e'
 names=torch.serialization.get_unsafe_globals_in_checkpoint(p)
 assert set(names)==set(GAWM_GLOBALS),names
 objects=[]
 for dotted in GAWM_GLOBALS:
  mod,name=dotted.rsplit('.',1);objects.append(getattr(importlib.import_module(mod),name))
 with torch.serialization.safe_globals(objects):
  m=torch.load(p,map_location='cpu',weights_only=True)
 assert type(m).__module__=='jepa'
 m.eval().requires_grad_(False)
 return m
def pack(raw,mu,sd):
 return (torch.as_tensor(raw,dtype=torch.float32).flatten(-2)-mu)/sd
def pred(m,zh,uh):
 return m.predict(zh,m.action_encoder(uh))[:,-1]
@torch.inference_mode()
def run():
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 chosen_model=sys.argv[1];assert chosen_model in ('LeWM','GAWM')
 if chosen_model=='LeWM': m,_,_,_=build()
 else: m=gawm()
 print('loaded author checkpoint',chosen_model,sum(p.numel() for p in m.parameters()),flush=True)
 stats=json.loads((R/'data/action_scalers_and_stats.json').read_text())['reacher'];mu=torch.tensor(stats['action_mean'],dtype=torch.float32).repeat(5);sd=torch.tensor(stats['action_scale'],dtype=torch.float32).repeat(5)
 d=np.load(ROOT/'branches.npz');assert d['errors'].shape==(12,25);zero=pack(np.zeros((5,2)),mu,sd)
 results=[];scores=[];source_data=source()
 for name,m in [(chosen_model,m)]:
  h0=frozen(m)
  for i,idx in enumerate(d['ids']):
   z=[encode(m,p) for p in d['pixels'][i]];zg=encode(m,d['goals'][i]);a=pack(d['probes'],mu,sd);bank=pack(d['bank'][i],mu,sd)
   p0=pred(m,torch.stack([z[0],z[0],z[0]])[None],torch.stack([zero,zero,a[0]])[None])[0]
   p1=pred(m,torch.stack([z[0],z[0],z[1]])[None],torch.stack([zero,a[0],a[1]])[None])[0]
   p=torch.stack([p0-z[0],p1-z[1]]); y=torch.stack([z[1]-z[0],z[2]-z[1]])
   gain=float(torch.clamp((p*y).sum()/((p*p).sum()+1e-8),.25,1.5))
   actual=d['errors'][i];assert np.isfinite(actual).all()
   for method,alpha in [('native',1.),('gain',gain)]:
    zh=torch.stack(z)[None].expand(25,-1,-1).clone();uh=a[None].expand(25,-1,-1).clone()
    for step in range(5):
     u=torch.cat([uh,bank[:,step:step+1]],dim=1);q=pred(m,zh,u)
     q=zh[:,-1]+alpha*(q-zh[:,-1])
     zh=torch.cat([zh[:,1:],q[:,None]],dim=1);uh=u[:,1:]
    sc=(zh[:,-1]-zg).square().mean(-1).cpu().numpy();assert np.isfinite(sc).all()
    chosen=int(np.argmin(sc));oracle=int(np.argmin(actual))
    result={'model':name,'method':method,'task':int(idx),'gain':gain,'chosen':chosen,'best':oracle,'terminal_error_rad':float(actual[chosen]),'regret_rad':float(actual[chosen]-actual[oracle]),'oracle_error_rad':float(actual[oracle]),'success':bool(actual[chosen]<=.15),'rho':float(spearmanr(sc,actual).statistic)}
    scores.append(sc);results.append(result);print(result,flush=True)
  assert frozen(m)==h0
  (ROOT/f'{name}_frozen_state_hash.txt').write_text(h0+'\n')
 (ROOT/f'{chosen_model}_case_results.json').write_text(json.dumps(results,indent=2));np.save(ROOT/f'{chosen_model}_candidate_scores.npy',np.asarray(scores))
 summary={}
 rng=np.random.default_rng(20261225);boot=rng.integers(0,12,(20000,12))
 for name in [chosen_model]:
  summary[name]={}
  for method in ['native','gain']:
   rows=[r for r in results if r['model']==name and r['method']==method]
   summary[name][method]={k:float(np.mean([r[k] for r in rows])) for k in ['terminal_error_rad','regret_rad','oracle_error_rad','rho']}
   summary[name][method]['success_count']=sum(r['success'] for r in rows)
  bas=np.array([r['regret_rad'] for r in results if r['model']==name and r['method']=='native'])
  cor=np.array([r['regret_rad'] for r in results if r['model']==name and r['method']=='gain']);diff=bas-cor
  summary[name]['paired_regret_reduction']={'mean_rad':float(diff.mean()),'ci95_rad':np.quantile(diff[boot].mean(1),[.025,.975]).tolist(),'improved':int(sum(diff>1e-12)),'worsened':int(sum(diff< -1e-12))}
 (ROOT/f'{chosen_model}_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':run()
