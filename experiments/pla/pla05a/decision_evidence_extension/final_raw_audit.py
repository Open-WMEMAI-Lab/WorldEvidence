"""Independently aggregate metrics from the archived arrays and prior native-replay records."""
from pathlib import Path
import hashlib,json,subprocess,sys
from collections import defaultdict
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
D=ROOT/'audit_data'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def exact(a,b):np.testing.assert_array_equal(a,b)
def approx(a,b,atol=1e-9):np.testing.assert_allclose(a,b,atol=atol,rtol=0)
def risk(x):
 p=x[... ,1:3];v=x[...,4:6]
 return np.stack([(abs(p[...,0])<.042)&(abs(p[...,1])<.065),(abs(p[...,0])>.5)|(abs(p[...,1])>.29),np.linalg.norm(v,axis=-1)>.75],axis=-1)
def record_map(base):
 z=json.loads((base/'verification.json').read_text())
 return z,{a['path']:a for a in z['records']}
def compare_cases(summary,groups):
 metrics=summary['metrics'];count=0
 for c,methods in summary['results'].items():
  for a,entry in methods.items():
   if not isinstance(entry,dict):continue
   if 'n' in entry:
    k=(c,a);v=groups[k];assert len(v)==entry['n'],(c,a,len(v),entry['n'])
    x=np.stack([v[s] for s in sorted(v)]);approx(x.mean(0),entry['mean'],atol=1e-7);count+=len(metrics)
   elif '_minus_' in a and 'mean' in entry:
    p,q=a.split('_minus_',1);ap=groups[(c,p)];aq=groups[(c,q)];assert ap.keys()==aq.keys()
    dif=np.stack([ap[s]-aq[s] for s in sorted(ap)]);mu=dif.mean(0);half=t.ppf(.975,len(dif)-1)*dif.std(0,ddof=1)/len(dif)**.5
    approx(mu,entry['mean'],atol=1e-7)
    lo=entry.get('low',entry.get('ci95_low'));hi=entry.get('high',entry.get('ci95_high'))
    if lo is not None:approx(mu-half,lo,atol=1e-7);approx(mu+half,hi,atol=1e-7);count+=3*len(metrics)
 return count
def verify_sequence(study):
 base=D/study;v,records=record_map(base);groups=defaultdict(dict);devgroups=defaultdict(dict);macros=0
 for f in sorted((base/'episodes').rglob('*.npz')):
  path=f.relative_to(base/'episodes').as_posix();rec=records[path];assert sha(f)==rec['sha256']
  seed=int(f.stem);a=f.parent.name;c=f.parent.parent.name
  with np.load(f) as z:
   n=int(z['length']);q=int(z['pause']);tr=z['traces'];assert tr.shape==(n*8,30,7);x=tr.reshape(8,n,30,7);end=x[:,-1,-1];goals=z['goals'];er=np.linalg.norm(end[:,1:3]-goals,axis=1);vel=np.linalg.norm(end[:,4:6],axis=1)
   flags=risk(x).any(axis=(1,2));ok=(er<=.055)&(vel<=.14);safe=ok&~flags.any(1)
   prep=x[:,n-q-1,-1,1:3];drift=np.linalg.norm(end[:,1:3]-prep,axis=1);st=np.column_stack([er,vel,flags,ok,safe,drift]);approx(st,z['stages'])
   assert np.all(z['actions'].reshape(8,n)[:,-q:]==0)
   count=8*((n-q)//2*4*289*(2+q));assert count==int(z['pred_calls'])==rec['prediction_calls']
   assert rec['controls']==len(tr) and rec['microsteps']==len(tr)*30 and rec['maximum_absolute_state_difference']==0;macros+=len(tr)
   row=np.array([safe.mean(),safe.all(),flags.any(),er.mean()*1000,drift.mean()*1000,float(count),float(z['selection_time'])])
   test=(seed>=97700) if study=='compound' else (seed>=101700)
   (groups if test else devgroups)[(c,a)][seed]=row
 assert len(records)==sum(len(x) for x in groups.values())+sum(len(x) for x in devgroups.values());assert v['native_controls']==macros
 checks=compare_cases(json.load(open(base/'test.json')),groups)+compare_cases(json.load(open(base/'dev.json')),devgroups)
 return {'episodes':len(records),'controls':macros,'microsteps':macros*30,'aggregate_matches':checks,'verified_raw_file_hashes':len(records)}
def verify_settling():
 base=D/'settling';v,records=record_map(base);groups=defaultdict(dict);dg=defaultdict(dict);macros=0;arms=['source_only','pre_wait','interleaved','settling']
 for f in sorted((base/'episodes').rglob('*.npz')):
  path=f.relative_to(base/'episodes').as_posix();rec=records[path];assert sha(f)==rec['sha256'];seed=int(f.stem);c=f.parent.name
  with np.load(f) as z:
   m=z['menu_traces'];assert m.shape==(289,8,30,7);e=m[:,-1,-1];end=np.c_[e[:,1:3],e[:,4:6]];approx(end,z['menu_endpoints'])
   flags=risk(m).any(axis=(1,2));exact(flags,z['menu_risks']);g=z['goals'];actual=np.stack([np.linalg.norm(end[:,:2]-q,axis=1)+.12*np.linalg.norm(end[:,2:],axis=1)+5*flags.any(1) for q in g]);approx(actual,z['true_cost'])
   ch=z['selected'];exact(ch,np.argmin(z['predicted_cost'],axis=2));assert ch.shape==(4,4)
   pa=z['probe_actions'];assert pa.shape==(3,8);exact(np.sort(pa[0]),np.sort(pa[1]));exact(np.sort(pa[1]),np.sort(pa[2]));assert sum(pa[0]==0)==4
   probe=np.r_[False,risk(z['probe_traces']).any(axis=(1,2,3))];exact(probe,z['probe_risk'])
   mincost=actual.min(1);ix=np.arange(4)
   for i,a in enumerate(arms):
    u=ch[i];er=np.linalg.norm(end[u,:2]-g,axis=1);vel=np.linalg.norm(end[u,2:],axis=1);rr=flags[u].any(1)
    val=np.array([(actual[ix,u]-mincost).mean(),er.mean()*1000,((er<=.055)&(vel<=.14)&~rr).mean(),rr.mean(),float(probe[i])])
    (groups if seed>=99700 else dg)[(c,a)][seed]=val
   count=289*8+3*8;macros+=count;assert rec['controls']==count and rec['microsteps']==count*30 and rec['max_abs_state_error']==0
 assert len(records)==80 and v['native_controls']==macros
 # Only dict-valued conditions are comparisons; drop diagnostic scalar counts.
 def filt(a):return {**a,'results':{k:v for k,v in a['results'].items() if isinstance(v,dict)}}
 checks=compare_cases(filt(json.load(open(base/'test.json'))),groups)+compare_cases(filt(json.load(open(base/'development.json'))),dg)
 return {'mechanism_contexts':80,'controls':macros,'microsteps':macros*30,'aggregate_matches':checks,'verified_raw_file_hashes':len(records)}
def verify_branch():
 base=D/'compound';r=json.loads((base/'branch_summary.json').read_text());xs=[];different=lo=hi=qcount=0
 for f in sorted((base/'branches').glob('*.npz')):
  with np.load(f) as z:
   tc=z['true_cost'];rr=z['true_risk'];i=z['selected'];k=np.arange(len(i));a=tc[k,i[:,0]];b=tc[k,i[:,1]];minv=tc[:,:,2].min(1);ra=a[:,2]-minv;rb=b[:,2]-minv;d=rb-ra
   different+=int((i[:,0]!=i[:,1]).sum());lo+=int((d<-1e-12).sum());hi+=int((d>1e-12).sum());qcount+=len(i)
   xs.append(np.stack([a[:,0],b[:,0],a[:,1],b[:,1],ra,rb,rr[k,i[:,0],0],rr[k,i[:,1],0],rr[k,i[:,0],1],rr[k,i[:,1],1]],axis=1).mean(0))
 X=np.stack(xs);approx(X[:,::2].mean(0),r['joint_mean']);approx(X[:,1::2].mean(0),r['phase_mean']);d=X[:,1::2]-X[:,::2];mu=d.mean(0);half=t.ppf(.975,len(d)-1)*d.std(0,ddof=1)/np.sqrt(len(d));approx(mu,r['paired_difference']);approx(mu-half,r['ci95_low']);approx(mu+half,r['ci95_high']);assert (qcount,different,lo,hi)==(160,6,5,1)
 return {'actual_native_branch_queries':qcount,'native_menu_candidates':qcount*289,'aggregate_matches':25,'differing_selected_pairs':different}
if __name__=='__main__':
 s={}
 for study in ('compound','safety'):
  s[study]=verify_sequence(study);print(study,s[study],flush=True)
 s['settling']=verify_settling();print('settling',s['settling'],flush=True)
 s['branches']=verify_branch();print('branches',s['branches'],flush=True)
 rr=D/'reacher';run=subprocess.run([sys.executable,str(rr/'verify_archive.py'),'dev','test','source_cases'],capture_output=True,text=True,check=True);print(run.stdout);s['reacher']=json.loads((rr/'independent_array_audit.json').read_text())
 s['scope']='Independent raw array/aggregate and candidate-selection reanalysis; archive-level hashes verified separately, prior native exact replay receipts preserved. No new simulator execution.'
 (ROOT/'final_raw_audit.json').write_text(json.dumps(s,indent=2)+'\n');print('PASS')
