"""Aggregate completed 50-pair native PushT evaluations.
Match source case, reset state, goal and initial/goal RGB observations."""
from pathlib import Path
import json,hashlib,numpy as np,csv,zipfile
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor,black
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from io import BytesIO
R=Path(__file__).resolve().parent;O=R/'full_source_bar_v5';O.mkdir(exist_ok=True)
source_sha='6ace16a732ecf724134bdcacb0496a0d6d3367409ad48c61487fc590acaefd92'
specs=[
 ('WorldEvidence_LeWAM_PushT_InvisibleBar_100_Actual_Episodes.zip','1118d93f885def66ee0a8443f629dca7c346428366418bfeef7c0db218812bdc','lewam_compare/invisible_bar',['LeWAM']),
 ('WorldEvidence_PushT_Publisher_InvisibleBar_200_Verified_Episodes.zip','ace976e70aae453f342477b213a943ef2daddebda61f7e7671e8dcb333f1a45e','native_pusht_invisible_bar_full',['lewm','golewm']),
 ('WorldEvidence_PushT_GAWM_Publisher_InvisibleBar_100_Verified_Episodes.zip','c2e1ba02b8716654fade4a6814c39d813caac400e87b9aff32565cbcdb6031c9','native_pusht_invisible_bar_gawm',['gawm']),
 ('WorldEvidence_PushT_INTACT_Publisher_InvisibleBar_100_Verified_Episodes.zip','83348144a14d7310c3d1248c694820c38686091b3108accdfa2d2b0f30cf9337','native_pusht_invisible_bar_intact',['intact']),
 ('WorldEvidence_PushT_LoL_WM_InvisibleBar_100_Verified_Episodes.zip','bf9e56bf31d512cb3c366d0fab58f43fb7b2c9e408358d608392e68408afb391','native_pusht_invisible_bar_lol',['lol'])]
labels={'LeWAM':'LeWAM (direct flow actor)','lewm':'LeWM (latent candidate planner)','golewm':'GOLeWM (slot candidate planner)','gawm':'GAWM (native candidate planner)','intact':'INTACT-JEPA (direct H5/RH5 actor)','lol':'LoL-WM (native hierarchy)'}
base={};rows=[];verified=[];compute={}
for fn,sha,folder,models in specs:
 p=R/fn; assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
 with zipfile.ZipFile(p) as z:
  assert z.testzip() is None
  vraw=z.read(folder+'/verification.json');v=json.loads(vraw)
  if models==['LeWAM']:
   prot=json.loads(z.read(folder+'/PROTOCOL.json'));assert prot['suite_sha256']==source_sha and prot['physical_calls']==100
   assert v['status']=='PASS' and v['verified_episodes']==100 and v['exact_physics_replay_controls']==10000
  elif models==['lol']:
   prot=json.loads(z.read('native_pusht_invisible_bar_full/protocol.json'));assert prot['source_sha256']==source_sha and prot['control_budget']==100
   assert v['verified_episodes']==100 and v['independent_native_replay_controls']==10000
   src=[n for n in z.namelist() if n.endswith('pusht_2b_ood_invisible_bar_truepush.json')];assert len(src)==1 and hashlib.sha256(z.read(src[0])).hexdigest()==source_sha
  else:
   prot=json.loads(z.read(folder+'/protocol.json'));assert prot['source_sha256']==source_sha and prot['control_budget']==100
   assert v['verified_episodes']==100*len(models) and v['independent_native_replay_controls']==10000*len(models)
  for m in models:
   rec={}; count=[]
   if m!='LeWAM':
    assert v['summary'][m]['paired_cases']==50
    proof={(r['case'],r['condition']):r for r in v['details'] if r['model']==m};assert len(proof)==100 and all(r['exact_native_replay'] for r in proof.values())
   for i in range(50):
    for b,c in [(False,'nominal'),(True,'invisible_bar')]:
     member=f'{folder}/results/{i:02}_{int(b)}' if m=='LeWAM' else f'{folder}/results/{m}/{c}_{i:02}'
     r=json.loads(z.read(member+'.json')); f=np.load(BytesIO(z.read(member+'.npz')))['frames'];assert r['case']==i
     assert len(r['controls'])==100
     if m=='LeWAM':
      assert r['blocked']==b
      base[i,b]=(r,f[0],f[-1])
      vals=[r[k] for k in ('terminal_success','ever_success','sustained_final10')]
     else:
      q,start,goal=base[i,b];assert r['condition']==c
      assert np.array_equal(r['states'][0],q['states'][0]) and np.array_equal(r['source_goal'],q['source_goal'])
      assert np.array_equal(f[0],start) and np.array_equal(f[-1],goal)
      vals=[r[k] for k in ('physical_success_final','physical_success_ever','physical_success_sustained_final10')]
      assert vals==[proof[i,c][k] for k in ('physical_success_final','physical_success_ever','physical_success_sustained_final10')]
      if m=='lol':
       assert r['method']=='native_hierarchy' and r['model_rollout_candidates_per_round']==8 and r['model_rollout_iterations_per_round']==1
     rec[i,b]=vals
   for b in (False,True):
    count.extend(sum(bool(rec[i,b][k]) for i in range(50)) for k in range(3))
   rows.append((labels[m],count))
   verified.append({'model':m,'episodes':100,'archive_sha256':sha,'verification_sha256':hashlib.sha256(vraw).hexdigest()})
   compute[m]=({'method':'direct flow actor','executed_actions_per_call':prot['exec_actions'],'physical_calls':prot['physical_calls'],'flow_seed':prot['flow_seed']} if m=='LeWAM' else {k:prot[k] for k in ['control_budget','replans','candidate_count','plan_blocks','candidate_block_predictions','native_baseline_additional_diagnostic_predictions']})
   if m=='intact':compute[m]['actor_plan_blocks']=prot['actor_plan_blocks']
   if m=='lol':compute[m]={'method':'native hierarchical CEM','candidate_count_per_high_or_low_round':8,'iterations_per_round':1,'native_macro_work':'retained, not equivalent to flat candidate-block counts','physical_commands':100}
assert len(rows)==6
(O/'TABLE_RECEIPT.json').write_text(json.dumps({'source_sha256':source_sha,'verified_cohorts':verified,'source_case_count':50,'rows':dict(rows),'metric_columns':['nominal_terminal','nominal_ever','nominal_sustained','bar_terminal','bar_ever','bar_sustained'],'matched_start_goal_and_initial_pixels_across_methods':True,'model_specific_compute':compute,'scope':'600 native episodes, 60000 original commands and 60000 independent physical replay commands for six completed 100-episode cohorts; same physical budget, distinct compute, no pristine confirmation or all-suite ranking.'},indent=2)+'\n')
pdfmetrics.registerFont(TTFont('Serif','/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf'));pdfmetrics.registerFont(TTFont('SerifB','/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf'))
W,H=950,410;c=canvas.Canvas(str(O/'WorldEvidence_Completed_PushT_Bar_Slice.pdf'),pagesize=(W,H));L=42;Rr=W-42;y=H-35
c.setFont('SerifB',18);c.drawString(L,y,'Completed source suite: PushT invisible-bar evaluation')
y-=23;c.setFont('Serif',12.7)
for line in simpleSplit('All 50 published source tasks, paired with unchanged initial and goal states in the nominal condition. Entries are actual goal completions out of 50. The source tasks, initial and goal RGB, success predicate and 100 physical commands match; native actor and candidate planner compute do not match. No scores from incomplete model cohorts are included.','Serif',12.7,Rr-L):c.drawString(L,y,line);y-=15
y-=7;label=260;cw=(Rr-L-label)/6;x=L+label
c.setLineWidth(1.25);c.line(L,y,Rr,y)
c.setFont('SerifB',13);c.drawCentredString(x+1.5*cw,y-20,'Nominal');c.drawCentredString(x+4.5*cw,y-20,'Publisher invisible bar')
c.setLineWidth(.5);c.line(x+3,y-25,x+3*cw-3,y-25);c.line(x+3*cw+3,y-25,Rr-3,y-25)
c.setFont('Serif',12);c.drawString(L+3,y-41,'Released checkpoint / controller')
for j in range(6):c.drawCentredString(x+(j+.5)*cw,y-41,['Terminal','Ever','Sustained'][j%3])
c.line(L,y-48,Rr,y-48);y-=65
for m,rr in rows:
 c.setFont('Serif',13);c.drawString(L+3,y,m)
 for j,v in enumerate(rr):c.drawCentredString(x+(j+.5)*cw,y,f'{v}/50')
 y-=23
c.setLineWidth(1.25);c.line(L,y+10,Rr,y+10);y-=9
c.setFont('Serif',11)
for line in simpleSplit('First-hit (ever), final (terminal), and all final ten states (sustained) are separately reported. LeWAM uses a direct flow actor; INTACT-JEPA uses a history-free direct H5/RH5 actor (zero candidates; 20 actor blocks and 20 diagnostic predictions). LeWM, GOLeWM and GAWM use bounded 8-candidate, 5-block rollouts (160 candidate-block and 20 diagnostic predictions). LoL-WM uses native hierarchical CEM with 8 candidates and 1 iteration per high/low round; native macro work retained. Source exposure is not independently ruled out; no pristine confirmation or universal SOTA claim.','Serif',11,Rr-L):c.drawString(L,y,line);y-=13
c.showPage();c.save()
print(rows)
