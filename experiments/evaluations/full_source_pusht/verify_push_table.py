"""Verify exact six checkpoint table counts against all saved case records and replay receipts."""
import json,hashlib,zipfile,sys,io
from pathlib import Path
import numpy as np
R=Path(sys.argv[1]);O=Path(__file__).resolve().parent
ref=json.loads((R/'full_source_bar_v5/TABLE_RECEIPT.json').read_text())
spec=[
 ('WorldEvidence_LeWAM_PushT_InvisibleBar_100_Actual_Episodes.zip','lewam_compare/invisible_bar',['LeWAM']),
 ('WorldEvidence_PushT_Publisher_InvisibleBar_200_Verified_Episodes.zip','native_pusht_invisible_bar_full',['lewm','golewm']),
 ('WorldEvidence_PushT_GAWM_Publisher_InvisibleBar_100_Verified_Episodes.zip','native_pusht_invisible_bar_gawm',['gawm']),
 ('WorldEvidence_PushT_INTACT_Publisher_InvisibleBar_100_Verified_Episodes.zip','native_pusht_invisible_bar_intact',['intact']),
 ('WorldEvidence_PushT_LoL_WM_InvisibleBar_100_Verified_Episodes.zip','native_pusht_invisible_bar_lol',['lol'])]
labels=list(ref['rows']); proofs={v['model']:v for v in ref['verified_cohorts']}
bycase={}; rows={}; counts=[]; total=0
for archive,folder,models in spec:
 p=R/archive
 assert hashlib.sha256(p.read_bytes()).hexdigest()==proofs[models[0]]['archive_sha256']
 with zipfile.ZipFile(p) as z:
  assert z.testzip() is None
  raw=z.read(folder+'/verification.json');v=json.loads(raw)
  assert hashlib.sha256(raw).hexdigest()==proofs[models[0]]['verification_sha256']
  if models==['LeWAM']: assert v['verified_episodes']==100 and v['exact_physics_replay_controls']==10000
  else: assert v['verified_episodes']==100*len(models) and v['independent_native_replay_controls']==10000*len(models)
  for model in models:
   summary=[];recorded=[]
   if model=='LeWAM': proof={(x['case'],bool(x['blocked'])):x for x in v['details']}
   else: proof={(x['case'],x['condition']=='invisible_bar'):x for x in v['details'] if x['model']==model}
   assert len(proof)==100
   for bar in (False,True):
    condition='invisible_bar' if bar else 'nominal'; values=[]
    for i in range(50):
     pth=f'{folder}/results/{i:02}_{int(bar)}' if model=='LeWAM' else f'{folder}/results/{model}/{condition}_{i:02}'
     x=json.loads(z.read(pth+'.json'));rgb=np.load(io.BytesIO(z.read(pth+'.npz')))['frames']
     assert x['case']==i and len(x['controls'])==100
     start_goal=[np.asarray(x['states'][0]),np.asarray(x['source_goal']),rgb[0],rgb[-1]]
     assert all(a.size>0 for a in start_goal)
     if model=='LeWAM':
      assert x['blocked']==bar
      bycase[(i,bar)]=start_goal;metrics=['terminal_success','ever_success','sustained_final10']
     else:
      assert x['condition']==condition and all(np.array_equal(a,b) for a,b in zip(start_goal,bycase[(i,bar)]))
      assert proof[i,bar]['exact_native_replay']
      metrics=['physical_success_final','physical_success_ever','physical_success_sustained_final10']
     y=[int(bool(x[k])) for k in metrics];assert y[2]<=y[0]<=y[1]
     # Replay records verify each episode; compared goal flags directly for every model.
     for k,yy in zip(metrics,y):
      assert int(bool(proof[i,bar][k]))==yy,(model,i,k,proof[i,bar].keys())
     values.append(y);recorded.append({'case':i,'condition':condition,'terminal':y[0],'ever':y[1],'sustained':y[2]});total+=1
    summary.extend(np.asarray(values).sum(axis=0).tolist())
   label=labels[len(rows)];assert summary==ref['rows'][label],(model,summary)
   rows[label]=summary;counts.append({'model':model,'rows':recorded})
assert total==600
maxima=np.array(list(rows.values())).max(axis=0).tolist()
(O/'INDEPENDENT_SOURCE_TABLE_RECEIPT.json').write_text(json.dumps({'status':'PASS','verified_episodes':total,'original_simulator_commands':60000,'replayed_simulator_commands_from_source_verifiers':60000,'all_start_goal_states_and_RGB_match':True,'all_archives_and_verification_receipts_match_SHA256':True,'source_metrics_match_replay_receipts':True,'rows':rows,'column_maxima':maxima,'counts':counts,'source_protocol':ref},indent=2)+'\n')
print(rows,maxima)
