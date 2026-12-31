"""Recompute pose-policy outcomes from the released source-case records."""
from pathlib import Path
import numpy as np,json,zipfile,hashlib,io
R=Path(__file__).resolve().parent; P=R.parent/'pose_archive/WorldEvidence_PushT_Frozen_RGB_Pose_Skill_Publisher_Bar_200_Episodes.zip'
assert hashlib.sha256(P.read_bytes()).hexdigest()=='ef9081c6276731d923eb44ebbbb1d410f98f754bc233c11531a3c5472751fe55'
B=R.parents[1]/'qualification_audit/WorldEvidence_LeWAM_PushT_InvisibleBar_100_Actual_Episodes.zip'
sha=lambda b:hashlib.sha256(b).hexdigest()
f='native_pusht_bar_pose_skill';source='matched_pusht/pla05q_audit/source/suites/pusht_2b_ood_invisible_bar_truepush.json'
methods=['position_only_contact_skill','pose_aware_contact_skill'];conditions=['nominal','invisible_bar']
with zipfile.ZipFile(P) as z,zipfile.ZipFile(B) as base:
 assert z.testzip() is None and base.testzip() is None
 prot=json.loads(z.read(f+'/protocol.json'));tasks=json.loads(z.read(source))['tasks'];assert len(tasks)==50 and sha(z.read(source))==prot['source_sha256']=='6ace16a732ecf724134bdcacb0496a0d6d3367409ad48c61487fc590acaefd92'
 v=json.loads(z.read(f+'/verification.json'));assert v['verified_episodes']==200 and v['verified_original_controls']==20000 and v['independent_policy_physical_replay_controls']==20000
 proof={(x['condition'],x['case'],x['method']):x for x in v['details']};assert len(proof)==200
 results={};cells={}
 for m in methods:
  row=[]
  for c in conditions:
   cell=[]
   for i,t in enumerate(tasks):
    basename=f'{f}/results/{c}_{i:02}_{m}';raw=z.read(basename+'.json');frame=z.read(basename+'.npz');x=json.loads(raw);rgb=np.load(io.BytesIO(frame))['frames'];pr=proof[c,i,m]
    assert pr['exact_policy_and_physical_replay'] and sha(raw)==pr['trace_sha256'] and sha(frame)==pr['frame_sha256']
    assert x['case']==i and x['condition']==c and x['method']==m and len(x['controls'])==100
    assert x['requested_source_start']==t['start_state'] and x['source_goal']==t['goal_state']
    basepath=f'lewam_compare/invisible_bar/results/{i:02}_{int(c=="invisible_bar")}'
    b=json.loads(base.read(basepath+'.json'));bf=np.load(io.BytesIO(base.read(basepath+'.npz')))['frames']
    assert np.array_equal(x['states'][0],b['states'][0]) and x['source_goal']==b['source_goal'] and np.array_equal(rgb[0],bf[0]) and np.array_equal(rgb[-1],bf[-1])
    q=np.asarray(x['states']);g=np.asarray(x['source_goal']);assert q.shape==(101,7)
    pos=np.linalg.norm(q[:,:4]-g[:4],axis=1);ang=np.abs((q[:,4]-g[4]+np.pi)%(2*np.pi)-np.pi);success=(pos<20)&(ang<np.pi/9)
    out=[bool(success[-1]),bool(success.any()),bool(success[-10:].all())]
    for k,val in zip(['success_final','success_ever','success_sustained_final10'],out):assert x[k]==pr[k]==val
    assert abs(pos[-1]-x['terminal_joint_position_error_px'])<1e-12 and abs(ang[-1]-x['terminal_block_angle_error_rad'])<1e-12
    cell.append({'case':i,'terminal':out[0],'ever':out[1],'sustained':out[2],'joint':float(pos[-1]),'angle':float(ang[-1]),'source_case_sha256':sha(json.dumps(t,sort_keys=True,separators=(',',':')).encode()),'trace_sha256':sha(raw),'frames_sha256':sha(frame)})
   cells[(c,m)]=cell
   row.extend(sum(x[k] for x in cell) for k in ['terminal','ever','sustained'])
  results[m]=row
 assert results=={methods[0]:[6,9,6,4,5,4],methods[1]:[36,40,36,16,19,14]}
 diffs={}
 for c in conditions:
  diffs[c]={k:float(np.mean([b[k]-a[k] for a,b in zip(cells[c,methods[0]],cells[c,methods[1]])])) for k in ['terminal','ever','sustained','joint','angle']}
 for k,metric in [('terminal','success_final'),('ever','success_ever'),('sustained','success_sustained_final10'),('joint','terminal_joint_position_error_px'),('angle','terminal_block_angle_error_rad')]:
  for c in conditions:assert abs(diffs[c][k]-v['summary']['ablation_'+c]['stats'][metric]['pose_minus_position'])<1e-10
  assert abs(diffs[conditions[1]][k]-diffs[conditions[0]][k]-v['summary']['interaction']['stats'][metric]['difference_in_differences'])<1e-10
 (R/'INDEPENDENT_POSE_BLOCK_RECEIPT.json').write_text(json.dumps({'status':'PASS','archive_sha256':sha(P.read_bytes()),'source_suite_sha256':prot['source_sha256'],'episodes':200,'original_controls':20000,'independent_policy_and_physical_replay_controls':20000,'all_case_source_hashes_and_start_goal_RGB_match':True,'rows':results,'paired_differences':diffs,'condition_by_ablation_interaction':{k:diffs[conditions[1]][k]-diffs[conditions[0]][k] for k in diffs[conditions[0]]},'source_summary':v['summary'],'case_rows':{':'.join(k):vv for k,vv in cells.items()}},indent=2)+'\n')
 print(results,diffs)
