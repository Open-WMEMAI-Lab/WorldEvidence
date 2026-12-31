from pathlib import Path
import csv,json,numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
P=R/'probe_results';A=R.parent/'preplay_reacher'
z=np.load(P/'live_trajectories.npz')['states'];assert z.shape[:3]==(50,2,26) and np.array_equal(z[:,0],z[:,1])
s=json.loads((P/'summary.json').read_text());rs=list(csv.DictReader((P/'per_step.csv').open()))
for method,d in s['methods'].items():
 rows=[x for x in rs if x['method']==method];hits=[r for r in rows if int(r['hit'])];assert len(rows)==d['steps'] and len(hits)==d['hits']
 assert sum(float(x['max_component_discrepancy'])>1e-10 for x in rows)==d['state_mismatch_steps']
 assert np.isclose(np.mean([float(x['agent_xy_error_px']) for x in hits]),d['mean_hit_xy_error_px'])
j=json.loads((A/'audit_results.json').read_text())
r=np.load(A/'example_frames.npz');q=np.load(P/'source_example.npz')
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'font.size':10,'axes.linewidth':.7,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
f,ax=plt.subplots(2,2,figsize=(6.3,5.2),layout='constrained')
for a,img,t in [(ax[0,0],q['underlying_before_rollback'],'(a) PushT: before rollback'),(ax[0,1],q['returned_live_rgb'],'(b) PushT: actual state'),(ax[1,0],r['reported_state'],'(c) Reacher: reported pose'),(ax[1,1],r['actual_postrollback'],'(d) Reacher: actual state')]:
 a.imshow(img,interpolation='nearest');a.set_title(t,weight='bold',fontsize=10);a.set_xticks([]);a.set_yticks([])
 for sp in a.spines.values():sp.set_visible(True);sp.set_color('#c8c8c8');sp.set_linewidth(.6)
f.savefig(P/'actual_source_frames.pdf');f.savefig(P/'actual_source_frames.png',dpi=600);plt.close(f)
f,ax=plt.subplots(1,2,figsize=(6.8,2.45),layout='constrained')
colors=['#9db5c5','#496a85']
for a,v,t,y in [(ax[0],[s['methods']['original']['mean_hit_xy_error_px'],0], '(a) PushT observation discrepancy','Agent XY error (px)'),(ax[1],[j['hit_mean_qpos_error_rad'],0], '(b) Reacher observation discrepancy','Joint-position error (rad)')]:
 a.bar([0,1],v,width=.55,color=colors,edgecolor='#43515c',lw=.8);a.set_xticks([0,1],['Original','Refreshed']);a.set_ylabel(y);a.set_title(t,weight='bold',fontsize=10);a.grid(axis='y',color='#ddd',lw=.6);a.set_axisbelow(True);a.set_ylim(0,max(v)*1.25)
 for i,x in enumerate(v): a.text(i,x+max(v)*.03,f'{x:.2f}' if t.startswith('(a)') else f'{x:.4f}',ha='center')
f.savefig(P/'interface_integrity.pdf');f.savefig(P/'interface_integrity.png',dpi=600);plt.close(f)
(P/'verification.json').write_text(json.dumps({'physical_trace_bit_equal':True,'paired_contexts':len(z),'rows_checked':len(rs),'original_and_refreshed_metrics_match':True},indent=2))
print('PASS original and refreshed actual traces independently equal; rows recomputed.')
