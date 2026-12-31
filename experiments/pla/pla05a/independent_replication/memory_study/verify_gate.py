"""Recompute calibration choices on one independent scalar context per cohort and metrics for every saved gate outcome."""
from pathlib import Path
import json,hashlib
import numpy as np
from calibration_gate_scalar import choose_calibration as scalar
from calibration_gate import choose_calibration
from memory_study import ROOT,COHORTS,WD,interval
def main():
    r=json.loads((ROOT/'gate_runs/results.json').read_text())
    w=np.load(WD);bank=w['bank'];scale=w['scale']
    contexts=0;scalar_contexts=0;score_delta=0.;error_delta=0.
    for c in COHORTS:
        vals=[];choices=[]
        for i,p in enumerate(sorted((ROOT/'runs'/c).glob('*.npz'))):
            with np.load(p) as data,np.load(ROOT/'gate_runs'/c/p.name) as g:
                ch,sc=choose_calibration(data,bank,scale);np.testing.assert_array_equal(ch,g['choice']);np.testing.assert_array_equal(sc,g['score'])
                if i==0:
                    sh,ss=scalar(data,bank,scale);np.testing.assert_array_equal(ch,sh);np.testing.assert_allclose(ss,sc,rtol=1e-11,atol=1e-11);score_delta=max(score_delta,float(np.max(np.abs(ss-sc))));scalar_contexts+=1
                frozen,adapted=data['probe_pred'][:,0],data['probe_pred'][:,1]
                target=data['probe_states'][None,:,:,5:,:]
                ef=np.hypot(frozen[...,0]-target[...,0],frozen[...,1]-target[...,1])*1000
                ea=np.hypot(adapted[...,0]-target[...,0],adapted[...,1]-target[...,1])*1000
                eg=np.where(ch[...,None],ea,ef)
                err=np.stack([ef,ea,eg],axis=1);np.testing.assert_allclose(err,g['errors_mm'],rtol=1e-12,atol=1e-12);error_delta=max(error_delta,float(np.max(np.abs(err-g['errors_mm']))))
                vals.append(err.mean(axis=(2,3,4)));choices.append(ch.mean(axis=(1,2)));contexts+=1
        vals=np.array(vals);choices=np.array(choices)
        np.testing.assert_allclose(vals.mean(0),r[c]['checkpoint_error_mean_mm'],rtol=1e-12,atol=1e-12)
        np.testing.assert_array_equal(choices.mean(0),r[c]['adapted_selection_fraction'])
        for key,d in [('final_gate_minus_frozen_mm',vals[:,-1,2]-vals[:,-1,0]),('final_gate_minus_online_mm',vals[:,-1,2]-vals[:,-1,1]),('gate_change_mm',vals[:,-1,2]-vals[:,0,2])]:
            x=interval(d);np.testing.assert_allclose([x['mean'],*x['ci95']],[r[c][key]['mean'],*r[c][key]['ci95']],rtol=1e-12,atol=1e-12)
    report=dict(contexts=contexts,scalar_calibration_contexts=scalar_contexts,scalar_max_calibration_score_abs_delta=score_delta,independent_metric_max_error_delta_mm=error_delta,all_saved_gate_choices_verified=True,all_metrics_recomputed=True,results_sha256=hashlib.sha256((ROOT/'gate_runs/results.json').read_bytes()).hexdigest())
    out=ROOT/'gate_runs/verification.json';out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
