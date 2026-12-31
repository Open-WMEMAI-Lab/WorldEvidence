"""Explore mechanism response and support discriminability from the saved native-model outputs."""
import json
from pathlib import Path
import numpy as np
root=Path(__file__).parent/"results"/"memory"
def allsplit(name):
    with np.load(root/f"{name}_data.npz",allow_pickle=False) as z:return {k:z[k] for k in z.files}
train=allsplit("train");test=allsplit("test");P=np.load(root/"predictions.npz",allow_pickle=False)
# Group by independent context with two mechanisms, five duplicated support sets. Use one support per pair.
def X(d):
    n=len(d["Y"])//10
    return d["S"].reshape(n,2,5,12,-1)[:,:,0].reshape(n,2,-1).astype(float)
x=X(train);v=X(test)
# Train ridge on A/B within-context paired contrasts, symmetric augmentation.
D=x[:,1]-x[:,0];D=np.r_[D,-D];y=np.r_[np.ones(len(x)),-np.ones(len(x))]
scale=np.maximum(np.std(D,axis=0),1e-4);Z=D/scale
w=np.linalg.solve(Z.T@Z+10*np.eye(Z.shape[1]),Z.T@y)
score=((v[:,1]-v[:,0])/scale)@w
truth=P["truth"].reshape(-1,2,5,2);true_diff=truth[:,1]-truth[:,0]
z=test["support_states"].reshape(-1,2,5,13,7)[:,:,0]
support_diff=np.linalg.norm(z[:,1,:,2:4]-z[:,0,:,2:4],axis=-1).mean(1)
rows=[]
for i in range(len(v)):
    rec={"context":i,"support_mean_block_distance_px":float(support_diff[i]),"oracle_true_mechanism_delta_mse_px2":float(np.mean(true_diff[i]**2)),"ridge_pair_order_correct":bool(score[i]>0),"ridge_pair_order_score":float(score[i])}
    for m in ["memory","crossed_memory","state_only","action_only","zero_displacement"]:
        a=P[m].reshape(-1,2,5,2);d=a[:,1]-a[:,0]
        rec[m+"_mechanism_effect_error_px2"]=float(np.mean((d[i]-true_diff[i])**2))
        rec[m+"_mechanism_prediction_magnitude_px2"]=float(np.mean(d[i]**2))
    rows.append(rec)
means={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!="context"}
result={"scope":"Post-result exploratory physical-mechanism difference audit. Supervised ridge A/B pair ordering uses train contexts only, fixed lambda 10, not part of native or memory model. Query-only truth branch delta and predicted branch delta compared on heldout contexts; mean over actions and two coordinates. Not a causal or theoretical identifiability proof.", "means":means,"contexts":rows}
rs=np.random.default_rng(304199);pairs={}
for l,r in [('memory','state_only'),('memory','crossed_memory')]:
 d=np.array([x[l+'_mechanism_effect_error_px2']-x[r+'_mechanism_effect_error_px2'] for x in rows]);v=d[rs.integers(0,len(d),(4000,len(d)))].mean(1);pairs[l+' minus '+r]={'n':len(d),'mean':float(d.mean()),'ci95':np.quantile(v,[.025,.975]).tolist(),'median':float(np.median(d))}
result["paired_bootstrap"]=pairs
(root/"mechanism_identifiability.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(means,indent=2))
