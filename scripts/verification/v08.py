"""Numerical comparison of fresh V8 outputs against exact archived results."""
from pathlib import Path
import argparse,math,json,hashlib,itertools
import numpy as np
import torch

def file_sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,record):
    p.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
def arrays(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    assert np.isfinite(a).all() and np.isfinite(b).all()
    exact=int(np.count_nonzero(a==b))
    return {"shape":list(a.shape),"dtype":str(a.dtype),"values":a.size,"exact":exact,
            "max_absolute_difference":float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64)))) if a.size else 0.}
def features(reference,fresh):
    ro=json.loads((reference/"complete.json").read_text());fr=json.loads((fresh/"complete.json").read_text())
    for key in ("status","physical_manifest_sha","episodes","dino","revision","model_sha","config_sha","versions"):
        assert ro[key]==fr[key],key
    assert json.loads((reference/"rows.json").read_text())==json.loads((fresh/"rows.json").read_text())
    data={}
    with np.load(reference/"data.npz",allow_pickle=False) as a,np.load(fresh/"data.npz",allow_pickle=False) as b:
        assert set(a.files)==set(b.files)
        for k in a.files:data[k]=arrays(a[k],b[k])
    feature={}
    for cond in ("clean","dark","occlusion","gaussian"):
        with np.load(reference/(cond+".npz"),allow_pickle=False) as a,np.load(fresh/(cond+".npz"),allow_pickle=False) as b:
            feature[cond]=arrays(a["features"],b["features"])
            assert feature[cond]["shape"]==[640,3,1536]
    assert sum(x["values"] for x in feature.values())==11796480
    return {"physical_rows":640,"physical_data":data,"frozen_features":feature,
            "data_values":sum(x["values"] for x in data.values()),"data_exact":sum(x["exact"] for x in data.values()),
            "feature_values":sum(x["values"] for x in feature.values()),"feature_exact":sum(x["exact"] for x in feature.values()),
            "all_arrays_exact":all(x["values"]==x["exact"] for x in [*data.values(),*feature.values()]),
            "original_feature_contract_sha256":file_sha(reference/"complete.json"),"fresh_feature_contract_sha256":file_sha(fresh/"complete.json")}
def compare_fits(reference,fresh):
    result={}
    for scope in ("both","push_only"):
        for mode in ("blind","absolute","effect"):
            for seed in (11,22,33):
                name=f"{scope}-{mode}-{seed}";a,b=reference/name,fresh/name
                x=torch.load(a/"weights.pt",map_location="cpu",weights_only=True)
                y=torch.load(b/"weights.pt",map_location="cpu",weights_only=True)
                assert set(x)==set(y)
                tensors={}
                for k in x:
                    p,q=x[k],y[k]
                    assert p.shape==q.shape and p.dtype==q.dtype
                    assert bool(torch.isfinite(p).all()) and bool(torch.isfinite(q).all())
                    tensors[k]={"values":p.numel(),"exact":int(torch.count_nonzero(p==q)),
                                "max_absolute_difference":float((p.double()-q.double()).abs().max()) if p.numel() else 0.}
                ol=json.loads((a/"learning.json").read_text());new=json.loads((b/"learning.json").read_text())
                assert len(ol)==len(new)==40 and [r["epoch"] for r in ol]==[r["epoch"] for r in new]==list(range(1,41))
                logs=arrays(np.asarray([[r["train"],r["validation"]] for r in ol]),np.asarray([[r["train"],r["validation"]] for r in new]))
                ra=json.loads((a/"complete.json").read_text());rb=json.loads((b/"complete.json").read_text())
                assert ra["weights_sha"]==file_sha(a/"weights.pt") and rb["weights_sha"]==file_sha(b/"weights.pt")
                result[name]={"weights_file_byte_identical":ra["weights_sha"]==rb["weights_sha"],
                              "tensors":len(tensors),"values":sum(t["values"] for t in tensors.values()),"exact_values":sum(t["exact"] for t in tensors.values()),
                              "max_weight_delta":max(t["max_absolute_difference"] for t in tensors.values()),"epoch_logs":logs,
                              "original_best_validation":ra["best_validation"],"fresh_best_validation":rb["best_validation"]}
    return {"runs":18,"epochs":720,"exact_weights_tensor_runs":sum(r["values"]==r["exact_values"] for r in result.values()),
            "exact_weight_values":sum(r["exact_values"] for r in result.values()),"weight_values":sum(r["values"] for r in result.values()),
            "exact_learning_log_values":sum(r["epoch_logs"]["exact"] for r in result.values()),"learning_log_values":1440,"runs_detail":result}
def read_records(path):
    # The original writer uses json.dumps(records,indent=2).
    with path.open(encoding="utf-8") as f:
        assert f.readline().strip()=="["
        current=[]
        for line in f:
            if line=="  {\n":assert not current;current=[line]
            elif current:
                current.append(line)
                if line in ("  },\n","  }\n"):
                    yield json.loads("".join(current).strip().removesuffix(","))
                    current=[]
            elif line.strip()=="]":break
            elif line.strip():raise ValueError("Invalid historical JSON array layout")
        assert not current
def stat():return {"values":0,"exact":0,"max_absolute_difference":0.,"different_non_numeric":0}
def compare_value(a,b,s):
    if isinstance(a,dict):
        assert isinstance(b,dict) and set(a)==set(b)
        for k in a:compare_value(a[k],b[k],s)
    elif isinstance(a,list):
        assert isinstance(b,list) and len(a)==len(b)
        for u,v in zip(a,b):compare_value(u,v,s)
    elif isinstance(a,bool) or isinstance(a,str) or a is None:
        s["different_non_numeric"]+=a!=b
    else:
        assert isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)) and not isinstance(b,bool)
        assert math.isfinite(a) and math.isfinite(b)
        s["values"]+=1;s["exact"]+=a==b
        s["max_absolute_difference"]=max(s["max_absolute_difference"],abs(a-b))
def compare_eval(reference,fresh):
    a,b=reference/"evaluation",fresh/"evaluation";original=json.loads((a/"complete.json").read_text());done=json.loads((b/"complete.json").read_text())
    assert original["records"]==done["records"]==92160
    assert original["records_sha"]==file_sha(a/"records.json") and done["records_sha"]==file_sha(b/"records.json")
    keys=("task","split","seed","model_seed","scope","mode","condition","horizon")
    seen=set();by_field={};by_scope={}
    for old,new in itertools.zip_longest(read_records(a/"records.json"),read_records(b/"records.json")):
        assert old is not None and new is not None and set(old)==set(new)
        key=tuple(old[k] for k in keys)
        assert key==tuple(new[k] for k in keys) and key not in seen
        seen.add(key);group=by_scope.setdefault(old["scope"],{"rows":0,"chosen_mismatch":0,"utility_mismatch":0,"success_mismatch":0})
        group["rows"]+=1;group["chosen_mismatch"]+=old["chosen"]!=new["chosen"];group["utility_mismatch"]+=old["utility"]!=new["utility"];group["success_mismatch"]+=old["success"]!=new["success"]
        for k in old:
            if k not in keys:compare_value(old[k],new[k],by_field.setdefault(k,stat()))
    assert len(seen)==92160
    summaries={}
    for name in ("summary.json","effect_minus_absolute.json","primary.json"):
        s=stat();compare_value(json.loads((a/name).read_text()),json.loads((b/name).read_text()),s);summaries[name]=s
    return {"records":len(seen),"raw_record_fields":by_field,"by_scope":by_scope,
            "numeric_record_values":sum(v["values"] for v in by_field.values()),"exact_record_values":sum(v["exact"] for v in by_field.values()),
            "summary":summaries,"original_primary":json.loads((a/"primary.json").read_text()),"fresh_primary":json.loads((b/"primary.json").read_text())}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("features","fits","evaluation"));p.add_argument("reference",type=Path);p.add_argument("fresh",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    functions={"features":features,"fits":compare_fits,"evaluation":compare_eval}
    result=functions[a.stage](a.reference,a.fresh);write(a.out,result)
    print(a.stage,"comparison:",json.dumps({k:v for k,v in result.items() if k not in ("runs_detail","physical_data","raw_record_fields")},indent=2),flush=True)
