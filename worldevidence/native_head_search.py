"""Deterministic full native output-projection search."""
import hashlib
import torch
from worldevidence.continual_receipt import tensor_hash

SUFFIXES={
 "smolvla":("action_out_proj.weight","action_out_proj.bias"),
 "pi0":("action_out_proj.weight","action_out_proj.bias"),
 "pi05":("action_out_proj.weight","action_out_proj.bias"),
 "xvla":("transformer.action_decoder.fc.weight","transformer.action_decoder.bias.weight"),
 "groot":("action_head.action_decoder.layer2.W","action_head.action_decoder.layer2.b"),
 "molmoact2":("action_expert.final_layer.linear.weight","action_expert.final_layer.linear.bias"),
}

def select(model,name):
    out={}
    for suffix in SUFFIXES[name]:
        found=[(k,p) for k,p in model.named_parameters() if k.endswith(suffix)]
        if len(found)!=1:raise ValueError("Missing or ambiguous native parameter: "+name+"/"+suffix)
        k,p=found[0]
        if not p.is_floating_point() or not p.numel() or not torch.isfinite(p).all():
            raise ValueError("Invalid native parameter: "+k)
        out[k]=p
    return out

def hashes(params):
    return {k:tensor_hash(t) for k,t in sorted(params.items())}

def identity(params):
    h=hashlib.sha256()
    for k,d in hashes(params).items():h.update(k.encode()+b"\0"+d.encode()+b"\0")
    return h.hexdigest()

def candidate(base,coefficients,seed,eps=.05):
    if any(c not in (-1,0,1) for c in coefficients):raise ValueError("Invalid coefficient")
    out={}
    for k,t in sorted(base.items()):
        t=t.detach().cpu()
        if not any(coefficients):
            out[k]=t.clone();continue
        v=t.to(torch.float64 if t.dtype==torch.float64 else torch.float32)
        scale=max(float(v.square().mean().sqrt()),.01)*eps
        delta=torch.zeros_like(v)
        for j,c in enumerate(coefficients):
            if not c:continue
            token=hashlib.sha256(f"{seed}:{j}:{k}".encode()).digest()
            gen=torch.Generator(device="cpu").manual_seed(int.from_bytes(token[:8],"little"))
            direction=torch.randint(0,2,v.shape,generator=gen,dtype=torch.int8)
            delta.add_(direction.to(v.dtype).mul_(2).sub_(1),alpha=c*scale)
        out[k]=(v+delta).to(t.dtype)
        if not torch.isfinite(out[k]).all():raise ValueError("Nonfinite native candidate")
    return out

def choices(coef,index):
    if coef[index]!=0:raise ValueError("Repeated direction")
    out=[]
    for sign in (0,1,-1):
        x=list(coef);x[index]=sign;out.append(x)
    return out
