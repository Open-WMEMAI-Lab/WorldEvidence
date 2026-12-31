"""Evaluate continuous macro-action predictive control without discrete world hypotheses."""
import numpy as np
SEEDS=(11,22,33)
def plan(rng,n=1):
    a=rng.uniform(-np.pi,np.pi,n)
    return np.stack([np.cos(a),np.sin(a),rng.uniform(.015,.16,n),rng.uniform(.15,.95,n)],1)
def goal_plan(x,g):
    delta=g-x[3:5];dist=np.linalg.norm(delta)
    if dist<.015:return np.zeros(4)
    return np.r_[delta/dist,np.clip(dist,.015,.16),.50]
def feature(x,h,prev,p,stage,history):
    p=np.atleast_2d(p).astype(float); n=len(p)
    center=np.array([1.3,.75,.5,1.3,.75,.5])
    base=np.r_[(x-center)/.15,stage, float(history and stage)]
    trace=(h-h[0])/.15 if history and stage else np.zeros((8,6))
    previous=prev/np.array([1,1,.16,1]) if history and stage else np.zeros(4)
    v=np.r_[base,trace.ravel()/np.sqrt(8),previous]
    return np.concatenate([np.broadcast_to(v,(n,len(v))),p/np.array([1,1,.16,1])],1)
def basis(x,w,b):
    x=np.clip(x,-20,20)
    return np.c_[np.ones(len(x)),x,np.sqrt(2/w.shape[1])*np.cos(x@w+b)]
def fit(x,y,vx,vy,seed):
    rng=np.random.default_rng(seed)
    w=rng.normal(size=(x.shape[1],512))/np.sqrt(x.shape[1]);b=rng.uniform(0,2*np.pi,512)
    a=basis(x,w,b);v=basis(vx,w,b); gram=a.T@a; rhs=a.T@y
    best=None
    for reg in (.01,.1,1.,10.):
        beta=np.linalg.solve(gram+reg*np.eye(gram.shape[0]),rhs)
        pred=v@beta; loss=float(np.mean((pred[:,:3]-vy[:,:3])**2)+np.mean((np.clip(pred[:,3],0,1)-vy[:,3])**2))
        if best is None or loss<best[0]:best=(loss,reg,beta)
    return dict(w=w,b=b,beta=best[2],validation_loss=best[0],reg=best[1])
def predict(models,x):
    return np.mean([basis(x,m["w"],m["b"])@m["beta"] for m in models],axis=0)
def choose(models,x,h,prev,g,stage,history,rng):
    # Newly sampled continuous actions per decision; no precomputed outcome table.
    candidates=np.vstack([np.zeros(4),goal_plan(x,g),plan(rng,512)])
    v=predict(models,feature(x,h,prev,candidates,stage,history))
    endpoint=x[3:5]+.2*v[:,:2]
    score=np.maximum(0,1-np.linalg.norm(endpoint-g,axis=1)/.2)*np.clip(v[:,3],0,1)
    if not np.isfinite(score).all():raise RuntimeError("Nonfinite predicted score")
    return candidates[int(score.argmax())]
