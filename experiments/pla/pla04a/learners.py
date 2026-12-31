"""Diagnostic learners for the physical decision study."""
import numpy as np, torch
from torch import nn
from sklearn.preprocessing import PolynomialFeatures
class Predictor(nn.Module):
 def __init__(self):
  super().__init__();self.encoder=nn.Sequential(nn.Linear(14,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU());self.head=nn.Linear(128,32)
 def forward(self,x):return self.head(self.encoder(x))
def adapt_head(model,hq,hs,ys,lr,mask=None):
 """Independent per-example native PyTorch gradients on output head. No cross-record averaging."""
 n=hs.shape[0];w=model.head.weight.detach().expand(n,-1,-1).clone().requires_grad_(True);b=model.head.bias.detach().expand(n,-1).clone().requires_grad_(True)
 mask=torch.ones(32) if mask is None else torch.as_tensor(mask,dtype=torch.float32)
 # average over observed output dimensions only, sum across independent copies.
 for step in range(hs.shape[1]):
  for _ in range(8):
   pred=(w*hs[:,step,None,:]).sum(-1)+b
   loss=(((pred-ys[:,step])**2)*mask).sum(-1)/mask.sum()
   gw,gb=torch.autograd.grad(loss.sum(),(w,b))
   w=(w-lr*gw).detach().requires_grad_(True);b=(b-lr*gb).detach().requires_grad_(True)
 with torch.no_grad():return torch.bmm(hq,w.transpose(1,2))+b[:,None,:]
def fit_ridge(x,y):
 poly=PolynomialFeatures(degree=2,include_bias=True);z=poly.fit_transform(x.astype(np.float64));A=z.T@z+10*np.eye(z.shape[1]);xty=z.T@y.astype(np.float64);W=np.linalg.solve(A,xty);inv=np.linalg.inv(A)
 # Independent exact refit check with real first training row as an extra observation.
 s=z[0];r=y[0]-s@W;v=inv@s;upd=W+np.outer(v,r)/(1+s@v)
 direct=np.linalg.solve(A+np.outer(s,s),xty+np.outer(s,y[0]));np.testing.assert_allclose(upd,direct,rtol=1e-7,atol=1e-8)
 return poly,W,inv,A,xty,float(np.max(np.abs(upd-direct)))
def poly_transform(poly,x):
 sh=x.shape;return poly.transform(x.reshape(-1,sh[-1]).astype(np.float64)).reshape(*sh[:-1],-1)
def predict_ridge(poly,W,inv,xq,xs=None,ys=None,mask=None):
 q=poly_transform(poly,xq);base=q@W
 if xs is None:return base
 # K simultaneous observations, using Woodbury / exact ridge refit equivalence.
 s=poly_transform(poly,xs);res=ys-s@W
 if mask is not None:res=res*np.asarray(mask)
 v=s@inv;K=np.eye(s.shape[1])[None]+v@s.transpose(0,2,1);alpha=np.linalg.solve(K,res);return base+(q@v.transpose(0,2,1))@alpha
