"""Test metric arithmetic and tensor shapes."""
import numpy as np
import torch
from worldevidence.branch_model_v8 import Net,objective,outcomes,context_features
def main():
    torch.manual_seed(11)
    # These are unit-test tensors only, never used for training or evaluation.
    x=torch.zeros((2,4672));a=torch.zeros((2,4,128));y=torch.zeros((2,4,3,3));s=torch.ones((2,4))
    a[:,1,0]=.3;a[:,2,1]=.7
    model=Net()
    for mode in ("blind","absolute","effect"):
        pred,logit=model(x,a,mode)
        assert pred.shape==(2,4,3,3) and logit.shape==(2,4)
        loss=objective(pred,logit,y,s,mode)
        assert torch.isfinite(loss);model.zero_grad();loss.backward()
        if mode=="blind":
            torch.testing.assert_close(pred,pred[:,0:1].expand_as(pred))
    z=np.zeros((2,3,1536));past=np.zeros((2,64));assert context_features(z,past).shape==(2,4672)
    truth=np.zeros((2,4,3,3));truth[:,1,:]=.1;truth[:,2,:]=.2
    goal=np.zeros((2,2));u=np.maximum(0,1-np.linalg.norm(truth[:,:,-1,:2]-goal[:,None,:],axis=-1)/.2);success=u>=.85
    r=outcomes(truth,np.ones((2,4)),truth,goal,u,success)
    assert np.max(r["effect_rmse_m"])==0 and np.max(r["position_error_m"])==0 and np.max(r["regret"])==0
    shifted=truth+.4;r=outcomes(shifted,np.ones((2,4)),truth,goal,u,success)
    np.testing.assert_allclose(r["effect_rmse_m"],0,atol=1e-15)
    assert np.min(r["position_error_m"])>.6
    print("V8 numerical shape/gradient/metric regression checks passed; no research result claimed")
if __name__=="__main__":main()
