import numpy as np
from scipy.optimize import linprog
rng=np.random.default_rng(20261227)
decomp=weighted=ridge=0.
for _ in range(100):
    cost=rng.uniform(size=18); selected=rng.integers(9)
    decomp=max(decomp,abs((cost[selected]-min(cost)) - (cost[selected]-min(cost[:9])+min(cost[:9])-min(cost))))
    Z=rng.normal(size=(8,5));K=Z@Z.T
    D=np.zeros((4,8));D[np.arange(4),np.arange(0,8,2)]=1;D[np.arange(4),np.arange(1,8,2)]=-1
    W=np.eye(8)+D.T@D;lam=.1;r=rng.normal(size=(8,3))
    b=np.linalg.solve(K+lam*np.linalg.inv(W),r)
    weighted=max(weighted,abs(K@(W@(K@b-r)+lam*b)).max())
    x=rng.normal(size=(9,16));y=rng.normal(size=(9,3))
    w=np.linalg.solve(x.T@x+lam*np.eye(16),x.T@y)
    u=x.T@np.linalg.solve(x@x.T+lam*np.eye(9),y)
    ridge=max(ridge,abs(w-u).max())
assert decomp<1e-12 and weighted<1e-9 and ridge<1e-10
print(dict(finite_menu_identity_max_error=decomp,weighted_kernel_gradient_max_error=weighted,dual_primal_ridge_max_error=ridge,randomized_trials=100))
