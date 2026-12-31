"""Native MuJoCo CPU stepping; archive simulator and action menu retained."""
from pathlib import Path
import ctypes as ct
import subprocess
import numpy as np
import mujoco
from physics import ACTIONS, STEPS
ROOT=Path(__file__).resolve().parent
def build():
    root=Path(mujoco.__file__).parent
    lib=next(root.glob('libmujoco.so.*'))
    subprocess.run(['cc','-O3','-shared','-fPIC',f'-I{root}/include',str(ROOT/'fast_macro.c'),str(lib),f'-Wl,-rpath,{root}','-o',str(ROOT/'fast_macro.so')],check=True)
def load():
    lib=ct.CDLL(str(ROOT/'fast_macro.so'))
    func=lib.planar_macro
    func.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_double,ct.c_double,ct.c_int,ct.c_void_p,ct.c_void_p]
    func.restype=None
    return func
if not (ROOT/'fast_macro.so').exists():build()
FUN=load()
def macro(model,data,a,record=False):
    trace=np.empty((STEPS,7),dtype=np.float64) if record else None
    risk=np.zeros(3,dtype=np.float64)
    fx,fy=ACTIONS[a]
    FUN(model._address,data._address,fx,fy,STEPS,None if trace is None else trace.ctypes.data,risk.ctypes.data)
    return trace,risk.astype(bool)

