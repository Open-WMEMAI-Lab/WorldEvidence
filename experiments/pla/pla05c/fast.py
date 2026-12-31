"""Compile and use official MuJoCo C API for the exact same feedback macro."""
import ctypes as C, pathlib, subprocess, numpy as np, mujoco
ROOT=pathlib.Path(__file__).parent; mp=pathlib.Path(mujoco.__file__).parent
lib=ROOT/'fast_step.so'
if not lib.exists():
    so=next(mp.glob('libmujoco.so.*'))
    subprocess.run(['cc','-O3','-ffp-contract=off','-fPIC','-shared','-I'+str(mp/'include'),str(ROOT/'fast_step.c'),str(so),'-Wl,-rpath,'+str(mp),'-o',str(lib)],check=True)
f=C.CDLL(str(lib)).macro_impl;f.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_void_p];f.restype=C.c_int
def macro(m,d,a,record=False):
    summary=np.empty(3,dtype=np.float64);tr=np.empty((40,10),dtype=np.float64) if record else None
    f(m._address,d._address,int(a),40,summary.ctypes.data,tr.ctypes.data if record else None)
    return float(summary[0]),int(summary[1]),float(summary[2]),tr
