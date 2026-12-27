import ctypes
from functools import lru_cache

import numpy as np
from scipy import optimize, special

from common import HERE
from track import HMM_EDGES


DT = .005542
EXPOSURE = .005067
DIFFUSION_SCALE = 4*(DT-EXPOSURE/3)
PARAMETERS = ("D","off","on","bound")
CAPS = ((tuple(np.log((.005,5.))),)
        + (tuple(special.logit((.0001,.9999))),)*2
        + (tuple(np.log((.006,.10))),))
INITIAL = np.array([np.log(.3),*special.logit(np.array([.22,.12])*DT/.02174),np.log(.025)])


@lru_cache(maxsize=1)
def library():
    native=ctypes.CDLL(str(HERE/"likelihood_width.so"))
    u8=np.ctypeslib.ndpointer(dtype=np.uint8,flags="C_CONTIGUOUS")
    i64=np.ctypeslib.ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
    real=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    double=ctypes.c_double
    size=ctypes.c_size_t
    native.forward.argtypes=[u8,size,real,real,real,double,double,real]
    native.forward.restype=None
    native.forward_width.argtypes=[u8,size,real,real,real,real,real,double,double,real]
    native.forward_width.restype=None
    native.pack.argtypes=[u8,size,u8,i64,i64]
    native.pack.restype=size
    native.score_short_width.argtypes=[i64,i64,real,real,real,real,real,double,double,real]
    native.score_short_width.restype=None
    return native


def emission(edges,diffusion,sigma):
    scale=4*sigma**2+diffusion*DIFFUSION_SCALE
    lo=edges[:-1]/scale
    width=np.diff(edges)/scale
    survive=np.exp(-lo)
    mass=survive*(-np.expm1(-width))
    slope=(lo*mass-width*np.exp(-lo-width))/scale
    norm=mass.sum()
    normalized=mass/norm
    derivative=(slope-normalized*slope.sum())/norm
    return normalized,derivative*DIFFUSION_SCALE,derivative*(8*sigma)


def objective(params,weighted,edges,normalization):
    diffusion=np.exp(params[0])
    off,on=special.expit(params[1:3])
    sigma=np.exp(params[3])
    bound,_,bound_sigma=emission(edges,0,sigma)
    free,free_d,free_sigma=emission(edges,diffusion,sigma)
    total=np.zeros(5,dtype=np.float64)
    native=library()
    for (one,two,sequences,_),weight in weighted:
        if weight==0:
            continue
        arm=np.zeros(5,dtype=np.float64)
        native.score_short_width(one,two,bound,free,free_d,bound_sigma,free_sigma,off,on,arm)
        for seq in sequences:
            native.forward_width(seq,len(seq),bound,free,free_d,bound_sigma,free_sigma,off,on,arm)
        total+=weight*arm
    gradient=total[1:]*(diffusion,off*(1-off),on*(1-on),sigma)
    return -total[0]/normalization,-gradient/normalization


def fit(weighted,gate,normalization,starting):
    edges=HMM_EDGES[gate]
    args=(weighted,edges,normalization)
    candidates=[]
    for start in starting:
        fit=optimize.minimize(objective,start,args=args,jac=True,method="L-BFGS-B",
                              bounds=CAPS,options={"ftol":1e-11,"gtol":1e-7})
        if np.isfinite(fit.fun) and (fit.success or np.linalg.norm(fit.jac,ord=np.inf)<=1e-5):
            candidates.append(fit)
    if not candidates:
        raise ValueError(f"Two-state HMM optimizer failed: {fit.message}")
    chosen=min(candidates,key=lambda trial:trial.fun)
    off,on=special.expit(chosen.x[1:3])
    values=[np.exp(chosen.x[0]),off/DT,on/DT,on/(off+on)]
    boundaries=[name for name,value,(lo,hi) in zip(("D","off","on","sigma"),chosen.x,CAPS)
                if min(value-lo,hi-value)<1e-5]
    return dict(values=values,x=chosen.x.tolist(),calls=sum(row.nfev for row in candidates),
                loss=float(chosen.fun),boundaries=boundaries,sigma_um=float(np.exp(chosen.x[3])))


def pack(raw,one,two):
    if not raw.size:
        return raw
    longer=np.empty_like(raw)
    size=library().pack(raw,len(raw),longer,one,two)
    return longer[:size].copy()


def self_test():
    seq=np.array([255,8,255,0,14,255,1,3,5,255,0,14,255,8],dtype=np.uint8)
    one=np.zeros(100,dtype=np.int64)
    two=np.zeros((100,100),dtype=np.int64)
    longer=pack(seq,one,two)
    np.testing.assert_array_equal(longer,[255,1,3,5])
    n=int(np.count_nonzero(seq!=255))
    output=[]
    for gate,edges in enumerate(HMM_EDGES):
        bound,_,bound_sigma=emission(edges,0,.025)
        free,derivative,free_sigma=emission(edges,.3,.025)
        actual=np.zeros(5)
        full=np.zeros(5)
        reference=np.zeros(4)
        native=library()
        native.forward(seq,len(seq),bound,free,derivative,.24,.13,reference)
        native.forward_width(seq,len(seq),bound,free,derivative,bound_sigma,free_sigma,.24,.13,full)
        native.forward_width(longer,len(longer),bound,free,derivative,bound_sigma,free_sigma,.24,.13,actual)
        native.score_short_width(one,two,bound,free,derivative,bound_sigma,free_sigma,.24,.13,actual)
        np.testing.assert_allclose(full[:4],reference,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(actual,full,rtol=1e-12,atol=1e-12)
        weighted=[((one,two,(longer,),n),1.3),((one,two,(longer,),n),-.3)]
        args=(weighted,edges,n)
        grad=optimize.check_grad(lambda p:objective(p,*args)[0],
                                 lambda p:objective(p,*args)[1],INITIAL)
        if grad>=2e-6:
            raise ValueError(f"Analytic gradient mismatch at gate {gate}: {grad}")
        output.append(float(grad))
    return output
