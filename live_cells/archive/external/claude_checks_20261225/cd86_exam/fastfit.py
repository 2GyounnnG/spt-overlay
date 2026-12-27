"""The same maximum-likelihood two-state fit as readouts.hmm_fit, found faster: 25 EM steps from the same start, then Newton steps with exact gradients (one forward-backward pass gives the gradient). Leaving one group out is one more Newton step from the full solution with that group's gradient and curvature taken away; no refit. The two-step correction, the left-over share and the 95 per cent intervals are the ones of fit2.py. Used on tables that hold the steps of linked tracks. Claude, 2026-12-25."""
import os,sys,json,time,ctypes as ct,subprocess
import numpy as np, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import t as T_
HERE=os.path.dirname(os.path.abspath(__file__)); SO=HERE+"/fast.so"
if not os.path.exists(SO): subprocess.check_call(["g++","-O3","-march=native","-ffast-math","-shared","-fPIC","-std=c++17",HERE+"/fast.cpp","-o",SO+".%d"%os.getpid()]); os.replace(SO+".%d"%os.getpid(),SO)
LIB=ct.CDLL(SO); LIB.estep.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_uint32,ct.c_void_p,ct.c_void_p,ct.c_void_p]; LIB.estep.restype=None
FK=mp.get_context("fork"); DATA={}; NMS=("koff","kon","D","F","step2"); LAST={}
def merge(pieces): # [(squared steps, offsets)] -> one float32 array and one offsets array
    y=np.concatenate([np.asarray(p[0],np.float32) for p in pieces]) if pieces else np.empty(0,np.float32); n=np.concatenate([np.diff(p[1]) for p in pieces]) if pieces else np.empty(0,int); o=np.zeros(len(n)+1,np.uint32); np.cumsum(n,out=o[1:]); return y,o
def raw(a): # expected counts of one shard at th = log v0, log v1, logit p01, logit p10
    key,th=a; y,o=DATA[key]; v=np.exp(th[:2]); p,q=1/(1+np.exp(-th[2:])); t=np.array([1-p,p,q,1-q]); out=np.zeros(9); v=np.ascontiguousarray(v)
    if len(y): LIB.estep(o.ctypes.data,y.ctypes.data,len(o)-1,v.ctypes.data,t.ctypes.data,out.ctypes.data)
    return out
def grad(s,th): v=np.exp(th[:2]); p,q=1/(1+np.exp(-th[2:])); s=np.asarray(s); return np.stack([s[...,6]/v[0]-s[...,4],s[...,7]/v[1]-s[...,5],s[...,1]-(s[...,0]+s[...,1])*p,s[...,2]-(s[...,2]+s[...,3])*q],-1)
class Fits: # many fits side by side; fit = (list of shard keys, fixed log v1 or None)
    def __init__(self,ex): self.ex=ex; self.n=0
    def ev(self,req): # req: list of (keys, th) -> list of arrays shards x 9
        J=[(k,th) for keys,th in req for k in keys]; order=np.argsort([-len(DATA[j[0]][0]) for j in J]); R=[None]*len(J); big=sum(len(DATA[j[0]][0]) for j in J); self.n+=big
        for i,r in zip(order,self.ex.map(raw,[J[i] for i in order],chunksize=max(1,len(J)//2000))): R[i]=r
        o=[];c=0
        for keys,th in req: o.append(np.array(R[c:c+len(keys)])); c+=len(keys)
        return o
    def solve(self,fits,sigma2,start=None,em=25,tol=1e-8,log=None): # returns th and per-shard gradient and curvature at the solution
        th=[]
        for i,(keys,fix) in enumerate(fits):
            if start is not None: a=start[i].copy()
            else:
                y=np.concatenate([DATA[k][0][::max(1,len(DATA[k][0])//20000)] for k in keys]); v=np.maximum(np.quantile(y,[.25,.75])/2,2*sigma2+1e-6); a=np.r_[np.log(v),np.log(.03/.97),np.log(.03/.97)]
            if fix is not None: a[1]=fix; a[0]=min(a[0],np.log((np.exp(fix)+2*sigma2)/2))
            th.append(a)
        for it in range(em if start is None else 0):
            for i,s in enumerate(self.ev([(f[0],th[i]) for i,f in enumerate(fits)])):
                s=s.sum(0); th[i][0]=np.log(max(s[6]/s[4],2*sigma2+1e-8))
                if fits[i][1] is None: th[i][1]=np.log(s[7]/s[5])
                p=s[1]/(s[0]+s[1]); q=s[2]/(s[2]+s[3]); th[i][2:]=np.log(p/(1-p)),np.log(q/(1-q))
        todo=set(range(len(fits))); e=1e-4; floor=np.log(2*sigma2+1e-8); steps=np.zeros(len(fits))
        for it in range(40):
            if not todo: break
            I=sorted(todo); req=[]
            for i in I: req+=[(fits[i][0],th[i])]+[(fits[i][0],th[i]+e*np.eye(4)[j]) for j in range(4)]
            S=self.ev(req)
            for n,i in enumerate(I):
                s=[x.sum(0) for x in S[5*n:5*n+5]]; g=grad(s[0],th[i]); H=np.stack([(grad(s[1+j],th[i]+e*np.eye(4)[j])-g)/e for j in range(4)],1); H=(H+H.T)/2; ix=[0,1,2,3] if fits[i][1] is None else [0,2,3]
                if th[i][0]<=floor+1e-9 and g[0]<0: ix=[k for k in ix if k!=0]
                A=H[np.ix_(ix,ix)]; ok=np.linalg.eigvalsh(A).max()<0
                if ok: d=-np.linalg.solve(A,g[ix]); d*=min(1,.4/np.abs(d).max())
                else: q=s[0]; new=np.array([np.log(max(q[6]/q[4],2*sigma2+1e-8)),np.log(q[7]/q[5]),np.log(q[1]/q[0]),np.log(q[2]/q[3])]); d=3*(new-th[i])[ix]
                th[i][ix]+=d; th[i][0]=max(th[i][0],floor); steps[i]=np.abs(d).max()
                if ok and steps[i]<tol: todo.discard(i)
        self.left=[(i,steps[i]) for i in todo]; e=1e-3; req=[]
        for i in range(len(fits)): req+=[(fits[i][0],th[i])]+[(fits[i][0],th[i]+sg*e*np.eye(4)[j]) for j in range(4) for sg in(1,-1)]
        S=self.ev(req); out=[]
        for i in range(len(fits)):
            s=S[9*i:9*i+9]; G=grad(s[0],th[i]); H=np.stack([(grad(s[1+2*j],th[i]+e*np.eye(4)[j])-grad(s[2+2*j],th[i]-e*np.eye(4)[j]))/(2*e) for j in range(4)],2); H=(H+H.transpose(0,2,1))/2; out.append((th[i],G,H,s[0],bool(th[i][0]<=floor+1e-9 and G.sum(0)[0]<0))) # last: the slow state's spread sits on its lower limit (the localisation error), as in the EM
        return out
def drop(sol,mask,fix=None,d1=0.): # solution without the shards in mask; for a fixed-D fit the new log v1 is d1 away
    th,G,H,_,low=sol; g,h=G[mask].sum(0),(H.sum(0)-H[mask].sum(0)); R=G.sum(0); ix=[k for k in ([0,1,2,3] if fix is None else [0,2,3]) if not (low and k==0)]; b=(g-R)[ix]-(0 if fix is None else h[ix,1]*d1); t=th.copy(); t[ix]+=np.linalg.solve(h[np.ix_(ix,ix)],b)
    if fix is not None: t[1]+=d1
    return t
def read(th,sc): # log koff, log kon, log D, logit bound share
    v=np.exp(th[1]); p,q=1/(1+np.exp(-th[2:])); r=-np.log1p(-(p+q))/sc.dt; return np.array([np.log(r*p/(p+q)),np.log(r*q/(p+q)),np.log(max((v-2*sc.noise**2)/(2*sc.dt),1e-12)),np.log(q/p)])
def logv(D,sc): return float(np.log(2*sc.noise**2+2*sc.dt*D))
def leftover(ex,sets,cnt,sc,groups,extra=None,log=print):
    """sets: name -> list of shard keys for A,B (apart), S, their copies: 'apart','dense','apart+copy','dense+copy','apart+points','dense+points'. cnt[key]=(ring neighbours, spots, sum r2, steps). groups: list of functions key->bool (True = left out), applied one at a time. Returns full values and one row per group."""
    F=Fits(ex); s2=sc.noise**2; names=list(sets); sol=dict(zip(names,F.solve([(sets[n],None) for n in names],s2))); bad=[(names[i],s) for i,s in F.left]; X={}
    ext=lambda n,m:sum(cnt[k][0] for k,z in zip(sets[n],m) if not z)/sum(cnt[k][1] for k,z in zip(sets[n],m) if not z); ms=lambda n,m:np.log(sum(cnt[k][2] for k,z in zip(sets[n],m) if not z)/sum(cnt[k][3] for k,z in zip(sets[n],m) if not z))
    masks={n:[np.zeros(len(sets[n]),bool)]+[np.array([g(k) for k in sets[n]]) for g in groups] for n in names}; NGR=len(groups)+1
    free={n:[np.r_[read(sol[n][0] if i==0 else drop(sol[n],m),sc),ms(n,m)] for i,m in enumerate(masks[n])] for n in names}; nb={n:[ext(n,m) for m in masks[n]] for n in names}
    LAST.update(free=free,nb=nb,sol=sol); plan=[(h,b,b+s) for h,s in(("image copy","+copy"),("not merged","+points")) for b in("apart","dense") if b+s in sets]; cor={}
    for h,b,o in plan: cor[h,b]=[(nb[b][i]/(nb[o][i]-nb[b][i]),) for i in range(NGR)]
    c0={(h,b):[free[b][i]-cor[h,b][i][0]*(free[o][i]-free[b][i]) for i in range(NGR)] for h,b,o in plan}
    jobs=[(h,b,n) for h,b,o in plan for n in(b,o)]; fx=[logv(np.exp(c0[h,b][0][2]),sc) for h,b,n in jobs]; st=[]
    for (h,b,n),f in zip(jobs,fx): a=sol[n][0].copy(); a[1]=f; st.append(a)
    sf=dict(zip(jobs,F.solve([(sets[n],f) for (h,b,n),f in zip(jobs,fx)],s2,start=st))); bad+=[(jobs[i],s) for i,s in F.left]
    for (h,b,n),f in zip(jobs,fx): X[h,b,n]=[read(sf[h,b,n][0] if i==0 else drop(sf[h,b,n],m,True,logv(np.exp(c0[h,b][i][2]),sc)-f),sc) for i,m in enumerate(masks[n])]
    res={}
    for h in dict.fromkeys(p[0] for p in plan):
        rows=[]
        for i in range(NGR):
            e=[]
            for b in("apart","dense"):
                o=b+("+copy" if h=="image copy" else "+points"); w=cor[h,b][i][0]; c=c0[h,b][i].copy(); u,v=X[h,b,b][i],X[h,b,o][i]; ix=[0,1,3]; c[ix]=(u-w*(v-u))[ix]; e.append(c)
            y0,y1=free["apart"][i],free["dense"][i]; rows.append(np.r_[y1-y0,e[1]-e[0],(e[1]-e[0])/(y1-y0)])
            if i==0: base=(y0,e[0],[nb[k][0] for k in("apart","apart"+o[5:],"dense","dense"+o[5:])])
        res[h]=(np.array(rows),base)
    return res,bad,F.n
def ci(rows): n=len(rows)-1; J=rows[1:]; return T_.ppf(.975,n-1)*np.sqrt((n-1)/n*((J-J.mean(0))**2).sum(0))
def show(h,rows,base,idx,label="",log=print): # idx: which leave-out rows make the error
    e=ci(np.r_[rows[:1],rows[idx]]); m=rows[0]; y0,c0,nb=base
    log("\n%s%s | ring neighbours: apart %.3f with copy %.3f, dense %.3f with copy %.3f | apart raw koff %.3f kon %.3f D %.4f F %.3f"%(label,h,*nb,*np.exp(y0[:3]),1/(1+np.exp(-y0[3]))))
    for n,s,f in(("raw, dense - apart",0,"%+.4f±%.4f"),("corrected, dense - apart",5,"%+.4f±%.4f"),("LEFT OVER",10,"%+.3f±%.3f")): log("   %-26s"%n+"  ".join(("%s "+f)%(NMS[i],m[s+i],e[s+i]) for i in range(5)))
    return m,e
def forward(idx,label="",log=print): # does the copy on the apart films foretell the really added ones? foretold / found, scaled by ring neighbours; and the log scale against the plain scale when reaching for zero
    f,x=LAST["free"],LAST["nb"]; N=len(x["dense"]); out={}
    for h,o in(("image copy","apart+copy"),("not merged","apart+points")):
        P=np.array([(f[o][i]-f["apart"][i])*(x["dense"][i]-x["apart"][i])/(x[o][i]-x["apart"][i])/(f["dense"][i]-f["apart"][i]) for i in range(N)]); e=ci(np.r_[P[:1],P[idx]]); out[h]=(P[0],e); log("   %sFORETOLD/FOUND, %-10s "%(label,h)+"  ".join("%s %.3f±%.3f"%(NMS[i],P[0][i],e[i]) for i in range(5)))
    for b in("apart","dense") if not label.startswith(("by film","block")) else ():
        w=x[b][0]/(x[b+"+copy"][0]-x[b][0]); y,u=f[b][0],f[b+"+copy"][0]; log("   %s%s: reading %s | with copy %s | at zero, log scale %s, plain scale %s (weight %.2f)"%(label,b,np.round(np.exp(y[:3]),3),np.round(np.exp(u[:3]),3),np.round(np.exp((y-w*(u-y))[:3]),3),np.round((np.exp(y)-w*(np.exp(u)-np.exp(y)))[:3],3),w))
    return out
