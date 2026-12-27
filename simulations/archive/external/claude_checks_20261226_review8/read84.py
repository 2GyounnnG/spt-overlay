"""Condition A084, three things read with the first program (fits as in conditions/read_cond.py):
1. how much of the crowding bias is wrong linking and how much is spots lost or merged: the crowded film's own spots linked by who they are, against linked by nearest partner, against every molecule alone;
2. what padding with noise does to the molecules alone, and what the film with its copy, extrapolated, comes back to: brightness divided by 1, 2**.5 and 2 (one, two and four layers of noise, the threshold raised in step);
3. how the curvature of the signed likelihood and the starting point behave as c grows.
Errors: 12 fields left out in turn. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import os,sys,json,glob
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
sys.dont_write_bytecode=True; R0=_archive('external/claude_checks_20261225/'); sys.path[:0]=[os.environ.get("FF",R0+"cd86_exam"),R0+"fix_review"] # FF: a copy of fastfit.py, fast.cpp and signed.py where the compiled file may be written
import numpy as np, fastfit as FF
from signed import combine,leave
class One:
    def map(self,f,it,chunksize=1): return map(f,it)
class SC: pass
sc=SC(); sc.dt,sc.noise=.025,.019; s2=sc.noise**2; RD=("koff","kon","D"); ex=One(); T=2.201; OUT={}
def load(d):
    fs=sorted(glob.glob(d+"/A084/s?_f??.npz")); Z=[np.load(f) for f in fs]; return Z,[json.loads(str(z["meta"])) for z in Z]
def fit(Z,gi,names):
    FF.DATA.clear(); n=len(Z); keep=[np.ones(n,bool)]+[np.arange(n)!=j for j in range(n)]
    for k in names:
        for i in range(n): FF.DATA[k,i]=(Z[i]["g%d_%s_y"%(gi,k)],Z[i]["g%d_%s_o"%(gi,k)])
    K={k:[(k,i) for i in range(n)] for k in names}; sol=dict(zip(names,FF.Fits(ex).solve([(K[k],None) for k in names],s2)))
    return {k:np.array([FF.read(sol[k][0] if j==0 else FF.drop(sol[k],~m),sc) for j,m in enumerate(keep)]) for k in names},K,sol,keep
def err(v): n=len(v)-1; return T*np.sqrt((n-1)/n*((v[1:]-v[1:].mean(0))**2).sum(0))
def pr(s,v): e=err(v); print("   %-58s"%s+"  ".join("%s %+6.1f%% (±%.1f)"%(RD[r],100*(np.exp(v[0,r])-1),100*np.exp(v[0,r])*e[r]) for r in range(3)))
if __name__=="__main__":
    PART=sys.argv[2] # 1, 2, 3a, 3b
    if PART=="1":
        print("== 1. wrong links against lost and merged spots"); Z,M=load(_scratch('c84_1'))
        for gi,g in enumerate(M[0]["gates"]):
            R,K,sol,keep=fit(Z,gi,("base","baseid","iso1","one","oneid","iso2","true")); print("linking distance %.2f µm; alone: "%g+" ".join("%s %.4g"%(a,b) for a,b in zip(RD,np.exp(R["iso1"][0,:3])))+"; false spots %d of %d"%(sum(m["false"]["base"] for m in M),sum(m["counts"]["base"][0] for m in M)))
            for a,b,c,d in(("film","base","baseid","iso1"),("film + copy","one","oneid","iso1")):
                pr(a+": all of the bias",R[b]-R[d]); pr(a+": its own spots, linked by who they are",R[c]-R[d]); pr(a+": due to linking",R[b]-R[c]); t=(R[b]-R[c])/(R[b]-R[d]); e=err(t); print("   %-58s"%"share of the bias due to linking"+"  ".join("%s %3.0f%% (±%.0f)"%(RD[r],100*t[0,r],100*e[r]) for r in range(3)))
            OUT["1_%.3f"%g]={k:R[k][0].tolist() for k in R}
    if PART=="2":
        print("== 2. padding with noise: molecules alone, film, and what comes back to zero (neighbours counted 0.8 to 2 µm away)"); REF={}
        for L,d in((1,_scratch('c84_1')),(2,_scratch('c84_r2')),(4,_scratch('c84_2'))):
            Z,M=load(d); C={k:np.array([m["counts"][k] for m in M],float) for k in("base","one","iso1")}
            for gi,g in enumerate(M[0]["gates"]):
                R,K,sol,keep=fit(Z,gi,("base","one","iso1")); N={k:np.array([(C[k][m,0].sum(),C[k][m,1].sum()/C[k][m,0].sum()) for m in keep]) for k in C}; c=N["base"][:,1]/(N["one"][:,1]-N["base"][:,1]); W=[np.r_[m*(1+c[j])/N["base"][j,0],-1.*m*c[j]/N["one"][j,0]] for j,m in enumerate(keep)]; S=combine(ex,[([q],w) for q,w in zip(K["base"]+K["one"],W[0])],s2,sol["base"][0]); Y=np.array([FF.read(S[0] if j==0 else leave(S,w),sc) for j,w in enumerate(W)]); REF.setdefault(gi,R["iso1"])
                print("%d layer%s of noise, linking distance %.2f µm: spots alone %d (%.0f%% of those at one layer), c %.2f, false spots %d"%(L,"s"[:L>1],g,C["iso1"][:,0].sum(),100*C["iso1"][:,0].sum()/OUT.setdefault("spots1",C["iso1"][:,0].sum()),c[0],sum(m["false"]["base"] for m in M)))
                pr("molecules alone, against alone at one layer",R["iso1"]-REF[gi]); pr("film, against alone at the same noise",R["base"]-R["iso1"]); pr("extrapolated, against alone at the same noise",Y-R["iso1"]); pr("extrapolated, against alone at one layer",Y-REF[gi])
                OUT["2_%d_%.3f"%(L,g)]=dict(alone=R["iso1"][0].tolist(),film=R["base"][0].tolist(),back=Y[0].tolist(),c=c[0],spots=C["iso1"][:,0].sum())
    if PART[0]=="3":
        print("== 3. how far back: curvature, starting points and error as the weight on the overlay grows (true crowding: 1, 2 and 3 layers of molecules)"); Z,M=load(_scratch('c84_1')); rng=np.random.default_rng(3)
        for gi,g in list(enumerate(M[0]["gates"]))["ab".index(PART[1])::2]:
            names=("base","one","two","iso1"); R,K,sol,keep=fit(Z,gi,names); C={k:np.array([m["counts"][k] for m in M],float) for k in names}; print("linking distance %.2f µm"%g)
            def back(a,b,c=None,tag=""):
                n=[C[a][m,1].sum()/C[a][m,0].sum() for m in keep]; k=[C[b][m,1].sum()/C[b][m,0].sum() for m in keep]; cc=[x/(y-x) if c is None else c for x,y in zip(n,k)]; W=[np.r_[m*(1+cc[j])/C[a][m,0].sum(),-1.*m*cc[j]/C[b][m,0].sum()] for j,m in enumerate(keep)]; P=[([q],w) for q,w in zip(K[a]+K[b],W[0])]
                S=combine(ex,P,s2,sol[a][0]); Y=np.array([FF.read(S[0] if j==0 else leave(S,w),sc) for j,w in enumerate(W)]); w=W[0]; H=-(w[:,None,None]*S[2]).sum(0); H0=-(sol[a][2]).sum(0)/C[a][:,0].sum(); ev,ev0=np.linalg.eigvalsh(H),np.linalg.eigvalsh(H0); ends=[]
                for t in range(8):
                    st=sol[a][0]+rng.normal(0,(.25,.25,.8,.8)); st[0]=max(st[0],np.log(2*s2+1e-8)); 
                    try: ends.append(combine(ex,P,s2,st)[0])
                    except Exception as e: ends.append(np.full(4,np.nan))
                far=max(np.abs(x-S[0]).max() for x in ends) if all(np.isfinite(x).all() for x in ends) else float("nan"); e=err(Y-R["iso1"]); e0=err(R[a]-R["iso1"]); d=(R[a]-R["iso1"])[0]
                print("   %-26s c %.2f | off "%(tag,cc[0])+"  ".join("%s %+6.1f%% -> %+5.1f%% (±%.1f; film ±%.1f)"%(RD[r],100*(np.exp(d[r])-1),100*(np.exp((Y-R["iso1"])[0,r])-1),100*e[r],100*e0[r]) for r in range(3))+" | smallest curvature %.2f of the film's, condition number %.0f (film %.0f), 8 other starts end within %.1e"%(ev.min()/ev0.min(),ev.max()/ev.min(),ev0.max()/ev0.min(),far)); OUT["3_%.3f_%s_%.2f"%(g,tag,cc[0])]=dict(c=cc[0],film=d[:3].tolist(),back=(Y-R["iso1"])[0,:3].tolist(),err=e[:3].tolist(),err0=e0[:3].tolist(),curv=ev.min()/ev0.min(),cond=ev.max()/ev.min(),cond0=ev0.max()/ev0.min(),far=float(far))
            back("base","one",tag="1 layer, + 1"); back("base","two",tag="1 layer, + 2"); back("one","two",tag="2 layers, + 1")
            for c in(.5,1.5,2,3,4): back("base","one",c,tag="1 layer, + 1, c set by hand")
    json.dump(OUT,open(sys.argv[1],"w"),default=float)
