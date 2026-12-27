"""zero4.py (exam 4, question 2) = bact/bact_zero.py with two counts only and the share: (zero from dense less zero from sparse) / (what was taken off the sparse films). both densities taken to zero neighbours with their own copies, from the tables of bact.py; do they meet? Neighbours counted as seen in the images or between images detected apart (then c=1 by construction). Fits for bact.py. Left = 1 - (change foretold by the own copy, brought to the neighbours of the really denser film) / (real change); 0 = exactly right, 1 = no use. The mixing is done in the data (fix_review/signed.py), one fit. Neighbours: within two gates, counted in the images as they are ('seen') or between images detected apart ('apart'); others for comparison. 95% intervals: blocks of time left out in turn (film x block for the same field, stretch x block for another field).
usage: bact_fit.py films.json tables_dir procs out.json [main]      main: only the main count. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys,os,json,pickle,time
ME=sys.argv[:]; sys.path[:0]=[_archive('external/claude_checks_20261225/fix_review'),_archive('external/claude_checks_20261225/fastfit'),os.environ["SPT"]+"/work/sp10l/upstream"]
from fastfit import *
import fastfit as FF
from signed import combine,leave
from dataclasses import replace
from simulate import SCENE
from scipy.stats import t as TT
SC=replace(SCENE,dt=.005542,pulse=.005067,noise=.03); REP=json.load(open(ME[1])); D=ME[2]+"/"; ST=(0,7000,14000); NB=12; GAT=(.35,.40); RAD=[.4,.6,.7,.8,1.0,2.0]; T4=("koff","kon","D","F"); ONLY=len(ME)>5
JOB=[("time",r["rep"],k,k,a,b) for r in REP for k in range(len(r["films"])) for i,a in enumerate(ST) for b in ST[i+1:]]+[("field",r["rep"],i,j,s,s) for r in REP for i in range(len(r["films"])) for j in range(i+1,len(r["films"])) for s in ST]; tag=lambda J:"%s_%s_%d%d_%05d_%05d"%J
SETS=dict(apart=("A","B"),dense=("S",),copy=("AA","BB"),copy2=("SS",)); t0=time.time(); C={}
for n,J in enumerate(JOB):
    for b in range(NB):
        out,cnt=pickle.load(open(D+"%s_%02d.pkl"%(tag(J),b),"rb"))
        for (g,k),z in out.items():
            q=(g,k,n,b); FF.DATA[q]=FF.merge([m[0] for m in z]); a=np.zeros(1+2*len(RAD))
            for r,m in enumerate(z): c=cnt[r]; w=c["n"]; one={"A":c["own"][0]/max(w["A"],1),"B":c["own"][1]/max(w["B"],1),"S":(c["own"][0]+c["own"][1]+2*c["cross"])/max(w["A"]+w["B"],1)}[k[0]]; a+=np.r_[m[1],c["seen"][k],one*m[1]*(1 if len(k)==1 else 2)]
            C[q]=a
print("loaded %.0f s"%(time.time()-t0),flush=True); rec=[]
def axes(g): i=RAD.index(round(2*g,2)); return [("seen, 2 gates",lambda v:v[1+i]/v[0]),("apart (c=1)",lambda v:v[1+len(RAD)+i]/v[0])]
def run(ex,kind,g,pick=None,label=""):
    N0=[n for n,J in enumerate(JOB) if J[0]==kind and (pick is None or pick(J))]; key=lambda q:(JOB[q[2]][1],JOB[q[2]][2],q[3]) if kind=="time" else (JOB[q[2]][1],JOB[q[2]][4],q[3]); groups=sorted({key((0,0,n,b)) for n in N0 for b in range(NB)}); NG=len(groups); K={n:[(g,k,j,b) for k in ks for j in N0 for b in range(NB)] for n,ks in SETS.items()}; SG={n:np.array([groups.index(key(q)) for q in K[n]]) for n in K}; nm=list(SETS); sol=dict(zip(nm,FF.Fits(ex).solve([(K[n],None) for n in nm],SC.noise**2))); keep=lambda n,i: np.ones(len(K[n]),bool) if i==0 else SG[n]!=i-1
    err=lambda v: TT.ppf(.975,NG-1)*np.sqrt((NG-1)/NG*((v[1:]-v[1:].mean(0))**2).sum(0)); Y={n:np.array([FF.read(sol[n][0] if i==0 else FF.drop(sol[n],~keep(n,i)),SC) for i in range(NG+1)]) for n in ("apart","dense")}; Z={n:[np.sum([C[q] for q,m in zip(K[n],keep(n,i)) if m],0) for i in range(NG+1)] for n in K}; gap=Y["dense"]-Y["apart"]; e=err(gap)
    print("\n== %s, gate %.2f%s: real change "%(kind,g,label)+"  ".join("%s %+.1f%%±%.1f"%(a,100*(np.exp(gap[0][j])-1),100*e[j]) for j,a in enumerate(T4[:3]))+"  | read %.2f %.2f %.3f -> %.2f %.2f %.3f"%(*np.exp(Y["apart"][0][:3]),*np.exp(Y["dense"][0][:3]))+"  %.0f s"%(time.time()-t0),flush=True)
    for ax,f in axes(g):
        N={n:[(z[0],f(z)) for z in Z[n]] for n in K}
        def zero(a,b): # film (1+c), film and copy -c
            W=[]
            for i in range(NG+1): (s1,x1),(s2,x2)=N[a][i],N[b][i]; c=x1/(x2-x1); W.append((keep(a,i)*(1+c)/s1,keep(b,i)*(-c/s2)))
            (s1,x1),(s2,x2)=N[a][0],N[b][0]; c=x1/(x2-x1); S=combine(ex,[(K[a],(1+c)/s1),(K[b],-c/s2)],SC.noise**2,sol[a][0]); return c,x1,x2,np.array([FF.read(S[0] if i==0 else leave(S,np.concatenate(z)),SC) for i,z in enumerate(W)])
        try: c1,x1,y1,v1=zero("apart","copy"); c2,x2,y2,v2=zero("dense","copy2")
        except Exception as x: print("   %-16s failed %r"%(ax,x),flush=True); continue
        d=v2-v1; e=err(d); m=d/gap; em=err(m); q=d/(Y["apart"]-v1); eq=err(q)
        print("   %-16s c %.2f %.2f  zero from sparse %.2f %.2f %.3f, from dense %.2f %.2f %.3f  | they differ by "%(ax,c1,c2,*np.exp(v1[0][:3]),*np.exp(v2[0][:3]))+"  ".join("%s %+.1f%%±%.1f"%(a,100*d[0][j],100*e[j]) for j,a in enumerate(T4[:3]))+"  | share of what was taken off "+"  ".join("%+.3f±%.3f"%(q[0][j],eq[j]) for j in range(3)),flush=True); rec.append(dict(kind=kind,gate=g,label=label,axis=ax,c=[c1,c2],n=[x1,y1,x2,y2],raw=[Y["apart"][0].tolist(),Y["dense"][0].tolist()],zero=[v1[0].tolist(),v2[0].tolist()],diff=d[0].tolist(),diff_err=e.tolist(),left=m[0].tolist(),left_err=em.tolist(),share=q[0].tolist(),share_err=eq.tolist(),gap_err=err(gap).tolist(),reps=[v1[1:].tolist(),v2[1:].tolist()]))
with ProcessPoolExecutor(int(ME[3]),mp_context=FK) as ex:
    for kind in("time","field"):
        for g in GAT: run(ex,kind,g)
json.dump(rec,open(ME[4],"w")); print("%.0f s"%(time.time()-t0))
