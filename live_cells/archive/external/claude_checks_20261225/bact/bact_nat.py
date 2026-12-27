"""bact_nat.py: every film and every stretch by itself, as read and taken to zero neighbours with its own copy, from the tables of bact.py: does the natural difference in density between the stretches of one film go away? Neighbours counted as seen in the images or between images detected apart (then c=1 by construction). Fits for bact.py. Left = 1 - (change foretold by the own copy, brought to the neighbours of the really denser film) / (real change); 0 = exactly right, 1 = no use. The mixing is done in the data (fix_review/signed.py), one fit. Neighbours: within two gates, counted in the images as they are ('seen') or between images detected apart ('apart'); others for comparison. 95% intervals: blocks of time left out in turn (film x block for the same field, stretch x block for another field).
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
def axes(g): i=RAD.index(round(2*g,2)); M=len(RAD); return [("seen, 2 gates",lambda v:v[1+i]/v[0]),("seen, .6",lambda v:v[2]/v[0]),("seen, .4",lambda v:v[1]/v[0]),("seen, 1.0",lambda v:v[5]/v[0]),("seen, ring .8-2",lambda v:(v[6]-v[4])/v[0]),("apart (c=1)",lambda v:v[1+M+i]/v[0])]
NU=[(r["rep"],k,s) for r in REP for k in range(len(r["films"])) for s in ST]
def unit(ex,g,us,label):
    F=[]; Q=[]
    for n,J in enumerate(JOB):
        if J[0]!="time": continue
        for u in us:
            if (J[1],J[2])!=u[:2]: continue
            for side in(0,1):
                if J[4+side]==u[2]: F+=[(g,"AB"[side],n,b) for b in range(NB)]; Q+=[(g,("AA","BB")[side],n,b) for b in range(NB)]
    key=lambda q:(JOB[q[2]][1],JOB[q[2]][2],JOB[q[2]][4 if q[1][0]=="A" else 5],q[3]); K=dict(f=F,q=Q); groups=sorted({key(q) for q in F}); NG=len(groups); SG={k:np.array([groups.index(key(q)) for q in v]) for k,v in K.items()}
    sol=dict(zip(K,FF.Fits(ex).solve([(K[k],None) for k in K],SC.noise**2))); keep=lambda k,i: np.ones(len(K[k]),bool) if i==0 else SG[k]!=i-1
    err=lambda v: TT.ppf(.975,NG-1)*np.sqrt((NG-1)/NG*((v[1:]-v[1:].mean(0))**2).sum(0)); raw=np.array([FF.read(sol["f"][0] if i==0 else FF.drop(sol["f"],~keep("f",i)),SC) for i in range(NG+1)]); out=dict(gate=g,label=label,units=us,raw=raw[0].tolist(),raw_err=err(raw).tolist(),zero={})
    Z={k:[np.sum([C[q] for q,m in zip(K[k],keep(k,i)) if m],0) for i in range(NG+1)] for k in K}; txt=""
    for ax,f in axes(g)[:1]+axes(g)[-1:]:
        W=[]
        for i in range(NG+1): s1,s2=Z["f"][i][0],Z["q"][i][0]; x1,x2=f(Z["f"][i]),f(Z["q"][i]); c=x1/(x2-x1); W.append((keep("f",i)*(1+c)/s1,keep("q",i)*(-c/s2)))
        s1,s2=Z["f"][0][0],Z["q"][0][0]; x1,x2=f(Z["f"][0]),f(Z["q"][0]); c=x1/(x2-x1)
        try: S=combine(ex,[(K["f"],(1+c)/s1),(K["q"],-c/s2)],SC.noise**2,sol["f"][0]); v=np.array([FF.read(S[0] if i==0 else leave(S,np.concatenate(z)),SC) for i,z in enumerate(W)])
        except Exception as x: print("   ",ax,"failed",repr(x)[:120],flush=True); continue
        out["zero"][ax]=dict(c=c,n1=x1,n2=x2,value=v[0].tolist(),err=err(v).tolist()); txt+="  | %s n %.3f c %.2f: %.2f±%.0f%% %.2f±%.0f%% %.3f±%.0f%%"%(ax,x1,c,np.exp(v[0][0]),100*err(v)[0],np.exp(v[0][1]),100*err(v)[1],np.exp(v[0][2]),100*err(v)[2])
    print("gate %.2f %-22s film %.2f±%.0f%% %.2f±%.0f%% %.3f±%.1f%%"%(g,label,np.exp(raw[0][0]),100*err(raw)[0],np.exp(raw[0][1]),100*err(raw)[1],np.exp(raw[0][2]),100*err(raw)[2])+txt+"  %.0f s"%(time.time()-t0),flush=True); rec.append(out)
with ProcessPoolExecutor(int(ME[3]),mp_context=FK) as ex:
    for g in GAT:
        for u in NU: unit(ex,g,[u],"rep%s film %d from %d"%u)
        for s in ST: unit(ex,g,[u for u in NU if u[2]==s],"all films from %d"%s)
        unit(ex,g,NU,"all")
json.dump(rec,open(ME[4],"w")); print("%.0f s"%(time.time()-t0))
