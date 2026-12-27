"""Chance of each verdict in exam 4, from the rehearsal on three films: (i) a perfect method (left exactly 0) with the errors expected for six films; (ii) the method as rehearsed, with the rehearsal's own error and a film-to-film scatter tau carried along. Usage: power_exam4.py match.json zero.json. Claude, 2026-12-26."""
import sys,json,numpy as np
from scipy.stats import t as T
R=json.load(open(sys.argv[1])); Z=json.load(open(sys.argv[2])); g=np.random.default_rng(9264); N=200000; F=.5
def cov(reps): r=np.asarray(reps); n=len(r); return (n-1)/n*(r-r.mean(0)).T@(r-r.mean(0))
def sim(m,S,tau,carry): L=np.linalg.cholesky(S+1e-12*np.eye(len(m))); mu=m+(g.standard_normal((N,len(m)))@L.T+tau*np.sqrt(1/3+1/6)*g.standard_normal((N,len(m))) if carry else 0); return mu+g.standard_normal((N,len(m)))@L.T*np.sqrt(F),T.ppf(.975,71)*np.sqrt(np.diag(S)*F)
def cell(what,kind): X=[[r for r in R if r["what"]==what and r["kind"]==kind and r["gate"]==G and r.get("axis")=="apart, .4" and r["label"]==""][0] for G in(.35,.40)]; return np.concatenate([x["value"][:2] for x in X]),cov(np.concatenate([np.asarray(x["reps"])[:,:2] for x in X],1))
for kind,q in(("time","question 1a"),("field","question 1b")):
    m,S=cell("copy",kind); c,Sc=cell("control",kind); e,h=sim(0*m,S,0,False); print(q,"half-width expected",np.round(h,3),"| perfect method within the lines %.3f"%(np.abs(e)+h<.25).all(1).mean(),end="  ")
    for tau in(0,.05,.10): e,h=sim(m,S,tau,True); k,hk=sim(c,Sc,tau,True); a=(np.abs(e)+h<.25).all(1); b=(k-hk>.25).all(1); print("| as rehearsed, tau %.2f: lines %.3f control %.3f both %.3f"%(tau,a.mean(),b.mean(),(a&b).mean()),end="  ")
    print()
X=[[r for r in Z if r["kind"]=="time" and r["gate"]==G and r["axis"]=="seen, 2 gates"][0] for G in(.35,.40)]; m=np.concatenate([x["share"][:2] for x in X]); e=np.concatenate([x["share_err"][:2] for x in X])/1.99; h=1.99*e*np.sqrt(F)
print("question 2 half-width expected",np.round(h,3),"| perfect %.3f"%(np.abs(g.standard_normal((N,1))*e*np.sqrt(F))+h<.25).all(1).mean(),"| as rehearsed, tau .05: %.3f"%(np.abs(m+g.standard_normal((N,1))*np.sqrt(e**2*(1+F)+.05**2*.5))+h<.25).all(1).mean())
h=.32*np.sqrt(9/18)*2.12/2.36; s=.32/2.36; print("question 3 half-width expected %.2f | perfect %.3f | as rehearsed %.3f"%(h,(np.abs(g.standard_normal(N)*s*np.sqrt(F))+h<.5).mean(),(np.abs(g.standard_normal(N)*s*np.sqrt(1+F))+h<.5).mean()))
