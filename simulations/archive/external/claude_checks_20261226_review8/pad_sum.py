"""Summary of pad100.csv. Claude, 2026-12-26."""
import csv,sys,numpy as np
F=float; R=[r for r in csv.DictReader(open(sys.argv[1] if len(sys.argv)>1 else "pad100.csv"))]; X=lambda v:100*(np.exp(np.minimum(np.abs(v),9))-1); g=lambda Q,k:np.array([F(r[k]) for r in Q])
def line(n,Q,ks=("rec","alone2","pad","two","two_own","three","threeN")):
    print("%-34s n %4d | "%(n,len(Q))+"  ".join("%s %.1f/%.0f"%(k,np.median(X(g(Q,k))),np.quantile(X(g(Q,k)),.9)) for k in ks)+" | bias cut to a quarter: two %.0f%% (own target %.0f%%), three %.0f%%, threeN %.0f%%"%tuple(100*np.mean(np.abs(a)<=.25*np.abs(b)) for a,b in((g(Q,"two"),g(Q,"rec")),(g(Q,"two_own"),g(Q,"pad")-g(Q,"alone2")),(g(Q,"three"),g(Q,"rec")),(g(Q,"threeN"),g(Q,"rec")))))
print(len({r["id"] for r in R}),"conditions; distance from the single-molecule value at the noise of the film as recorded, median/90th percentile in %; two_own: distance from the single-molecule value at the padded noise")
S=[r for r in R if abs(F(r["rec"]))>F(r["rec_e"])]
for n,Q in (("all readings",R),("film resolvably off",S)):
    line(n,Q)
    for k in("koff","kon","D","F"): line("   "+k,[r for r in Q if r["reading"]==k])
b=np.array([F(r["kept"]) for r in S]); q=np.quantile(b,[0,1/3,2/3,1])
for a,z in zip(q[:-1],q[1:]): line("spots kept %.0f–%.0f%%"%(100*a,100*z),[r for r in S if a<=F(r["kept"])<=z])
for a,z in((0,.5),(.5,.7),(.7,.85),(.85,1.01)): 
    Q=[r for r in S if a<=F(r["gain"])<z] if "gain" in S[0] else []
    if Q: line("gain %.0f–%.0f%%"%(100*a,100*z),Q)
for a,z in((0,1.2),(1.2,2),(2,4),(4,99)):
    Q=[r for r in S if a<=F(r["c"])<z]
    if Q: line("c %.1f–%.1f"%(a,z),Q)
