"""Both programs, film-stretch by film-stretch (3 opened films, 5 exam films): as read and at zero neighbours, against c, the share the own copy failed to add. Looked at after the exam. Claude, 2026-12-26."""
import json,math,os
H=os.path.dirname(os.path.abspath(__file__))+"/../"; E=math.exp; LET={"1":"CFI","2":"IL","3":"CFI"}; ST=(0,7000,14000)
def num(x): return float(x)
S={}
for f in("sp10f_v2_fast/reh/out/rehearsal_8_fast_fits.json","sp10f_v2_fast/exam/out/exam_8_fast_fits.json"):
    for u in json.load(open(H+f)):
        if u["kind"]!="natural": continue
        x=u["fits"][0]; k=u["label"]; S[k,u["gate_um"]]=dict(n=x["x"],c=x.get("c",float("nan")),raw=[E(v) for v in x["raw"][0]],zero=[E(v) for v in x["corrected"]] if "corrected" in x else None)
M={}
for f,reps in(("bact/nat.json",("1",)),("exam4/main/nat.json",("2","3"))):
    R=json.load(open(H+f)); R=R if isinstance(R,list) else R["rec"]
    for r in R:
        if len(r["units"])!=1: continue
        rep,k,s=r["units"][0]; z=r["zero"].get("seen, 2 gates")
        if z: M["%s_%ss%d"%(rep,LET[str(rep)][k],ST.index(s)),r["gate"]]=dict(c=z["c"],n=r["zero"]["apart (c=1)"]["n1"] if "apart (c=1)" in r["zero"] else float("nan"),raw=[E(v) for v in r["raw"]],zero=[E(v) for v in z["value"]])
K=sorted({k for k,g in S if (k,g) in M}); sd=lambda v:(sum((x-sum(v)/len(v))**2 for x in v)/(len(v)-1))**.5
for g in(.35,.40):
    print("\ngate %.2f  stretch | second program: neighbours, c, koff read -> zero, kon read -> zero | mine: neighbours, c, koff, kon"%g)
    for k in K:
        a,b=S[k,g],M[k,g]; print("  %-7s| %.2f %.1f  %5.2f -> %5.2f  %5.2f -> %5.2f %s| %.2f %.1f  %5.2f -> %5.2f  %5.2f -> %5.2f"%(k,a["n"],a["c"],a["raw"][1],a["zero"][1],a["raw"][2],a["zero"][2],"  " if a["c"]<=2 else "x ",b["n"],b["c"],b["raw"][0],b["zero"][0],b["raw"][1],b["zero"][1]))
    for nm,sel in(("all",lambda k:True),("c of the second program up to 2",lambda k:S[k,g]["c"]<=2),("over 2",lambda k:S[k,g]["c"]>2)):
        q=[k for k in K if sel(k)]
        if len(q)<3: continue
        f=lambda D,w,i:[math.log(max(D[k,g][w][i],1e-3)) for k in q]; line="  %s, %d stretches: "%(nm,len(q))
        for t,D,i in(("second koff",S,1),("mine koff",M,0)):
            r,z=f(D,"raw",i),f(D,"zero",i); line+="%s read %.1f-%.1f sd %.2f, zero %.1f-%.1f mean %.2f sd %.2f | "%(t,E(min(r)),E(max(r)),sd(r),E(min(z)),E(max(z)),E(sum(z)/len(z)),sd(z))
        d=[x-y for x,y in zip(f(S,"zero",1),f(M,"zero",0))]; line+="second over mine at zero: mean %+.0f%% sd %.2f"%(100*(E(sum(d)/len(d))-1),sd(d)); print(line)
