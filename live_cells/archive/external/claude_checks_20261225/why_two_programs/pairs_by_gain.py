"""Second program, exam 4, its own finished fits (sp10f_v2_fast/its_own): pair by pair, what really adding a film does and what the film's own copy foretells, against how many more spots are seen with the copy (the smaller of the two films). Looked at after the exam. Claude, 2026-12-26 17:28."""
import json,math,os,glob,numpy as np
H=os.path.dirname(os.path.abspath(__file__))+"/../"; G={}
for f in glob.glob(H+"sp10f_v2_fast/exam/out/blocks_exam_8_*.npz"):
    k=os.path.basename(f)[14:-4]
    if "-" in k: continue
    c=np.load(f)["counts"].sum(0).astype(float); G[k]=100*(c[2,0]/c[0,0]-1)
R=json.load(open(H+"sp10f_v2_fast/its_own/hmm_v2/out/exam_8.json"))["rows"]; P=lambda v:100*(math.exp(v)-1)
for q in("Q1_same","Q1_cross"):
    for g in(.35,.40):
        L=[]
        for k in sorted({r["group"] for r in R if r["question"]==q and "-" in r["group"]}):
            x={r["readout"]:r for r in R if r["question"]==q and r["group"]==k and r["gate_um"]==g and r["method"]=="image"}; L.append((min(G[s] for s in k.split("-")),k,*[P(x[z][w]) for z in("off","on") for w in("denominator","numerator")]))
        print("%s gate %.2f"%(q,g)); L.sort()
        for m,k,a,b,c,d in L: print("   %-14s with the copy +%2.0f%% | koff really %+5.1f%% foretold %+5.1f%% | kon really %+5.1f%% foretold %+5.1f%%"%(k,m,a,b,c,d))
        for nm,s in(("up to 55%",[l for l in L if l[0]<=55]),("55-68%",[l for l in L if 55<l[0]<=68]),("over 68%",[l for l in L if l[0]>68])):
            if s: v=np.mean([l[2:] for l in s],0); print("   == %-9s %2d pairs, mean: koff really %+.1f%% foretold %+.1f%% | kon really %+.1f%% foretold %+.1f%%"%(nm,len(s),*v))
