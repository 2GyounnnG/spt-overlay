'Exam 4: the verdict of one program, straight from the lines written in docs/RULES_\u7b2c\u56db\u573a\u8003\u8bd5_\u5bc6\u7ec6\u83cc_20261226.md. Usage: verdict4.py check.json match.json zero.json nat.json [out.json]. Claude, 2026-12-26.'
import sys,json,os,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/../bact"); from scipy.stats import t as T
C,M,Z,N=[json.load(open(x)) for x in sys.argv[1:5]]; G=(.35,.40); RD=((0,"koff"),(1,"kon")); out={}
def say(q,a,b,c,bad): v='pass' if a and b and c else ('fail' if a and b and bad else 'undecided'); out[q]=dict(verdict=v,a=bool(a),b=bool(b),c=bool(c),outside=bool(bad)); print('== %s: \u7532 %s \u4e59 %s \u4e19 %s -> %s'%(q,*("yes" if x else "NO" for x in(a,b,c)),v)); return v
noise={k:v["largest"]<=.01 for k,v in C.items()}; print("noise, largest difference between kinds of image: "+"  ".join("%s %.2f%%±%.2f %s"%(k,100*v["largest"],100*v["largest_err"],"ok" if noise[k] else "TOO MUCH") for k,v in C.items()))
one=lambda L,**k:[r for r in L if r.get("label","")=="" and all(r.get(a)==b for a,b in k.items())]
for q,kind in(('\u7b2c\u4e00\u95ee\u7532\uff0c\u540c\u4e00\u89c6\u91ce\u518d\u52a0\u4e00\u6bb5',"time"),('\u7b2c\u4e00\u95ee\u4e59\uff0c\u53e6\u53e0\u4e00\u4e2a\u89c6\u91ce',"field")):
    a=b=c=True; bad=False
    for g in G:
        gap=one(M,kind=kind,gate=g,what="gap")[0]; own=one(M,kind=kind,gate=g,what="copy",axis="apart, .4")[0]; con=one(M,kind=kind,gate=g,what="control",axis="apart, .4")[0]
        for j,n in RD:
            v,e=gap["value"][j],gap["err"][j]; m,em=own["value"][j],own["err"][j]; k,ek=con["value"][j],con["err"][j]; a&=v-e>0; b&=k-ek>.25; c&=abs(m)+em<.25; bad|=abs(m)-em>.25
            print("  %s gate %.2f %-4s really changed %+.1f%% [%.1f, %.1f]  left %+.3f [%+.3f, %+.3f]  control %+.3f [%+.3f, %+.3f]"%(kind,g,n,100*(np.exp(v)-1),100*(np.exp(v-e)-1),100*(np.exp(v+e)-1),m,m-em,m+em,k,k-ek,k+ek))
    say(q,a and noise[kind],b,c,bad)
a=b=c=True; bad=False
for g in G:
    r=one(Z,kind="time",gate=g,axis="seen, 2 gates")[0]; w=one(Z,kind="time",gate=g,axis="apart (c=1)")[0]
    for j,n in RD:
        v,e=r["raw"][1][j]-r["raw"][0][j],r["gap_err"][j]; m,em=r["share"][j],r["share_err"][j]; k,ek=w["share"][j],w["share_err"][j]; a&=v-e>0; b&=k-ek>.25; c&=abs(m)+em<.25; bad|=abs(m)-em>.25
        print("  zero gate %.2f %-4s read %.2f and %.2f, at zero %.2f and %.2f: apart by %+.1f%% (±%.1f); share %+.3f [%+.3f, %+.3f]  wrong count: %.2f and %.2f, share %+.3f [%+.3f, %+.3f]"%(g,n,*np.exp([r["raw"][0][j],r["raw"][1][j],r["zero"][0][j],r["zero"][1][j]]),100*r["diff"][j],100*r["diff_err"][j],m,m-em,m+em,*np.exp([w["zero"][0][j],w["zero"][1][j]]),k,k-ek,k+ek))
say('\u7b2c\u4e8c\u95ee\uff0c\u4e24\u79cd\u5bc6\u5ea6\u63a8\u5230\u96f6',a and noise["time"],b,c,bad)
def fit(x,y,w): W=w/w.sum(); mx,my=(W*x).sum(),(W*y).sum(); sx=(W*(x-mx)**2).sum(); s=(W*(x-mx)*(y-my)).sum()/sx; r=y-my-s*(x-mx); n=len(x); return s,np.sqrt((W*r*r).sum()*n/(n-2)/(n*sx))
a=c=True; bad=False
for g in G:
    U=[r for r in N if r["gate"]==g and len(r["units"])==1]; x=np.array([u["zero"]["apart (c=1)"]["n1"] for u in U]); t=T.ppf(.975,len(U)-2)
    for j,n in RD:
        raw=np.array([u["raw"][j] for u in U]); z=np.array([u["zero"]["seen, 2 gates"]["value"][j] for u in U]); e=np.array([u["zero"]["seen, 2 gates"]["err"][j] for u in U])/2.2; w=1/(e**2+.01); s0,e0=fit(x,raw,w); s1,e1=fit(x,z,w); m,em=s1/s0,t*e1/abs(s0)
        if n=="koff": a&=s0-t*e0>0; c&=abs(m)+em<.5; bad|=abs(m)-em>.5
        print("  natural gate %.2f %-4s %d film-stretches, neighbours %.2f-%.2f: slope as read %.2f±%.2f, at zero %+.2f±%.2f, left %+.2f [%+.2f, %+.2f]; highest/lowest %.2f -> %.2f; sd %.2f -> %.2f%s"%(g,n,len(U),x.min(),x.max(),s0,t*e0,s1,t*e1,m,m-em,m+em,np.exp(np.ptp(raw)),np.exp(np.ptp(z)),raw.std(ddof=1),z.std(ddof=1),"" if n=="koff" else "  (report only)"))
say('\u7b2c\u4e09\u95ee\uff0c\u5929\u751f\u7684\u7a00\u5bc6\uff0c\u89e3\u79bb',a,True,c,bad)
if len(sys.argv)>5: json.dump(out,open(sys.argv[5],"w"),ensure_ascii=False,indent=1)
