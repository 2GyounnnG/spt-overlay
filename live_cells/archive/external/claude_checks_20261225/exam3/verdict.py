"""Third exam: the verdict worked out once more from the numbers of both programs, by the letter of section 3 of the rules. Written before the films were opened. usage: verdict.py my_result.json DIFFUSION.json [RATES.json] [prefix, G or F]. Claude, 2026-12-26."""
import json,sys
mine=json.load(open(sys.argv[1])); D=json.load(open(sys.argv[2])); R=json.load(open(sys.argv[3])) if len(sys.argv)>3 and sys.argv[3]!="-" else []; pre=sys.argv[4] if len(sys.argv)>4 else "G"; GATES=(.42,.50); LINE=.25; RD=("koff","kon","D","F")
def one(raw,wrong,left,pairs,need4): # raw, wrong, left: (low, high) at the two gates; pairs: point estimates
    a=all(x[0]>0 for x in raw); b=all(x is not None and x[0]>LINE for x in wrong); c=all(x is not None and x[0]>=-LINE and x[1]<=LINE for x in left); d=(not need4) or all(p is not None and abs(p)<=LINE for p in pairs)
    out=any(x is not None and (x[0]>LINE or x[1]<-LINE) for x in left); return dict(a=a,b=b,c=c,d=d if need4 else '\u53ea\u62a5\u6570'),('pass' if a and b and c and d else 'fail' if a and b and out else 'undecided')
def me(r):
    k=RD.index(r); g=lambda gate,pairs,what: next((x["value"][k],x["err"][k]) for x in mine["results"] if x["gate"]==gate and x["pairs"]==pairs and x["what"]==what)
    iv=lambda what: [(v-e,v+e) for v,e in(g(q,"all",what) for q in GATES)]; P=sorted({x["pairs"] for x in mine["results"]}-{"all"}); return iv("raw"),iv("wrong"),iv("left"),[g(q,p,"left")[0] for q in GATES for p in P],[g(q,"all","left") for q in GATES],P
def sp(r):
    rows=D if r=="D" else R; n=dict(D="D",koff="k_off")[r]; f=lambda grp,gate,meth: next((x for x in rows if x["group"]==grp and abs(x["gate_um"]-gate)<1e-6 and x["readout"]==n and x["method"]==meth and x["algorithm"]=="new"),None)
    if f(pre+"_all",.42,"image") is None: return None
    im=[f(pre+"_all",q,"image") for q in GATES]; pt=[f(pre+"_all",q,"points") for q in GATES]; P=sorted({x["group"] for x in rows if x["group"].startswith(pre) and not x["group"].endswith("_all")})
    return [x["delta_before_95ci"] for x in im],[x["fieller95"] for x in pt],[x["fieller95"] for x in im],[f(p,q,"image")["residual_ratio"] for q in GATES for p in P],[(x["residual_ratio"],) for x in im],P
f=lambda x: '\u6ca1\u6709\u6709\u9650\u533a\u95f4' if x is None else "%+.3f…%+.3f"%tuple(x)
for r,zh in(("D",'\u6269\u6563'),("koff",'\u89e3\u79bb')):
    V=[]
    for who,q in(("Claude",me(r)),("sp10f",sp(r))):
        if q is None: V.append('undecided'); print(zh,who,'\u6ca1\u6709\u6570 -> \u5224\u4e0d\u4e86'); continue
        raw,wrong,left,pp,pt,P=q; c,v=one(raw,wrong,left,pp,r=="D"); V.append(v)
        print(zh,who,'\u5bf9:',P); [print('   \u95f8 %.2f  \u6ca1\u63a8 %s  \u5269\u4f59 %+.3f \u533a\u95f4 %s  \u4e0d\u5408\u5e76 %s'%(g,f(raw[i]),pt[i][0],f(left[i]),f(wrong[i]))) for i,g in enumerate(GATES)]; print('   \u5404\u5bf9\u5269\u4f59'," ".join("%+.3f"%p for p in pp),"|",c,"->",v)
    print("==",zh,'\u8fd9\u4e00\u573a:','pass' if V==['pass']*2 else 'fail' if V==['fail']*2 else 'undecided',"\n")
