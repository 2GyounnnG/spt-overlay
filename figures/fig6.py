"""Figure 6: where taking to zero stops working. x, how many more spots are seen once the film's own copy is laid on it. a, made-up bacteria with known truth, both programs. b, 24 stretches of eight real films, the two programs against each other. c, second program, pair by pair, foretold minus really. All looked at after test 4. Claude, 2026-12-26."""
import re; from style import *; from jm import *; from matplotlib.lines import Line2D
fig=plt.figure(figsize=(7.2,2.95)); g=.40
# a: gains, two_programs_truth/lost_*.txt; readings, truth.txt (second) and mine/nat.txt (first); other made-up bacteria, crowd/*.txt and crowd/README.md
snapshot = load_data("figure_6.json")
gain, sec, mine, oth = (snapshot[key] for key in ("gain", "sec", "mine", "oth"))
print("gains", gain, "second", sec, "first", mine, "others", [(round(x), k, b) for x, k, b in oth])
letter(fig,.005,.90,"a"); a=fig.add_axes([.085,.30,.255,.575]); a.axhspan(-20,20,color=BAND,zorder=0,lw=0); a.axhline(0,color="k",lw=.6)
for xs,ys,c,m,s in((gain["first"],mine,ZERO,"o",4.6),([x for x,_,_ in oth],[(k,b) for _,k,b in oth],ZERO,"^",4.6),(gain["second"],sec,SECOND,"D",4.0)):
    a.plot(xs,[y[0] for y in ys],m,ms=s,color=c,zorder=3); a.plot(xs,[y[1] for y in ys],m,ms=s,mfc="w",mec=c,mew=1.1,zorder=3)
    if m!="^": a.plot(xs,[y[0] for y in ys],color=c,lw=.8,alpha=.5); a.plot(xs,[y[1] for y in ys],color=c,lw=.8,alpha=.5,ls="--")
a.set_xlim(38,82); a.set_ylim(-62,36); a.set_yticks([-60,-40,-20,0,20]); a.set_yticklabels(["−60","−40","−20","0","20"]); a.set_ylabel("Extrapolated to zero,\ndeviation (%)",labelpad=1); a.set_title("Simulated bacteria")
# b
letter(fig,.36,.90,"b"); b=fig.add_axes([.435,.30,.205,.575]); b.axhline(1,color="k",lw=.6)
for gg,m in((.35,"s"),(.40,"o")): x=[G[k] for k in K]; y=[S[k,gg]["zero"][1]/M[k,gg]["zero"][0] for k in K]; b.plot(x,y,m,ms=3.8,mfc=ZERO if m=="o" else "w",mec=ZERO,mew=1,label="%.2f µm"%gg); hi=[i for i,k in enumerate(K) if G[k]>50.5]; lo=[i for i in range(len(K)) if i not in hi]; print("gate",gg,len(K),"stretches; ratio at zero, gain above half: %.2f (n=%d), others %.2f (n=%d)"%(np.exp(np.mean(np.log([y[i] for i in hi]))),len(hi),np.exp(np.mean(np.log([y[i] for i in lo]))),len(lo)))
b.set_yscale("log"); b.set_ylim(.08,2); b.set_yticks([.1,.2,.5,1,2]); b.set_yticklabels(["0.1","0.2","0.5","1","2"]); b.minorticks_off(); b.set_xlim(25,90); b.set_xticks([30,50,70,90]); b.set_ylabel("Second ÷ first program,\nunbinding at zero",labelpad=1); b.set_title("Live cells, single stretches"); b.legend(loc="lower right",handletextpad=.1,labelspacing=.3); b.set_xlabel("Spots gained when the copy is added (%)")
# c
letter(fig,.665,.90,"c"); c=fig.add_axes([.745,.30,.245,.575]); c.axhline(0,color="k",lw=.6)
for q,col,mk,l in(("Q1_same",GREY,"s","same field"),("Q1_cross",FILM,"o","another field")):
    xs=[];ys=[]
    for k in sorted({r["group"] for r in EX if r["question"]==q and "-" in r["group"]}):
        for r,f in(("off",True),("on",False)):
            x=next(x for x in EX if x["question"]==q and x["group"]==k and x["gate_um"]==g and x["readout"]==r and x["method"]=="image"); v=x["raw_difference"]; fo=v*(1-x["remaining"]); u=min(G[s] for s in k.split("-")); c.plot(u,P(fo)-P(v),mk,ms=3.8,mfc=col if f else "w",mec=col,mew=1,zorder=3 if q=="Q1_cross" else 2); xs.append(u); ys.append(P(fo)-P(v))
    print(q,"foretold minus really, points: gain up to 55 %.1f, 55-68 %.1f, over 68 %.1f"%tuple(np.mean([y for x,y in zip(xs,ys) if a_<x<=b_]) for a_,b_ in((0,55),(55,68),(68,100))))
c.set_xlim(25,90); c.set_xticks([30,50,70,90]); c.set_ylim(-9,14); c.set_yticks([-5,0,5,10]); c.set_yticklabels(["−5","0","5","10"]); c.set_ylabel("Predicted minus measured\nrise (% points)",labelpad=1); c.set_title("Live cells, second program")
h=[Line2D([],[],marker="o",ls="",ms=4.4,color=ZERO,label="first program"),Line2D([],[],marker="^",ls="",ms=4.4,color=ZERO,label="first, other sets"),Line2D([],[],marker="D",ls="",ms=3.8,color=SECOND,label="second program"),Line2D([],[],marker="o",ls="",ms=4,color=FILM,label="another field added"),Line2D([],[],marker="s",ls="",ms=3.8,color=GREY,label="same field added"),Line2D([],[],marker="o",ls="",ms=4,mfc="w",mec="k",mew=1,label="open in a, c: binding rate")]
fig.legend(handles=h,loc="lower center",ncol=6,bbox_to_anchor=(.5,-.02),handletextpad=.1,columnspacing=.9); save(fig,"fig6")
