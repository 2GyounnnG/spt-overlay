"""Figure 4: ten live cells, membrane proteins, films of two cells really added. a, b, part of the added bias left with the final procedure, two programs; open amber, the procedure in force at tests 1 and 2; grey, control (the copy's spots laid on, images not merged). c, test 3, pair by pair. Data: fix_review/signed_*.txt, exam3/main/result.json, work/sp10f/line_in_data, work/sp10f/exam3, sp10f_copy/RATES_2.csv. Claude, 2026-12-26."""
import re,csv,json,numpy as np
from itertools import combinations
from matplotlib.lines import Line2D
from style import *
snapshot = load_data("figure_4.json")
V = {tuple(row[:4]): tuple(row[4:]) for row in snapshot["pooled"]}
J = snapshot["pairs_first"]
S3 = snapshot["pairs_second"]
S3["kon"] = S3["koff"]
RD = ("koff", "kon", "D", "F")

def me(g, p, w, r):
    result = next(x for x in J["results"] if x["gate"] == g and x["pairs"] == p and x["what"] == w)
    index = RD.index(r)
    return result["value"][index], result["err"][index]

def sp(r, g, group, method):
    name = {"D": "D", "koff": "k_off", "kon": "k_on"}[r]
    return next(x for x in S3[r] if x["group"] == group and abs(x["gate_um"] - g) < 1e-6
                and x["readout"] == name and x["method"] == method and x["algorithm"] == "new")

fig=plt.figure(figsize=(7.2,3.55)); P=(("CD86","test 1, 3 cells"),("CTLA4","test 2, 3 cells"),("CTLA4-dHT7","test 3, 4 cells"))
for n,(r,t) in enumerate((("D","Diffusion"),("koff","Unbinding rate"))):
    letter(fig,(.005,.405)[n],.925,"ab"[n]); a=fig.add_axes([(.185,.425)[n],.245,.225,.665]); a.axvspan(-.25,.25,color=BAND,zorder=0,lw=0); a.axvline(0,color="k",lw=.6); a.axvline(1,color="#9A9A9A",lw=.6,ls=":"); y=0; tk=[]; tl=[]
    for c,note in P:
        for g in("0.42","0.50"):
            for nm,dy,k in(("ctl",0,dict(fmt="s",ms=3.4,mfc="w",color=GREY)),("old",-.24,dict(fmt="o",ms=3.8,mfc="w",color=OLD)),("new",0,dict(fmt="o",ms=4.2,color=ZERO)),("second",.24,dict(fmt="D",ms=3.2,color=SECOND))):
                if (c,g,r,nm) in V: v,l,h=V[c,g,r,nm]; a.errorbar(v,y+dy,xerr=[[v-l],[h-v]],lw=.9,mew=1,**k); print("%-11s %s %-4s %-6s %+.3f (%+.3f to %+.3f)"%(c,g,r,nm,v,l,h))
            tk.append(y); tl.append("%s µm"%g); y+=1
        if n==0: a.text(-.40,(y-1.5),"%s\n%s"%(c,note),transform=a.get_yaxis_transform(),fontsize=7.5,va="center",ha="right",linespacing=1.2)
        y+=.55
    a.set_yticks(tk); a.set_yticklabels(tl if n==0 else []); a.set_ylim(y-1.0,-.6); a.set_xlim(-.35,1.08); a.set_xticks([-.25,0,.25,.5,.75,1]); a.set_xticklabels(["−¼","0","¼","½","¾","1"]); a.set_xlabel("Share of the added bias left"); a.set_title(t)
h=[Line2D([],[],marker="o",ls="",ms=4.2,color=ZERO,label="extrapolate, then fit: first program"),Line2D([],[],marker="D",ls="",ms=3.2,color=SECOND,label="extrapolate, then fit: second program"),Line2D([],[],marker="o",ls="",ms=3.8,mfc="w",mew=1,color=OLD,label="fit, then extrapolate (first program)"),Line2D([],[],marker="s",ls="",ms=3.4,mfc="w",mew=1,color=GREY,label="control: images not added (first program)")]; fig.legend(handles=h,loc="lower left",ncol=2,bbox_to_anchor=(.13,-.015),handletextpad=.2,columnspacing=1.4,labelspacing=.35)
# c, in absolute terms: what the second movie adds against what is left of it
letter(fig,.675,.925,"c"); b=fig.add_axes([.760,.245,.233,.665]); xx=np.array([0,5.]); b.fill_between(xx,-.25*xx,.25*xx,color=BAND,zorder=0,lw=0); b.axhline(0,color="k",lw=.6); b.plot(xx,xx,color="#9A9A9A",lw=.6,ls=":"); b.text(1.62,1.72,"nothing removed",fontsize=7,color="#555555",rotation=57,rotation_mode="anchor",va="bottom",ha="center"); PR=sorted({x["pairs"] for x in J["results"]}-{"all"}); ALL=["+".join(q) for q in combinations(J["cells"],2)]; NAME={p:(ALL[int(p)] if p.isdigit() else p) for p in PR}; ab=[]
for g,m in((.42,"o"),(.50,"s")):
    for p in PR: u,_=me(g,p,"raw","D"); v,e=me(g,p,"left","D"); s="G1" in NAME[p]; x_=100*(np.exp(u)-1); y_=v*x_; b.errorbar(x_,y_,yerr=e*x_,fmt=m,ms=3.8,color=ZERO,mfc="w" if s else ZERO,mew=1,lw=.8,zorder=4); ab.append(abs(y_)); print("pair",NAME[p],g,"bias %.2f%% left %+.2f ± %.2f, that is %+.2f ± %.2f %% of D"%(x_,v,e,y_,e*x_))
    for grp in sorted({x["group"] for x in S3["D"] if x["group"].startswith("G") and not x["group"].endswith("_all")}):
        x=sp("D",g,grp,"image"); x_=100*(np.exp(x["delta_before"])-1); y_=x["residual_ratio"]*x_; b.plot(x_+.06,y_,"D",ms=2.7,color=SECOND,mfc="w" if "G1" in grp else SECOND,mew=.8,zorder=5); ab.append(abs(y_)); print("   second",grp,g,"%.2f"%x["residual_ratio"],"bias %.2f%%, left %+.2f %% of D"%(x_,y_))
print("largest left, %% of D: %.2f; median %.2f"%(max(ab),np.median(ab)))
b.set_xlabel("Diffusion: bias added (%)"); b.set_ylabel("Bias left (%)",labelpad=1); b.set_title("Test 3, pair by pair"); b.set_ylim(-1.6,2.6); b.set_yticks([-1,0,1,2]); b.set_yticklabels(["−1","0","1","2"]); b.set_xlim(0,5); b.text(.03,.03,"open: pairs with\nthe sparsest cell",transform=b.transAxes,fontsize=7,ha="left",va="bottom")
save(fig,"fig4")
