"""Figure 1: what goes wrong and what we do. a, cartoon. b, real film (PBP1b in live E. coli, Zenodo 7548793, CC BY 4.0), its own copy a third of the film later, and the sum. c, step lengths, one made-up condition (A084 of the 150, run again from its seeds). d, the same condition, unbinding rate against neighbours. Claude, 2026-12-26."""
import numpy as np
from matplotlib.patches import Circle,FancyArrowPatch,Ellipse
from style import *
fig=plt.figure(figsize=(7.2,5.55))
# a
letter(fig,.005,.955,"a"); a=fig.add_axes([.005,.575,.435,.375]); a.set_xlim(0,4.5); a.set_ylim(0,2.99); a.set_aspect("equal"); a.axis("off"); A,B="#D55E00","#0072B2"
def dot(x,y,c,new=False,r=.12): a.add_patch(Circle((x,y),r,fc="w" if new else c,ec=c,lw=1.3,zorder=5))
def arrow(p,q,c,ls="-",lw=1.3): a.add_patch(FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=8,color=c,lw=lw,ls=ls,shrinkA=5.5,shrinkB=5.5,zorder=4))
R=.80; xa,xb,yy=1.02,2.98,1.62
for x,t,u in((xa,"alone","the link can\nonly be right"),(xb+.25,"a neighbour within reach","the link jumps to\nanother molecule")): a.text(x,2.93,t,fontsize=8.5,ha="center",va="top"); a.text(x,.70,u,ha="center",va="top",fontsize=7.5,linespacing=1.15)
a.add_patch(Circle((xa,yy),R,fc="#F4F4F4",ec=GREY,lw=.8,ls="--")); a.plot([xa,xa-R*.7071],[yy,yy-R*.7071],color=GREY,lw=.8); a.text(xa-.42,yy-.20,"linking\ndistance",fontsize=6.8,color="#555555",ha="center",va="center",rotation=45); dot(xa,yy,A); dot(xa+.33,yy+.32,A,True); arrow((xa,yy),(xa+.33,yy+.32),A)
a.add_patch(Circle((xb,yy),R,fc="#F4F4F4",ec=GREY,lw=.8,ls="--")); dot(xb,yy,A); a.text(xb-.28,yy+.30,"×",fontsize=11,color=A,ha="center",va="center",fontweight="bold"); a.text(xb-.16,yy+.31,"missed",fontsize=7,color="#444444",ha="left",va="center"); dot(xb+1.02,yy-.18,B); dot(xb+.56,yy-.32,B,True); arrow((xb+1.02,yy-.18),(xb+.56,yy-.32),B,ls=(0,(2,1.5)),lw=1.); arrow((xb,yy),(xb+.56,yy-.32),"#111111",lw=1.8)
dot(.35,.10,"#555555",r=.09); a.text(.50,.10,"frame t",fontsize=7.5,va="center"); dot(1.40,.10,"#555555",True,r=.09); a.text(1.55,.10,"frame t + 1",fontsize=7.5,va="center"); a.plot([2.72,3.02],[.10,.10],color="#111111",lw=1.8); a.text(3.10,.10,"incorrect link",fontsize=7.5,va="center")
# b: rendered, annotated crops from the published Figure 1 illustration.
# The PNGs contain no raw frames or unrendered detections.
letter(fig,.455,.955,"b")
X=[.480,.660,.840]
w=.152
H_=w*7.2/5.55
Y0=.640
description = load_data("figure_1_clip.json")
labels = ("movie", "same movie, one third\nof its length later", "sum, same noise\nin all three")
for k, (label, count) in enumerate(zip(labels, description["spots"])):
    ax = fig.add_axes([X[k], Y0, w, H_])
    ax.imshow(plt.imread(DATA / f"figure_1_panel_{k+1}.png"))
    ax.set_axis_off()
    ax.text(0, 1.03, label, transform=ax.transAxes, fontsize=7.5, va="bottom", linespacing=1.15)
    ax.text(.5, -.04, f"{count} spots", transform=ax.transAxes,
            ha="center", va="top", fontsize=7.5)
    print(label.replace("\n", " "), count, "spots in the window")
for x_, s_ in ((.646, "+"), (.826, "=")):
    fig.text(x_, Y0+H_/2, s_, fontsize=13, ha="center", va="center")
# c
letter(fig,.005,.497,"c"); a=fig.add_axes([.075,.085,.375,.40]); J=load_data("figure_1_steps.json"); G=J["gates"]["0.400"]; e=1000*np.array(G["edges"]); h={k:np.array(v) for k,v in G["steps_per_100_spots"].items()}; N=J["neighbours_08_2um"]; c=N["base"]/(N["one"]-N["base"]); z=(1+c)*h["base"]-c*h["one"]; st=lambda y:np.r_[y,y[-1]]
a.axhline(0,color="k",lw=.6); a.step(e,st(h["one"]),where="post",color=FILM,lw=1.1,ls=(0,(4,1.5)),label="movie + its copy"); a.plot((e[:-1]+e[1:])/2,h["true"],"^",ms=3.2,color=TWO,label="twice the molecules"); a.step(e,st(h["base"]),where="post",color=FILM,lw=1.5,label="movie"); a.step(e,st(h["iso1"]),where="post",color="k",lw=2.2,alpha=.35,label="every molecule imaged alone"); a.step(e,st(z),where="post",color=ZERO,lw=1.1,label="extrapolated to zero neighbours")
a.set_xlim(150,400); a.set_ylim(-.012,.26); a.set_xlabel("Step length (nm)"); a.set_ylabel("Steps per 100 spots, 10-nm bins"); o,l=a.get_legend_handles_labels(); q=[2,0,1,4,3]; a.legend([o[i] for i in q],[l[i] for i in q],loc="upper right",handlelength=1.9,labelspacing=.3,bbox_to_anchor=(1.03,1.03)); print("c for A084 (ring)",c,"tail beyond 250 nm, per 100 spots: film %.3f copy %.3f true %.3f alone %.4f zero %.4f"%tuple(v[25:].sum() for v in(h["base"],h["one"],h["true"],h["iso1"],z)))
# d
letter(fig,.495,.497,"d"); a=fig.add_axes([.555,.085,.425,.40]); C=load_data("figure_1_curve.json"); Q=C["points"]; ex=np.exp; Y=lambda k:Q[k]["y"][0]; bar=lambda k:[[ex(Y(k))-ex(Y(k)-Q[k]["e"][0])],[ex(Y(k)+Q[k]["e"][0])-ex(Y(k))]]
xs=np.array([q[0] for q in C["curve"]]); ys=np.array([ex(q[1][0]) for q in C["curve"]]); n1,n2=Q["base"]["n"],Q["one"]["n"]; s=(Y("one")-Y("base"))/(n2-n1); u=np.linspace(0,n2,60)
a.plot(u,ex(Y("base")+s*(u-n1)),color=OLD,lw=1.3,ls="--",label="fit, then extrapolate"); a.plot(xs[xs<=n2+.02],ys[xs<=n2+.02],color=ZERO,lw=1.5,label="extrapolate the tracks, then fit")
a.errorbar(n1,ex(Y("base")),yerr=bar("base"),fmt="o",ms=5,color=FILM,lw=.9,zorder=6); a.errorbar(n2,ex(Y("one")),yerr=bar("one"),fmt="s",ms=6.5,color=FILM,mfc="w",mew=1.2,lw=.9,zorder=5); a.errorbar(Q["true"]["n"],ex(Y("true")),yerr=bar("true"),fmt="^",ms=3.6,color=TWO,lw=.8,zorder=7); a.plot(0,ex(Y("iso1")),"*",ms=11,color="k",zorder=6,clip_on=False)
a.annotate("movie, %.1f"%ex(Y("base")),(n1,ex(Y("base"))),(-3,9),textcoords="offset points",fontsize=7.5,ha="center"); a.annotate("movie + its copy;\ntriangle, twice the molecules",(n2,ex(Y("one"))),(-4,-12),textcoords="offset points",fontsize=7.5,ha="right",va="top"); a.annotate("imaged alone, %.1f"%ex(Y("iso1")),(0,ex(Y("iso1"))),(6,-14),textcoords="offset points",fontsize=7.5,va="top"); a.annotate("%.1f"%ex(Y("base")-s*n1),(0,ex(Y("base")-s*n1)),(5,4),textcoords="offset points",fontsize=7.5,color="#9A6F00")
a.annotate("extrapolated, %.1f"%ex(C["zero"]["y"][0]),(.12,ex(np.interp(.12,xs,np.log(ys)))),(6,-1),textcoords="offset points",fontsize=7.5,color=ZERO,va="top"); a.set_xlim(-.05,2.0); a.set_ylim(0,15); a.set_xticks([0,.5,1,1.5,2]); a.set_xlabel("Neighbours per spot (0.8–2 µm)"); a.set_ylabel("Estimated unbinding rate (per s)"); a.legend(loc="lower left",bbox_to_anchor=(.28,-.01),handlelength=2.2,labelspacing=.3); print("zero",ex(C["zero"]["y"][0]),"line in the readings",ex(Y("base")-s*n1),"alone",ex(Y("iso1")))
save(fig,"fig1")
