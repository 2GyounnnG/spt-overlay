"""Figure 3: how far the same step carries. a, three published programs used unchanged. b, error of the four readings against labelling density, same filming time. c-e, up to eight times the density. f, other motions and other linkers. All made-up films. Data: soft/, redo9/out/pbp.json, how_dense/S90?.csv, other_motion/M.csv, other_tracker/{T902,U902}.csv. Claude, 2026-12-26."""
import csv,json,glob,numpy as np
from matplotlib.ticker import NullLocator
from style import *
lab_=lambda x:("0.0" if abs(x)<.05 else "%+.1f"%x if abs(x)<9.95 else "%+.0f"%x).replace("-","−"); ex=np.exp; pc=lambda v:100*(ex(v)-1); fig=plt.figure(figsize=(7.2,7.35))
# a
letter(fig,.005,.968,"a"); a=fig.add_axes([.08,.735,.47,.215])
snapshot = load_data("figure_3.json")
S = snapshot["S"]
order=[("extrack","koff","ExTrack\nunbind."),("extrack","kon","ExTrack\nbinding"),("extrack","D","ExTrack\ndiffusion"),("saspt","D","saSPT\ndiffusion"),("spoton","D","Spot-On\ndiffusion"),("spoton2","D","Spot-On*\ndiffusion"),("spoton2","bound","Spot-On*\nbound")]; a.axhline(0,color="k",lw=.6); WAY=dict(extrack="line in the data",spoton2="signed")
for i,(sw,k,l) in enumerate(order):
    for w,c,m,mf,dx,lab in(("as it is",FILM,"o",FILM,-.17,"movie as it is"),(WAY.get(sw,"straight line"),ZERO,"o",ZERO,.17,"extrapolated to zero neighbours")):
        z=S[sw+"|"+w]; j=z["q"].index(k); v,e=z["off"][j],z["e"][j]; a.errorbar(i+dx,pc(v),yerr=[[pc(v)-pc(v-e)],[pc(v+e)-pc(v)]],fmt=m,ms=4.2,color=c,mfc=mf,lw=1,label=lab if i==0 else None); a.text(i+dx+(.05 if c==ZERO else -.0),pc(v)+(3.5 if c==ZERO else 7 if k in("koff","kon") else 4.5),lab_(pc(v)),fontsize=7,ha="center",va="bottom",color=c); print(sw,k,w,"%.1f ± %.1f"%(pc(v),100*e))
a.set_xticks(range(7)); a.set_xticklabels([o[2] for o in order],fontsize=7); a.set_xlim(-.55,6.6); a.set_ylim(-9,92); a.set_yticks([0,25,50,75]); a.set_ylabel("Deviation (%)"); a.legend(loc="upper right",handletextpad=.2,labelspacing=.3,bbox_to_anchor=(1.02,1.06)); a.set_title("Published programs")
# b: the movies of sp9d made again, copy added to the images, noise padded, three terms (claude_checks_20261226_review8/time1); diamonds, four time shifts pooled, same seeds as far as they go
letter(fig,.585,.968,"b"); a=fig.add_axes([.66,.735,.33,.215]); B=snapshot["B"]; D=B["density"]; J=dict(movie=np.array(B["movie"]),final=np.array(B["final"]))
for k,c in(("movie",FILM),("final",ZERO)): a.plot(D,J[k],"o-",color=c,ms=3.8,lw=1.4); print("3b",k,B["seeds"],"seeds, RMS error of four estimates (%, log) by density:"," ".join("%.2f"%x for x in J[k]))
e4 = snapshot["e4"]
a.plot([1,2],e4,"D",ms=4,mfc="w",mec=ZERO,mew=1.1,zorder=5)
print("3b four shifts", [f"{value:.2f}" for value in e4])
a.set_xscale("log"); a.set_yscale("log"); a.set_xticks(D); a.set_xticklabels(["⅛","¼","½","1","1.5","2","3"]); a.xaxis.set_minor_locator(NullLocator()); a.set_yticks([2,5,10,20,30]); a.set_yticklabels(["2","5","10","20","30"]); a.yaxis.set_minor_locator(NullLocator()); a.set_ylim(1.6,45); a.set_xlabel("Labelled molecules (relative)"); a.set_ylabel("Error of four estimates (%)"); a.set_title("Same imaging time"); a.text(1.45,17.5,"movie as it is",color=FILM,ha="right",fontsize=7.5); a.text(.155,8.3,"extrapolated",color=ZERO,ha="left",va="bottom",fontsize=7.5); a.text(.92,2.02,"four shifts",color=ZERO,ha="right",va="center",fontsize=7.5)
i,j=J["movie"].argmin(),J["final"].argmin(); [a.plot(D[q],J[k][q],"o",ms=8,mfc="none",mec=c,mew=.9) for q,k,c in((i,"movie",FILM),(j,"final",ZERO))]
# c-e
Q=snapshot["Q"]; W=(("raw","movie as it is",FILM,"o","-",FILM),("new","one copy, line",ZERO,"o","-",ZERO),("bend","two copies, parabola","#222222","D","-","w"))
for n,(q,t) in enumerate((("koff","Unbinding rate"),("kon","Binding rate"),("D","Diffusion"))):
    letter(fig,(.005,.375,.69)[n],.622,"cde"[n]); a=fig.add_axes([(.08,.40,.715)[n],.415,.275,.195]); s=sorted((r for r in Q if r["reading"]==q),key=lambda r:float(r["n1"])); x=np.array([float(r["n1"]) for r in s]); a.axhspan(-10,10,color=BAND,zorder=0,lw=0); a.axhline(0,color="k",lw=.6)
    for k,lab,c,m,ls,mf in W: v=np.array([float(r[k]) for r in s]); e=np.array([float(r[k+"_e"]) for r in s]); y=pc(v); a.errorbar(x,y,yerr=[y-pc(v-e),pc(v+e)-y],color=c,marker=m,ms=3.4,mfc=mf,mew=1,ls=ls,lw=1.2,elinewidth=.8,label=lab); print(q,k," ".join("%.2f:%+.0f"%(xx,yy) for xx,yy in zip(x,y)))
    a.set_yscale("symlog",linthresh=10,linscale=1.2); a.set_ylim(-20,2000); a.set_yticks([-10,0,10,50,200,1000]); a.set_yticklabels(["−10","0","10","50","200","1,000"] if n==0 else []); a.yaxis.set_minor_locator(NullLocator()); a.set_xlim(0,3.4); a.set_title(t)
    if n==0: a.set_ylabel("Deviation (%)"); h,l=a.get_legend_handles_labels()
    if n==1: a.set_xlabel("Neighbours per spot in the movie (0.8–2 µm)")
    if n==0: fig.legend(h,l,loc="center",ncol=3,handlelength=1.8,columnspacing=1.6,bbox_to_anchor=(.535,.352))
# f
letter(fig,.005,.300,"f"); M=snapshot["M"]; T=snapshot["T"]
print("ids",{r["id"] for r in M},{r["id"] for r in T}); rows=(("two states (the model fitted)","S902",T),("each molecule its own diffusion","M921",M),("confined to 0.3-µm squares","M922",M),("drift at 1 µm/s","M923",M),("linker drops ambiguous links","U902",T))
for n,(q,t) in enumerate((("koff","unbinding"),("kon","binding"),("D","diffusion"),("F","bound fraction"))):
    a=fig.add_axes([.285+n*.182,.07,.155,.215]); a.axvspan(-10,10,color=BAND,zorder=0,lw=0); a.axvline(0,color="k",lw=.6)
    for y,(l,i,Z) in enumerate(rows):
        r=[r for r in Z if r["id"]==i and r["reading"]==q][0]; u,v=pc(float(r["raw"])),pc(float(r["new"])); a.plot([u,v],[y,y],color="#C9D3DB",lw=1.2,zorder=1); a.plot(u,y,"o",ms=4.2,color=FILM,zorder=2); a.plot(v,y,"o",ms=4.2,color=ZERO,zorder=3); print("  %-32s %-5s film %+.1f after %+.1f, two copies %+.1f"%(l,q,u,v,pc(float(r["bend"]))))
    a.set_xscale("symlog",linthresh=10,linscale=1.2); a.set_xlim(-30,900); a.set_xticks([-10,0,10,100]); a.set_xticklabels(["−10","0","10","100"]); a.xaxis.set_minor_locator(NullLocator()); a.set_ylim(4.6,-.6); a.set_yticks(range(5)); a.set_yticklabels([l for l,_,_ in rows] if n==0 else []); a.set_title(t)
fig.text(.285+.182*2-.013,.012,"Deviation (%)",ha="center",va="bottom",fontsize=8); save(fig,"fig3")
