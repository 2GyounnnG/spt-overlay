"""Figure 5: dense live E. coli, five films not seen before (test 4), two programs. a, b, 15 stretches as filmed, unbinding rate as read and taken to zero. c, d, real molecules added: what happens to the reading and what the film's own copy foretells. Claude, 2026-12-26."""
from style import *; from jm import *; from matplotlib.lines import Line2D
DR=load_data("figure_5.json")["direct_first"]; T11=2.2009851601 # interval of the predicted rise itself, see fig5/direct.py
fig=plt.figure(figsize=(7.2,5.55)); g=.40; X=[k for k in K if k[0] in "23"]; print(len(X),"stretches"); er={}
for r in NAT:
    if len(r["units"])==1 and r["gate"]==g: rep,k,s=r["units"][0]; er["%s_%ss%d"%(rep,LET[str(rep)][k],ST.index(s))]=r["zero"]["seen, 2 gates"]["err"][0]
for n,(D,i,t) in enumerate(((M,0,"First program"),(S,1,"Second program"))):
    letter(fig,(.005,.525)[n],.945,"ab"[n]); a=fig.add_axes([(.085,.60)[n],.615,.39,.325]); x=np.array([D[k,g]["n"] for k in X]); r=np.array([D[k,g]["raw"][i] for k in X]); z=np.array([D[k,g]["zero"][i] for k in X]); low=np.array([G[k]<=50.5 for k in X])
    a.plot(x,r,"o",ms=4.6,mfc="w",mec=FILM,mew=1.2,label="movie as it is",zorder=3)
    if D is M: e=np.array([er[k] for k in X]); a.errorbar(x,z,yerr=[z-z*np.exp(-e),z*np.exp(e)-z],fmt="o",ms=4.6,color=ZERO,lw=.8,label="extrapolated to zero neighbours",zorder=4)
    else: a.plot(x[~low],z[~low],"o",ms=4.6,color=ZERO,label="extrapolated to zero neighbours",zorder=4); a.plot(x[low],z[low],"X",ms=5.6,color=ZERO,mec="w",mew=.5,label="same, where the copy adds\nhalf of the spots or fewer",zorder=4)
    u=np.linspace(x.min(),x.max(),40)
    for v,c in((r,FILM),(z,ZERO)):
        if D is M or c==FILM: p=np.polyfit(x,np.log(v),1); a.plot(u,np.exp(np.polyval(p,u)),color=c,lw=1,alpha=.7)
    a.set_yscale("log"); a.set_ylim(.28,17); a.set_yticks([.5,1,2,5,10]); a.set_yticklabels(["0.5","1","2","5","10"]); a.minorticks_off(); a.set_xlim(0,None); a.set_xlabel("Neighbours of a spot within 0.8 µm"); a.set_title(t)
    if n==0: a.set_ylabel("Unbinding rate (per s)")
    print(t,"read %.1f-%.1f, zero %.2f-%.2f"%(r.min(),r.max(),z.min(),z.max()),"low-gain stretches",[k for k,l in zip(X,low) if l])
for n,(kind,q,t) in enumerate((("time","Q1_same","Later frames of the field added, 15 pairs"),("field","Q1_cross","Another field added, 12 pairs"))):
    letter(fig,(.005,.525)[n],.445,"cd"[n]); a=fig.add_axes([(.155,.675)[n],.13,.315,.295]); y=0; tk=[]; tl=[]
    for nm,pr in(("first",1),("second",2)):
        for r,l in(("koff","unbinding"),("kon","binding")):
            for gg,dy in((.35,-.17),(.40,.17)):
                if pr==1: v,e,m,me_,c,ce=first(kind,gg,r); lo,hi=v-e,v+e; fo,co=v*(1-m),v*(1-c); d=next(d for d in DR if d["kind"]==kind and d["gate"]==gg); q_=("koff","kon").index(r); assert abs(d["predicted"][q_]-fo)<1e-9; f1,f2=fo-d["predicted_err"][q_],fo+d["predicted_err"][q_]
                else: s=second(q,gg,dict(koff="off",kon="on")[r]); v=s["raw_difference"]; lo,hi=s["raw_ci"]; m=s["remaining"]; fo=v*(1-m); L=np.array(s["leave_for_power"])[:,2]; e_=T11*np.sqrt(11/12*((L-L.mean())**2).sum()); f1,f2=fo-e_,fo+e_; co=v*(1-second(q,gg,dict(koff="off",kon="on")[r],"points")["remaining"])
                a.errorbar(P(v),y+dy,xerr=[[P(v)-P(lo)],[P(hi)-P(v)]],fmt="o",ms=4.6,mfc="w",mec="k",ecolor="k",mew=1.2,lw=.9,zorder=3); a.errorbar(P(fo),y+dy,xerr=[[P(fo)-P(f1)],[P(f2)-P(fo)]],fmt="o",ms=3.0,color=ZERO,lw=1.8,alpha=.95,zorder=4); a.plot(P(co),y+dy,"s",ms=3.6,mfc="w",mec=GREY,mew=1,zorder=2)
                print("%-8s %-6s %-9s gate %.2f really %+.1f (%.1f to %.1f) foretold %+.1f (%.1f to %.1f) left %+.3f | spots only %+.1f"%(kind,nm,l,gg,P(v),P(lo),P(hi),P(fo),P(f1),P(f2),m,P(co)))
            tk.append(y); tl.append(l); y+=1
        a.text(-.36 if n==0 else -.36,(y-1.5),nm+"\nprogram",transform=a.get_yaxis_transform(),fontsize=7.5,ha="center",va="center",linespacing=1.15); y+=.45
    a.set_yticks(tk); a.set_yticklabels(tl); a.set_ylim(y-.9,-.55); a.set_xlim(0,56 if n==0 else 28); a.set_xlabel("Rise of the estimate (%)"); a.set_title(t)
fig.legend(handles=[Line2D([],[],marker="o",ls="",ms=4.6,mfc="w",mec=FILM,mew=1.2,label="movie as it is"),Line2D([],[],marker="o",ls="",ms=4.6,color=ZERO,label="extrapolated to zero neighbours"),Line2D([],[],marker="X",ls="",ms=5.6,color=ZERO,mec="w",mew=.5,label="same, where the copy adds half of the spots or fewer")],loc="center",ncol=3,bbox_to_anchor=(.5,.522),handletextpad=.2,columnspacing=1.5)
h=[Line2D([],[],marker="o",ls="",ms=4.6,mfc="w",mec="k",mew=1.2,label="measured, molecules really added"),Line2D([],[],marker="o",color=ZERO,ms=3.2,lw=1.8,label="predicted from the movie's own copy, 95%"),Line2D([],[],marker="s",ls="",ms=3.6,mfc="w",mec=GREY,label="control: images not added")]; fig.legend(handles=h,loc="lower center",ncol=3,bbox_to_anchor=(.5,-.008),handletextpad=.3,columnspacing=1.5); save(fig,"fig5")
