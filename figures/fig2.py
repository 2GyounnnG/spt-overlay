"""Figure 2: 150 random simulated conditions, with final GNU padding data in panel d."""
import csv,math,numpy as np
from style import *
F=float
snapshot = load_data("figure_2.json")
R = snapshot["conditions"]
seen=[r for r in R if r["arch"] and abs(F(r["arch"]["raw"]))>F(r["arch"]["raw_e"])]; on=lambda r:2*F(r["arch"]["same_late"])>1.05; ok=lambda r,k:abs(F(r[k])/F(r["raw"]))<=.25
off=lambda r,k:100*(math.exp(min(abs(F(r[k])),9))-1); med=lambda v,p:float(np.quantile(v,p)); fig=plt.figure(figsize=(7.2,5.45))
# a
letter(fig,.005,.955,"a"); a=fig.add_axes([.105,.590,.355,.350]); L=(.1,1000); a.plot(L,L,color=GREY,lw=.8); a.plot(L,[l/4 for l in L],color=GREY,lw=.8,ls="--"); g=[r for r in seen if not on(r)]; q=[r for r in seen if on(r)]; lo=.02
for Q,c,m,l,z in((g,ZERO,"o","not clustered (%d)"%len(g),2),(q,FILM,"^","clustered (%d)"%len(q),3)): a.plot([off(r,"raw") for r in Q],[max(off(r,"g2"),lo) for r in Q],m,ms=2.3 if m=="o" else 2.9,mfc=c if m=="o" else "none",mec=c,mew=0 if m=="o" else .7,alpha=.55 if m=="o" else .9,label=l,zorder=z,ls="none")
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(.5,1000); a.set_ylim(lo,1000); a.set_xticks([1,10,100,1000]); a.set_xticklabels(["1","10","100","1,000"]); a.set_yticks([.1,1,10,100,1000]); a.set_yticklabels(["0.1","1","10","100","1,000"]); a.minorticks_off(); ANG=math.degrees(math.atan2(.350*5.45/math.log10(1000/lo),.355*7.2/math.log10(1000/.5)))
a.text(.62,.95,"unchanged",fontsize=7.5,color="#555555",rotation=ANG,rotation_mode="anchor",va="bottom"); a.text(.72,.075,"a quarter",fontsize=7.5,color="#555555",rotation=ANG,rotation_mode="anchor",va="bottom"); a.set_xlabel("Bias of the movie (%)"); a.set_ylabel("Bias after extrapolation (%)"); a.legend(loc="lower left",bbox_to_anchor=(.0,.985),ncol=2,handletextpad=.1,columnspacing=1.2,borderaxespad=0)
# b
def cum(a,v,**k): v=np.sort(v); a.plot(v,100*np.arange(1,len(v)+1)/len(v),**k)
def look(a): a.set_xscale("log"); a.set_xlim(.1,300); a.set_xticks([.1,1,10,100]); a.set_xticklabels(["0.1","1","10","100"]); a.minorticks_off(); a.set_ylim(0,102); a.set_yticks([0,25,50,75,100]); a.set_ylabel("Estimates within that deviation (%)")
letter(fig,.505,.955,"b"); a=fig.add_axes([.58,.590,.41,.350]); cum(a,[off(r,"raw") for r in seen],color=FILM,lw=1.6,label="movie as it is"); cum(a,[off(r,"old_g2") for r in seen],color=OLD,lw=1.3,ls="--",label="fit, then extrapolate"); cum(a,[off(r,"g2") for r in seen],color=ZERO,lw=1.6,label="extrapolate, then fit"); look(a); a.set_xlabel("Deviation from the single-molecule estimate (%)"); a.legend(loc="lower right",bbox_to_anchor=(1.02,-.01),handlelength=1.6,labelspacing=.3)
print("all",len(seen),"estimates",len({r["id"] for r in seen}),"conditions"); [print("  %-9s median %.2f 90%% %.1f lost three quarters %.1f%%"%(k,med([off(r,k) for r in seen],.5),med([off(r,k) for r in seen],.9),100*np.mean([ok(r,k) for r in seen]) if k!="raw" else 0)) for k in("raw","old_ring","old_g2","ring","g2")]
# c
letter(fig,.005,.460,"c"); a=fig.add_axes([.215,.105,.245,.345]); rows=[("all",seen),("unbinding rate",[r for r in seen if r["reading"]=="koff"]),("binding rate",[r for r in seen if r["reading"]=="kon"]),("diffusion",[r for r in seen if r["reading"]=="D"]),("bound fraction",[r for r in seen if r["reading"]=="F"]),("not clustered",g),("clustered,\nmembrane-like",[r for r in q if r["id"][0]=="A"]),("clustered,\nnuclear-like",[r for r in q if r["id"][0]=="B"])]; yy=[0,1.4,2.4,3.4,4.4,5.8,7.0,8.5]
for y,(l,Q) in zip(yy,rows):
    v=[100*np.mean([ok(r,k) for r in Q]) for k in("old_g2","g2")]; a.plot(v,[y,y],color="#C9D3DB",lw=1.2,zorder=1); a.plot(v[0],y,"o",ms=4.6,mfc="w",mec=OLD,mew=1.2,zorder=2); a.plot(v[1],y,"o",ms=4.8,color=ZERO,zorder=2); a.text(v[1]+4.5,y,"%.0f"%v[1],fontsize=7.5,va="center",color=ZERO); a.text(v[0]-4.5,y,"%.0f"%v[0],fontsize=7.5,va="center",ha="right",color="#9A6F00"); print("%-24s %4d estimates: fit first %.1f, tracks first %.1f"%(l.replace("\n"," "),len(Q),*v))
a.set_yticks(yy); a.set_yticklabels([l for l,_ in rows],linespacing=1.0); a.set_ylim(9.2,-.7); a.set_xlim(0,112); a.set_xticks([0,25,50,75,100]); a.set_xlabel("Lost at least three quarters\nof their bias (%)")
# d
letter(fig,.505,.460,"d"); a=fig.add_axes([.58,.105,.41,.345]); P=snapshot["padding"]; [r.update({k:"9"}) for r in P for k in("two","three") if r["warn_"+k]]; S=[r for r in P if abs(F(r["rec"]))>F(r["rec_e"])]; o=lambda k:[100*(math.exp(min(abs(F(r[k])),9))-1) for r in S]
cum(a,o("rec"),color=FILM,lw=1.6,label="movie as recorded"); cum(a,o("two"),color=GREY,lw=1.3,ls="--",label="two terms, eq. (2)"); cum(a,o("three"),color=ZERO,lw=1.6,label="three terms, eq. (3)"); look(a); a.set_xlabel("Deviation from the single-molecule estimate\nat the recorded noise (%)"); a.legend(loc="lower right",bbox_to_anchor=(1.02,-.01),handlelength=1.6,labelspacing=.3)
print("padded:",len(S),"estimates",len({r["id"] for r in S}),"conditions"); [print("  %-7s median %.2f 90%% %.1f lost three quarters %.1f%%"%(k,med(o(k),.5),med(o(k),.9),100*np.mean([abs(F(r[k]))<=.25*abs(F(r["rec"])) for r in S]))) for k in("rec","alone2","two","three")]; save(fig,"fig2")
