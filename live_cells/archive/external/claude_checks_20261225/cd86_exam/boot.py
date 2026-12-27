"""How much is left after matching density, with its error. The sparse films get their own copy laid on; brought by the neighbour count to the density of the truly added films, their reading is compared with the reading there. 0: no difference left; 1: the copy did nothing.
Error: every unit of time gets a weight; an image with a copy laid on weighs its own frames' weight times that of the frames the copy came from. d = effect of one unit's weight on the result; the error comes from the differences of d between neighbouring units of the same film, so that slow changes along a film (bleaching), which every kind of image holds in equal parts, are not counted as noise. The plain version (spread of d about its mean) is printed too. Claude, 2026-12-25."""
from fastfit import *
def react(sol,cnt,sets,unit,donor,units,sc,eps=.02): # readings and neighbours of the six kinds, all weights 1, then each unit's weight raised by eps
    ix={u:i for i,u in enumerate(units)}; W=np.r_[np.ones((1,len(units))),1+eps*np.eye(len(units))]; out={}
    for n,K in sets.items():
        w=W[:,np.array([ix[unit(k)] for k in K])]; D=[donor(k) for k in K]
        if D[0] is not None:
            for j,d in enumerate(D): w[:,j]=w[:,j]*sum(f*W[:,ix[u]] for u,f in d)
        th,G,H,_,low=sol[n]; C=np.array([cnt[k][:4] for k in K],float); g=w@G; h=np.tensordot(w,H,1); c=w@C; I=[k for k in range(4) if not (low and k==0)]; y=[]
        for b in range(len(W)): t=th.copy(); t[I]-=np.linalg.solve(h[b][np.ix_(I,I)],g[b][I]); y.append(np.r_[read(t,sc),np.log(c[b,2]/c[b,3]),c[b,0]/c[b,1]])
        out[n]=np.array(y)
    return out,eps,units
def err(v,eps,units,plain=False):
    d=(v[1:]-v[0])/eps; n=len(d)
    if plain: return T_.ppf(.975,n-1)*np.sqrt(n/(n-1)*((d-d.mean(0))**2).sum(0))
    P=[i for i in range(n-1) if units[i][:-1]==units[i+1][:-1]]; return T_.ppf(.975,len(P))*np.sqrt(n*np.mean([(d[i+1]-d[i])**2 for i in P],0)/2)
def matched(o,copy="+copy"): # left share, gap before, gap after
    a,s,c=o["apart"],o["dense"],o["apart"+copy]; gap=s[:,:5]-a[:,:5]; f=((s[:,5]-a[:,5])/(c[:,5]-a[:,5]))[:,None]; after=gap-(c[:,:5]-a[:,:5])*f; return after/gap,gap,after
def report(oe,log=print,label=""):
    o,*z=oe; r={}
    for h,c in(("image copy","+copy"),("not merged","+points")):
        L,g,d=matched(o,c); e=err(L,*z); f=err(L,*z,plain=True); r[h]=(L[0],e,f)
        if c=="+copy": log("   %sgap before matching              "%label+"  ".join("%s %+.4f±%.4f"%(NMS[i],g[0][i],err(g,*z)[i]) for i in range(5)))
        log("   %sgap after matching, %-10s "%(label,h)+"  ".join("%s %+.4f±%.4f"%(NMS[i],d[0][i],err(d,*z)[i]) for i in range(5))); log("   %sLEFT AFTER MATCHING, %-10s "%(label,h)+"  ".join("%s %+.3f±%.3f (plain %.3f)"%(NMS[i],L[0][i],e[i],f[i]) for i in range(5)))
    sys.stdout.flush(); return r
