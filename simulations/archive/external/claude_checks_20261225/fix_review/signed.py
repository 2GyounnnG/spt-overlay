"""The line to zero drawn in the data instead of in the readings, for the two-state fit of tracks.
A histogram or a likelihood is a plain sum over tracks, so 'per spot' it moves in a straight line with the neighbours as long as wrong links come in pairs; a fitted reading is a bent function of it.
So: weight every track of the film by +(1+c)/spots, every track of the film with its own copy by -c/spots, c = n1/(n2-n1) (n: neighbours), and fit the usual model ONCE to that signed set. Nothing is tuned.
combine() finds the maximum with exact gradients (fastfit.raw); errors by leaving groups out, one Newton step each. Claude, 2026-12-25 22:0x."""
import numpy as np, fastfit as FF
def sums(ex,keys,th): return FF.Fits(ex).ev([(keys,th)])[0]
def combine(ex,parts,s2,start,log=False):
    """parts: list of (keys, weight for every track). Returns th, per-shard gradient and curvature (unweighted), list of keys."""
    keys=[k for p,_ in parts for k in p]; w=np.concatenate([np.full(len(p),v) for p,v in parts]); th=start.copy(); fl=np.log(2*s2+1e-8); e=1e-4; F=FF.Fits(ex)
    scale=1/np.abs(w).max(); w=w*scale
    for it in range(60):
        S=F.ev([(keys,th)]+[(keys,th+e*np.eye(4)[j]) for j in range(4)]); s=[(w[:,None]*x).sum(0) for x in S]; g=FF.grad(s[0],th); H=np.stack([(FF.grad(s[1+j],th+e*np.eye(4)[j])-g)/e for j in range(4)],1); H=(H+H.T)/2; ix=[0,1,2,3]
        if th[0]<=fl+1e-9 and g[0]<0: ix=[1,2,3]
        A=H[np.ix_(ix,ix)]; ev=np.linalg.eigvalsh(A)
        if ev.max()>=0: A=A-np.eye(len(ix))*(ev.max()+.05*abs(ev.min())) # push toward a maximum
        d=-np.linalg.solve(A,g[ix]); d*=min(1,.3/np.abs(d).max()); th[ix]+=d; th[0]=max(th[0],fl)
        if np.abs(d).max()<1e-8: break
    else: print("NOT CONVERGED",np.abs(d).max())
    e=1e-3; S=F.ev([(keys,th)]+[(keys,th+sg*e*np.eye(4)[j]) for j in range(4) for sg in(1,-1)]); G=FF.grad(S[0],th); Hs=np.stack([(FF.grad(S[1+2*j],th+e*np.eye(4)[j])-FF.grad(S[2+2*j],th-e*np.eye(4)[j]))/(2*e) for j in range(4)],2); Hs=(Hs+Hs.transpose(0,2,1))/2
    low=bool(th[0]<=fl+1e-9 and (w[:,None]*G).sum(0)[0]<0); top=np.linalg.eigvalsh((w[:,None,None]*Hs).sum(0)[1 if low else 0:,1 if low else 0:]).max()
    if top>=0: print("NOT A MAXIMUM",top)
    return th,G,Hs,keys,low
def leave(sol,w): # w: new weight of every shard (0 for those left out)
    th,G,H,keys,low=sol; w=w/np.abs(w).max(); ix=[1,2,3] if low else [0,1,2,3]; g=(w[:,None]*G).sum(0)[ix]; A=(w[:,None,None]*H).sum(0)[np.ix_(ix,ix)]; t=th.copy(); t[ix]-=np.linalg.solve(A,g); return t
