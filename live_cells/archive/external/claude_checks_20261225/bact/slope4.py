"""Natural density: over film-stretches, how the reading climbs with the neighbours (counted between images detected apart, two gates), as read and taken to zero; left = slope after / slope before. Each unit weighted by what its own error and the scatter among units allow. Usage: slope4.py nat.json. Claude, 2026-12-26."""
import sys,json,numpy as np
from scipy.stats import t as T
R=json.load(open(sys.argv[1])); P=print
def fit(x,y,w): W=w/w.sum(); mx,my=(W*x).sum(),(W*y).sum(); sx=(W*(x-mx)**2).sum(); b=(W*(x-mx)*(y-my)).sum()/sx; r=y-my-b*(x-mx); n=len(x); s2=(W*r*r).sum()*n/(n-2); return b,np.sqrt(s2/(n*sx)),my-b*mx,np.sqrt(s2)
for G in(.35,.40):
    U=[r for r in R if r["gate"]==G and len(r["units"])==1]; x=np.array([u["zero"]["apart (c=1)"]["n1"] for u in U]); n=len(U); t=T.ppf(.975,n-2)
    for j,name in((0,"koff"),(1,"kon"),(2,"D")):
        raw=np.array([u["raw"][j] for u in U]); z=np.array([u["zero"]["seen, 2 gates"]["value"][j] for u in U]); e=np.array([u["zero"]["seen, 2 gates"]["err"][j] for u in U])/2.2; o=np.array([u["zero"]["apart (c=1)"]["value"][j] for u in U])
        for how,w in(("equal weights",np.ones(n)),("weights 1/(e2+.1^2)",1/(e**2+.01))):
            b0,s0,_,_=fit(x,raw,w); b1,s1,a1,sd=fit(x,z,w); b2,s2,_,_=fit(x,o,w); P("gate %.2f %-4s %-20s slope as read %.2f±%.2f  at zero %+.2f±%.2f  left %+.2f±%.2f  (c=1: %+.2f±%.2f)  | spread between units, highest/lowest: read %.2f zero %.2f, sd %.2f -> %.2f"%(G,name,how,b0,t*s0,b1,t*s1,b1/b0,t*s1/b0,b2/b0,t*s2/b0,np.exp(np.ptp(raw)),np.exp(np.ptp(z)),raw.std(ddof=1),z.std(ddof=1)))
