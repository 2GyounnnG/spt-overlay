"""One condition, the reading against neighbours per spot: measured (film, + one, + two own copies, truly doubled film, every molecule alone) and the curve that follows from mixing the DATA of the film and of film + one copy in a straight line. usage: curve.py out.json id gate_index [id gate_index ...]. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys,json
A=sys.argv[:]; sys.argv=["x"]; exec(open(_archive('external/claude_checks_20261225/conditions/read_cond.py')).read().split("def cond(lab):")[0]); DIR=_scratch('cond/') 
def one(a):
    lab,gi=a; D=_scratch('condB/') if lab[0]=="B" else DIR; FF.DATA.clear(); fs=sorted(glob.glob(D+lab+"/s?_f??.npz")); ex=One(); n=len(fs); Z=[np.load(f) for f in fs]; M=[json.loads(str(z["meta"])) for z in Z]; gid=np.arange(n)%GR; sc=SC(); sc.dt=M[0].get("dt",.025); sc.noise=M[0].get("noise",.019); s2=sc.noise**2; C={k:np.array([m["counts"][k] for m in M],float) for k in NM}
    for k in NM:
        for i in range(n): FF.DATA[k,i]=(Z[i]["g%d_%s_y"%(gi,k)],Z[i]["g%d_%s_o"%(gi,k)])
    K={k:[(k,i) for i in range(n)] for k in NM}; F=FF.Fits(ex); sol=dict(zip(NM,F.solve([(K[k],None) for k in NM],s2))); keep=[np.ones(n,bool)]+[gid!=j for j in range(GR)]; R={k:np.array([FF.read(sol[k][0] if j==0 else FF.drop(sol[k],~m),sc) for j,m in enumerate(keep)]) for k in NM}; N={k:np.array([(C[k][m,0].sum(),C[k][m,1].sum()/C[k][m,0].sum()) for m in keep]) for k in NM}; e=lambda v: (T*np.sqrt((GR-1)/GR*((v[1:]-v[1:].mean(0))**2).sum(0))).tolist()
    o=dict(id=lab,gate=M[0]["gates"][gi],points={k:dict(n=N[k][0,1],y=R[k][0].tolist(),e=e(R[k])) for k in NM},curve=[]); th=sol["base"][0]
    for at in list(np.arange(N["base"][0,1],-.001,-.06))+[0.]:
        w=lag([N["base"][0,1],N["one"][0,1]],at); S=combine(ex,[([q],x) for q,x in zip(K["base"]+K["one"],np.r_[np.full(n,w[0]/N["base"][0,0]),np.full(n,w[1]/N["one"][0,0])])],s2,th); th=S[0]; o["curve"].append((float(at),FF.read(S[0],sc).tolist()))
    zero=lambda j:np.concatenate([w*m/N[k][j,0] for k,w in zip(("base","one"),lag([N["base"][j,1],N["one"][j,1]],0.)) for m in(keep[j],)]); v=np.array([FF.read(S[0] if j==0 else leave(S,zero(j)),sc) for j in range(GR+1)]); o["zero"]=dict(y=v[0].tolist(),e=e(v)); th=sol["base"][0]
    for at in np.arange(N["base"][0,1],N["two"][0,1]+.05,.06):
        w=lag([N["base"][0,1],N["one"][0,1]],at); S=combine(ex,[([q],x) for q,x in zip(K["base"]+K["one"],np.r_[np.full(n,w[0]/N["base"][0,0]),np.full(n,w[1]/N["one"][0,0])])],s2,th); th=S[0]; o["curve"].append((float(at),FF.read(S[0],sc).tolist()))
    o["curve"].sort(); return o
if __name__=="__main__":
    J=[(A[i],int(A[i+1])) for i in range(2,len(A),2)]
    with ProcessPoolExecutor(len(J),mp_context=FF.FK) as ex: json.dump(list(ex.map(one,J)),open(A[1],"w")); print("done")
