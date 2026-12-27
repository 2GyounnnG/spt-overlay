"""table2.py on axis3.csv (tracks of five spots or more). Tables of plan 2: all 150 conditions, seven ways of counting neighbours. The verdict looks only at the 113 conditions that had not been used for this (number not divisible by four). 'Seen' cells and the alarm come from the archive (conditions/A.csv, B.csv). Claude, 2026-12-26."""
import csv,math,os
H=os.path.dirname(os.path.abspath(__file__))+"/"; F=float; R=list(csv.DictReader(open(H+"axis3.csv"))); AR={}; AX=("ring","g1","g1.5","g2","g3","r.8","r1.2")
for t in "AB":
    for r in csv.DictReader(open(H+"../conditions/%s.csv"%t)):
        if not r.get("error"): AR[r["id"],r["gi"],r["reading"]]=r
for r in R: r["arch"]=AR.get((r["id"],r["gi"],r["reading"]))
d=sorted((abs(F(r["ring"])-F(r["arch"]["new"])),r["id"],r["gi"],r["reading"]) for r in R if r["arch"] and r["ring"]!="nan" and r["arch"]["new"] not in("","nan")); e=sorted(abs(F(r["raw"])-F(r["arch"]["raw"])) for r in R if r["arch"])
print("against the archive, difference in the log: film median %.5f 95%% %.4f | ring median %.5f 95%% %.4f | rows %d"%(e[len(e)//2],e[int(.95*len(e))],d[len(d)//2][0],d[int(.95*len(d))][0],len(d)))
seen=[r for r in R if r["arch"] and abs(F(r["arch"]["raw"]))>F(r["arch"]["raw_e"])]; on=lambda r: 2*F(r["arch"]["same_late"])>1.05; new=lambda r:int(r["id"][1:])%4!=0; ok=lambda r,k: abs(F(r[k])/F(r["raw"]))<=.25
def line(n,Q):
    if not Q: print(n,"none"); return
    off=lambda k: sorted(100*(math.exp(min(abs(F(r[k])),9))-1) if F(r[k])==F(r[k]) else 1e9 for r in Q); q=lambda v,p: v[min(int(p*len(v)),len(v)-1)]
    print("%-26s %4d cells | within a quarter, %%: "%(n,len(Q))+"  ".join("%s %.0f"%(k,100*sum(ok(r,k) for r in Q)/len(Q)) for k in ("old_ring","old_g2")+AX)+" | off the truth, median/90%%, %%: film %.1f/%.0f ring %.1f/%.0f g2 %.1f/%.0f"%tuple(x for k in("raw","ring","g2") for x in(q(off(k),.5),q(off(k),.9))))
for name,sel in(("THE 113 NEW CONDITIONS",new),("the 37 already looked at",lambda r:not new(r)),("all 150",lambda r:True)):
    Q=[r for r in seen if sel(r)]; print("\n==",name,len({r["id"] for r in Q}),"conditions, alarm on in",len({r["id"] for r in Q if on(r)})); line("all",Q); line("alarm on",[r for r in Q if on(r)]); line("alarm off",[r for r in Q if not on(r)])
    for t in "AB": line("alarm on, table "+t,[r for r in Q if on(r) and r["id"][0]==t]); line("alarm off, table "+t,[r for r in Q if not on(r) and r["id"][0]==t])
    for m in("koff","kon","D","F"): line("all, "+m,[r for r in Q if r["reading"]==m])
hid={}
for t in "AB":
    p=H+"../../claude_checks_20261223/round1_checks/round2_conditions_%s.csv"%t
    for r in csv.DictReader(open(p)): hid[r["id"]]=F(r.get("hidden_pair_share",0) or 0)
Q=[r for r in seen if hid.get(r["id"],0)>0]; print("\n== bound pairs that cannot be told apart"); line("all 150",Q); line("only the new 113",[r for r in Q if new(r)])
print("\nworst with two gates, among the new:"); [print("  ",r["id"],"gate %.2f %-4s"%(F(r["gate"]),r["reading"]),"alarm" if on(r) else "     ","film %+.3f ring %+.3f g2 %+.3f  c ring %.2f g2 %.2f"%(F(r["raw"]),F(r["ring"]),F(r["g2"]),F(r["c_ring"]),F(r["c_g2"]))) for r in sorted((r for r in seen if new(r)),key=lambda r:-abs(F(r["g2"])) if F(r["g2"])==F(r["g2"]) else -99)[:12]]
