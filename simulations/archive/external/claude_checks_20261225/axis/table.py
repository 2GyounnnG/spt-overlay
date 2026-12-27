"""Tables for axis.py: my own fit, ring against disc. Claude, 2026-12-26."""
import csv,math,os
H=os.path.dirname(os.path.abspath(__file__))+"/"; R=list(csv.DictReader(open(H+"axis.csv"))); AR={}
for t in "AB":
    for r in csv.DictReader(open(H+"../conditions/%s.csv"%t)):
        if not r.get("error"): AR[r["id"],r["gi"],r["reading"]]=r
F=float; al={}; same=[]
for r in R:
    a=AR.get((r["id"],r["gi"],r["reading"])); r["arch"]=a
    if a: al[r["id"]]=2*F(a["same_late"]); same.append((abs(F(a["raw"])-F(r["raw"])),abs(F(a["new"])-F(r["ring"])),r["id"],r["gi"],r["reading"]))
print("against the archive, largest differences in the log: raw %.4f, ring %.4f"%(max(s[0] for s in same),max(s[1] for s in same if s[1]==s[1])),"median %.5f"%sorted(s[1] for s in same)[len(same)//2],"rows",len(same))
seen=[r for r in R if r["arch"] and abs(F(r["arch"]["raw"]))>F(r["arch"]["raw_e"])]
def line(n,Q):
    if not Q: return
    ok=lambda k: sum(abs(F(r[k])/F(r["raw"]))<=.25 for r in Q); med=lambda k: sorted(abs(math.exp(F(r[k]))-1)*100 if math.isfinite(F(r[k])) else 1e9 for r in Q)
    print("%-34s cells %3d | within a quarter: old,ring %3d old,disc %3d | ring %3d disc %3d | off the truth, median / 90%%: film %.1f%% / %.0f%%  ring %.1f%% / %.0f%%  disc %.1f%% / %.0f%%"%(n,len(Q),ok("old_ring"),ok("old_disc"),ok("ring"),ok("disc"),*sum(([med(k)[len(Q)//2],med(k)[int(.9*len(Q))]] for k in("raw","ring","disc")),[])))
line("all",seen); line("alarm on",[r for r in seen if al[r["id"]]>1.05]); line("alarm off",[r for r in seen if al[r["id"]]<=1.05])
for t in "AB": line("alarm on, "+t,[r for r in seen if al[r["id"]]>1.05 and r["id"][0]==t]); line("alarm off, "+t,[r for r in seen if al[r["id"]]<=1.05 and r["id"][0]==t])
for m in("koff","kon","D","F"): line("alarm on, "+m,[r for r in seen if al[r["id"]]>1.05 and r["reading"]==m])
for m in("koff","kon","D","F"): line("alarm off, "+m,[r for r in seen if al[r["id"]]<=1.05 and r["reading"]==m])
print()
for i in sorted(k for k,v in al.items() if v>1.05):
    for r in seen:
        if r["id"]==i: print(i,"gate %.2f %-4s alarm %.2f c ring %.2f disc %.2f  film %+.3f ring %+.3f disc %+.3f"%(F(r["gate"]),r["reading"],al[i],F(r["c_ring"]),F(r["c_disc"]),F(r["raw"]),F(r["ring"]),F(r["disc"])))
