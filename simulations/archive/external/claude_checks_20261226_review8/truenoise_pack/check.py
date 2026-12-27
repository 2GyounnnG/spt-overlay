"""What is there, and does the movie as recorded agree with the earlier runs of the same seeds? The movie as recorded has the same molecules and noise in both, so it must agree; the corrected estimates must not be expected to."""
import csv,json,os,glob
H=os.path.dirname(os.path.abspath(__file__))+"/"; E=os.environ["SPT_ROOT"]+"/external/claude_checks_20261226_review8/"; rd=lambda f: list(csv.DictReader(open(f))) if os.path.exists(f) else []
a=rd(H+"padA.csv"); o={(r["id"],r["gi"],r["reading"]):r for r in rd(E+"pad100.csv")}; d=[abs(float(r[k])-float(o[r["id"],r["gi"],r["reading"]][k])) for r in a for k in("rec","alone2")]; print("A: %d of 100 conditions; recorded movie and molecules alone against the first run, largest difference (log) %.1e"%(len({r["id"] for r in a}),max(d or [9])))
m={(r["id"],r["gi"],r["reading"],r["radius"]):float(r["three"]) for r in rd(E+"truenoise/padA.csv")}; d=[abs(float(r["three"])-m[k]) for r in a for k in [(r["id"],r["gi"],r["reading"],r["radius"])] if k in m]; print("A: corrected estimates against Claude's %d conditions, largest difference %.1e (same noise, so it should be small)"%(len({k[0] for k in m}),max(d or [9])))
t=[json.load(open(f)) for f in glob.glob(H+"table2/*.json")]; print("T2: %d of 64 seeds; recorded movie, largest difference %.1e"%(len(t),max([x["raw_off"] for x in t] or [9])))
q=glob.glob(H+"draws2/*.json"); d=[]
for f in q:
    s,k=os.path.basename(f)[:-5].split("_"); d+=[abs(x-y) for x,y in zip(json.load(open(f))["raw"],json.load(open(E+"time1/out/%s.json"%s))[k]["raw"])]
print("F3: %d of 448; recorded movie, largest difference %.1e"%(len(q),max(d or [9]))); b=rd(H+"padB.csv"); print("B: %d of 50 conditions"%len({r["id"] for r in b}))
bad=[(r["id"],r["gi"],r["radius"],r["reading"]) for r in a+b if r["three"] in("nan","inf","-inf","")]; print("no finite corrected estimate:",len(bad),bad[:10])
