"""Second exam: waits until every condition of section 4 of the rules is there, checks each, writes READY.json only if all hold, else says what is missing or broken and stops.
The lines are those of docs/DRAFT__CTLA4_20261225.md section 4 and ruler_full/PLAN.md, written before any result was in. Claude, 2026-12-25."""
from reproduction_paths import archive as _archive, scratch as _scratch
import json,os,re,sys,time,hashlib
H=_archive('external/claude_checks_20261225/exam2/'); P=_archive('work/sp10f/cd86_exam/posthoc/'); RU=_archive('external/claude_checks_20261225/ruler_full/'); EX=_archive('external/claude_checks_20261225/cd86_exam/')
END=float(sys.argv[1]) if len(sys.argv)>1 else 0 # stop waiting at this epoch second
say=lambda *a: print(time.strftime("%T"),*a,flush=True)
J=lambda p: json.load(open(p)) if os.path.exists(p) else None
def sha(p):
    s=hashlib.sha256()
    with open(p,"rb") as f:
        while d:=f.read(1<<24): s.update(d)
    return s.hexdigest()
def download():
    t=open(H+"fetch.out").read()
    if "EXIT " not in t: return None,"still loading"
    z=dict((m[1],(m[0],int(m[2]))) for m in re.findall(r"sha256 (\w+) (F\d)\.rar (\d+)",t)); ok="\nDONE" in t and "EXIT 0" in t and len(re.findall(r"unrar test 0",t))==3 and sorted(z)==["F1","F2","F3"]
    return ok,z
def same_program(): # the program is the one that was read step by step
    bad=[]
    for l in open(H+"sp10f_reviewed.sha256"):
        s,n=l.split()
        if not os.path.exists(P+n) or sha(P+n)!=s: bad.append(n)
    return not bad,bad or "same as read"
def noise():
    o={}
    for p in("S51-S52","E1-E2","E1-E3","E2-E3"):
        d=J(P+"out/noise_summary_%s.json"%p)
        if d is None: return None,"no summary for "+p
        for r in d: o["%s_%d"%(p,r["part"])]=round(max(abs(x) for x in r["new_fractional_error"])*100,3)
    return max(o.values())<=.5 and len(o)==8,o
def agree():
    d=J(P+"out/diffusion_E1-E2-E3_8.json")
    if d is None: return None,"D not there yet"
    mine={r["gate"]:r["value"][12] for r in J(EX+"main_result.json")["results"] if r["pairs"]=="all" and r["how"]=="image copy"}; o={}
    for r in d:
        if r["group"]=="all_pairs" and r["readout"]=="D" and r["method"]=="image": o[r["gate_um"]]=(r["residual"],mine[r["gate_um"]])
    return len(o)==2 and all(abs(a-b)<=.15 for a,b in o.values()),o
def ruler():
    o={"koff":True,"kon":True}; N={}
    for m in "BA":
        d=J(RU+"result_%s.json"%m)
        if d is None:
            if "failed" in open(RU+"job.log").read().split("tables")[-1]: return False,"ruler run failed"
            return None,"ruler %s not done"%m
        for r in d["results"]:
            if r["pairs"]!="all" or r["how"] not in("image copy","not merged"): continue
            for k,i in(("koff",10),("kon",11)):
                v,e=r["value"][i],r["err"][i]; N["%s %s %.2f %s"%(m,k,r["gate"],r["how"])]=(round(v,3),round(e,3)); o[k]&=(abs(v)<=.25 and abs(v)<=e) if r["how"]=="image copy" else v-e>.25
    return True,(o,N)
S=dict(download=download,same_program=same_program,noise=noise,agree=agree,ruler=ruler); told={}
while True:
    R={k:f() for k,f in S.items()}
    for k,(a,b) in R.items():
        if a is not None and told.get(k)!=a: say(k,"OK" if a else "BROKEN",b); told[k]=a
    if any(a is False for a,_ in R.values()): say("STOP: a condition does not hold, no READY.json"); sys.exit(3)
    if all(a for a,_ in R.values()): break
    if time.time()>END: say("STOP: still missing",{k:b for k,(a,b) in R.items() if a is None}); sys.exit(4)
    time.sleep(20)
c=J(H+"cells_ctla4.json"); z=R["download"][1]; rate=[k for k,v in R["ruler"][1][0].items() if v]
for x in c["cells"]: assert sha(x["archive"])==z[x["id"]][0]; x["sha256"],x["bytes"]=z[x["id"]]
o=dict(written=time.strftime("%F %T UTC",time.gmtime()),cells=c["cells"],judged=["D"]+rate,report_only=[k for k in("koff","kon") if k not in rate],rules_sha256=open(H+"RULES.sha256").read().split()[0],note='\u5224\u6269\u6563\u7cfb\u6570 D'+('\uff0c\u4e5f\u5224 '+"、".join(rate) if rate else '\uff1b\u4e24\u4e2a\u901f\u7387\u4e0d\u5224'))
json.dump(o,open(H+"READY.tmp","w"),ensure_ascii=False,indent=1); os.replace(H+"READY.tmp",H+"READY.json"); say("READY.json written, judged:",o["judged"])
