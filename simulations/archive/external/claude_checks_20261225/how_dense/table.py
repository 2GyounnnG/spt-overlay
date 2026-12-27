"""Markdown tables for the two READMEs: off the truth in percent. usage: table.py file.csv [...]. Claude, 2026-12-26."""
import csv,sys,math
N=dict(koff='\u89e3\u79bb',kon='\u7ed3\u5408',D='\u6269\u6563',F='\u6bd4\u4f8b'); p=lambda v:100*(math.exp(v)-1)
def f(r,k,err=True): v,e=float(r[k]),float(r[k+"_e"]); return "%+.0f%%"%p(v) if not err else ("%+.0f%% ± %.0f%%"%(p(v),100*math.exp(v)*e) if abs(p(v))>=9.5 or 100*math.exp(v)*e>=9.5 else "%+.1f%% ± %.1f%%"%(p(v),100*math.exp(v)*e))
R=[r for a in sys.argv[1:] for r in csv.DictReader(open(a)) if not r.get("error")]
print('| \u573a\u666f | \u6bcf\u70b9\u90bb\u5c45 | \u95f8 | \u8bfb\u6570 | \u7247\u5b50\u539f\u6837 | \u8001\uff1a\u8bfb\u6570\u4e0a\u753b\u76f4\u7ebf | \u65b0\uff1a\u6570\u636e\u4e0a\u753b\u76f4\u7ebf | \u53e0\u4e24\u4efd\uff0c\u6570\u636e\u4e0a\u753b\u629b\u7269\u7ebf |\n|---|---|---|---|---|---|---|---|')
for r in R: print("| %s | %.2f | %.2f | %s | %s | %s | %s | %s |"%(r["id"],float(r["n1"]),float(r["gate"]),N[r["reading"]],f(r,"raw"),f(r,"old",False),f(r,"new"),f(r,"bend")))
for k in("raw","old","new","bend","mix"):
    for q in N:
        v=[abs(p(float(r[k]))) for r in R if r["reading"]==q]; print("largest off",k,q,"%.1f%%"%max(v),"median %.1f%%"%sorted(v)[len(v)//2])
