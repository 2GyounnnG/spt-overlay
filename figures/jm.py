"""The dense bacteria, both programs: single stretches (S second, M first), share of spots gained with the copy (G), pooled rises. Read from the archives; the reading code is why_two_programs/by_stretch.py and pairs_by_gain.py. Claude, 2026-12-26."""
import json,math,os,glob,io,contextlib,numpy as np
from style import load_data

snapshot = load_data("bacterial_stretches.json")
M = {(key, gate): value for key, gate, value in snapshot["first"]}
S = {(key, gate): value for key, gate, value in snapshot["second"]}
K = sorted({key for key, gate in S if (key, gate) in M})
LET = {"1": "CFI", "2": "IL", "3": "CFI"}
ST = (0, 7000, 14000)
G = snapshot["gains"]
EX = snapshot["match_second"]
MA = snapshot["match_first"]
NAT = snapshot["natural"]
P=lambda v:100*(math.exp(v)-1)
def second(q,g,r,m="image",grp="all"): x=next(x for x in EX if x["question"]==q and x["group"]==grp and x["gate_um"]==g and x["readout"]==r and x["method"]==m); return x
def first(kind,g,r): # really, its error, part missed, its error, part missed by the control, its error
    k=("koff","kon","D","F").index(r); q=[x for x in MA if x["kind"]==kind and x["gate"]==g and x["label"]==""]; a=next(x for x in q if x["what"]=="gap"); b=next(x for x in q if x["what"]=="copy"); c=next(x for x in q if x["what"]=="control"); return a["value"][k],a["err"][k],b["value"][k],b["err"][k],c["value"][k],c["err"][k]
