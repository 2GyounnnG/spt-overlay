"""sum.py again, with the rule that the paper states: a fit that does not converge, or whose solution is no maximum, counts as a failure in all four of its estimates, at every counting radius alike. sum.py had looked only at single estimates (found by sp12b, 2026-12-27). A failed fit enters the deviations as larger than any other. Run from the folder above. Claude, 2026-12-27."""
import csv
W={(r["id"],k):r["warn_"+k] for r in csv.DictReader(open("cluster/warn_read.csv")) for k in("g1","g1.5","g2","r.5","r.8","r1.2","r2")}
s=open("cluster/sum.py").read(); o="S=[r for r in R if abs"; assert o in s
s=s.replace(o,"[r.update({k:'nan'}) for r in R for k in AX if W.get((r['id'],k))]; print('failed fits:',sorted(k for k in W if W[k])); "+o); exec(s.replace('ok=lambda r,k: np.isf','ok=lambda r,k: 1*bool(np.isf').replace('abs(F(r["raw"]))\n','abs(F(r["raw"])))\n',1))
