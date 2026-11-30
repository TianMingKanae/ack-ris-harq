"""larger RIS (N = 256, then 512 if time allows), T = 3000; all families incl. the stronger references,
probe grids extended to 2048. results/N_256.json etc. (same format as exp_final + exp_supp)."""
import sys, time, json
sys.path.insert(0, ".")
import numpy as np
import o5lib2 as o
import o5par2 as op
import exp_final as ef
from exp_supp import supp, summ

if __name__ == "__main__":
    ef.P_ = (256, 512, 1024, 2048)
    Ns = [int(a) for a in sys.argv[1:]] or [256]
    with op.pool() as p:
        for N in Ns:
            t0 = time.time(); cfg = o.cfg_of(N=N)
            fam = ef.families(N); fam.update(supp())
            out = op.tune_eval(p, cfg, fam)
            h = out["hill_ack"]["gp"]
            res = {n: summ(r) for n, r in out.items()}
            res["_diff_vs_hill"] = {n: list(map(float, o.ci(h - r["gp"]))) for n, r in out.items() if n != "hill_ack"}
            json.dump(dict(case=f"N={N}", cfg=dict(N=N), res=res), open(f"results/N_{N}.json", "w"), indent=1)
            op.report(out, f"N={N} ({time.time() - t0:.0f}s)", ref="hill_ack", vs=["csm_ack", "csm_rsrp", "csm_rsrpq1", "rfocus", "hill_rsrp", "hill_rsrpq1", "csi_g"])
            sys.stdout.flush()
