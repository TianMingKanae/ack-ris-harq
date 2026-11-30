"""E3 parameter transfer. Every method runs in every case with the parameters tuned in the DEFAULT case (no
per-case tuning); paired CIs of the transferred hill climber against (a) the transferred baselines and (b) the baselines
re-tuned per case (conservative: our method untuned, theirs tuned). results/transfer.json."""
import sys, time, json
sys.path.insert(0, ".")
import numpy as np
import o5lib2 as o
import o5par2 as op
from exp_final import CASES, fname
from exp_supp import ints, summ

NAMES = ("hill_ack", "csm_ack", "csm_rsrp", "rfocus", "hill_rsrpq1", "hill_rsrp")
J = lambda t: json.load(open(fname(t)))["res"]

if __name__ == "__main__":
    d0 = J("default")
    fam0 = {}
    for n in NAMES:
        kw = ints(d0[n]["kw"])
        kind = "search" if ("m" in kw) else "run"
        co = dict(rsrp_sigma=1.0) if n == "hill_rsrpq1" else {}
        fam0[n + "_tr"] = [(kind, kw, co)]
    print({k: v[0][1] for k, v in fam0.items()})
    allres = {}
    with op.pool() as p:
        for title, kw in CASES:
            t0 = time.time(); cfg = o.cfg_of(**kw)
            fam = {k: [(a, dict(b, P=min(b["P"], cfg["T_tot"])) if "P" in b else b, c) for a, b, c in v] for k, v in fam0.items()}
            fam["hill_ack_tuned"] = [("search", ints(J(title)["hill_ack"]["kw"]), {})]
            out = op.tune_eval(p, cfg, fam)
            h = out["hill_ack_tr"]["gp"]
            res = {n: dict(summ(r), diff=list(map(float, o.ci(h - r["gp"])))) for n, r in out.items()}
            tuned = J(title)
            res["_vs_tuned"] = {n: [res["hill_ack_tr"]["mean"] - tuned[n]["mean"]] for n in NAMES if n in tuned}
            allres[title] = res
            line = "  ".join(f"{n[:-3] if n.endswith('_tr') else n} {r['mean']:.2f}" for n, r in res.items() if not n.startswith("_"))
            print(f"== {title} ({time.time() - t0:.0f}s) {line}")
            print("   tr-hill minus tuned baselines: " + "  ".join(f"{n} {v[0]:+.2f}" for n, v in res["_vs_tuned"].items()))
            sys.stdout.flush()
            json.dump(allres, open("results/transfer.json", "w"), indent=1)
