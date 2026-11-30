"""C5 ablation of CBG hill climbing. Each variant is tuned on its own grid (m, P, delta, decay) with
the usual protocol, so a difference cannot come from parameters tuned for another variant. Variants: adoption rule
(pick one accepted candidate / merge all accepted changes) x control CBG (off / on), plus TB-level feedback (all CBGs
carry one candidate, the G = 1 search on a G-CBG TB). results/cbg_abl_<case>.json."""
import sys, time, json, itertools
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import o5lib2 as o
import o5par2 as op
from exp_cbg import B, CASES

GRID = list(itertools.product((1, 2, 3, 4), (128, 256, 512, 3000), (0.05, 0.1, 0.2), (0.005, 0.01, 0.02, 0.05, 0.1)))
SEL = ("G4 default", "G2", "G8", "G4 tau=1000")


def fam(G):
    f = {}
    for a, c in itertools.product(("pick", "merge"), (False, True)):
        f[f"{a}{'+ctrl' if c else ''}"] = [B(G, "cbg", method="hill", m=m, P=p, delta=dl, decay=dc, adopt=a, ctrl=c) for m, p, dl, dc in GRID]
    f["tb"] = [B(G, "tb", method="hill", m=m, P=p, delta=dl, decay=dc) for m, p, dl, dc in GRID]
    return f


if __name__ == "__main__":
    a = sys.argv[1:]
    cases = [c for c in CASES if c[0] in SEL and (not a or any(s == c[0] for s in a))]
    with op.pool() as p:
        for title, G, kw in cases:
            t0 = time.time(); out = op.tune_eval(p, o.cfg_of(**kw), fam(G))
            ref = out["merge"]["gp"]; res = {}
            for n, r in out.items():
                res[n] = dict(mean=float(r["gp"].mean()), ci=float(o.ci(r["gp"])[1]), gpr=float(r["gpr"].mean()), fdb=float(r["fdb"].mean()),
                              kw={k: v for k, v in r["kw"].items() if k in ("m", "P", "delta", "decay")},
                              diff_vs_merge=list(map(float, o.ci(r["gp"] - ref))))
            json.dump(dict(case=title, G=G, res=res), open("results/cbg_abl_" + "".join(ch if ch.isalnum() else "_" for ch in title) + ".json", "w"), indent=1)
            print(f"== {title} ({time.time() - t0:.0f}s)")
            for n, r in res.items():
                print(f"  {n:11s} {r['mean']:5.2f} ± {r['ci']:.2f}  per-res {r['gpr']:5.2f}  final {r['fdb']:5.1f} dB  "
                      f"vs merge {r['diff_vs_merge'][0]:+.2f} ± {r['diff_vs_merge'][1]:.2f}  {r['kw']}")
            sys.stdout.flush()
