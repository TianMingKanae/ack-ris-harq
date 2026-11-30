"""in exp_cbg_n256csm the csm_ack_tb winner moved to rho = 0.025, the new lower edge. Extend rho further
(0.05 .. 0.005) for csm_ack_tb only, same q_L / P grid, paired with the stored hill_ack_cbg / hill_ack_tb.
results/cbg_n256csm2.json, per-channel goodput in results/perchannel/cbg_n256csm2.npz."""
import sys, time, json, itertools
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import o5lib2 as o
import o5par2 as op
from exp_cbg import PC
from exp_cbg_n256csm import B, QL

RHO = (0.05, 0.025, 0.01, 0.005)

if __name__ == "__main__":
    st = json.load(open("results/cbg_G4_N_256.json"))["res"]
    fix = lambda kw: {k: (int(v) if k in ("m", "P", "G") else v) for k, v in kw.items()}
    fam = {"hill_ack_cbg": [("cbg", fix(st["hill_ack_cbg"]["kw"]), {})], "hill_ack_tb": [("cbg", fix(st["hill_ack_tb"]["kw"]), {})],
           "csm_ack_tb": [B(4, "tb", method="csm", qL=q, P=p, rho=r) for q, p, r in itertools.product(QL, PC, RHO)]}
    t0 = time.time(); cfg = o.cfg_of(N=256)
    with op.pool() as p:
        out = op.tune_eval(p, cfg, fam)
    np.savez_compressed("results/perchannel/cbg_n256csm2.npz", **{n: r["gp"] for n, r in out.items()})
    h = out["hill_ack_cbg"]["gp"]; ht = out["hill_ack_tb"]["gp"]
    res = {n: dict(mean=float(r["gp"].mean()), ci=float(o.ci(r["gp"])[1]), diff=list(map(float, o.ci(r["gp"] - h))),
                   diff_tb=list(map(float, o.ci(r["gp"] - ht))),
                   kw={k: v for k, v in r["kw"].items() if k in ("qL", "P", "rho", "m", "delta", "decay", "adopt")})
           for n, r in out.items()}
    json.dump(dict(case="G4 N=256 csm_ack_tb rho extension", res=res), open("results/cbg_n256csm2.json", "w"), indent=1)
    print(f"== N=256 csm_ack_tb rho extension ({time.time() - t0:.0f}s)")
    for n, r in res.items():
        print(f"  {n:13s} {r['mean']:.3f} ± {r['ci']:.3f}  minus hill_ack_cbg {r['diff'][0]:+.3f} ± {r['diff'][1]:.3f}"
              f"  minus hill_ack_tb {r['diff_tb'][0]:+.3f} ± {r['diff_tb'][1]:.3f}  {r['kw']}")
