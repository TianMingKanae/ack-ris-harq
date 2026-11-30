"""at N = 256 csm_ack_cbg chose q_L = 0.7 and rho = 0.1, both grid edges.
Re-tune csm_ack_cbg / csm_ack_tb over an extended grid (q_L up to 0.9, rho down to 0.025) and pair the winners with the
stored hill_ack_cbg / hill_ack_tb selections on the same 1000 evaluation channels. results/cbg_n256csm.json, per-channel
goodput in results/perchannel/cbg_n256csm.npz."""
import sys, time, json, itertools
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import o5lib2 as o
import o5par2 as op
from exp_cbg import PC

B = lambda G, fb, **kw: ("cbg", dict(kw, G=G, fb=fb), {})
QL = (0.1, 0.3, 0.5, 0.7, 0.8, 0.9); RHO = (1.0, 0.25, 0.1, 0.05, 0.025)

if __name__ == "__main__":
    st = json.load(open("results/cbg_G4_N_256.json"))["res"]
    fix = lambda kw: {k: (int(v) if k in ("m", "P", "G") else v) for k, v in kw.items()}
    fam = {"hill_ack_cbg": [("cbg", fix(st["hill_ack_cbg"]["kw"]), {})], "hill_ack_tb": [("cbg", fix(st["hill_ack_tb"]["kw"]), {})]}
    for fb in ("cbg", "tb"):
        fam["csm_ack_" + fb] = [B(4, fb, method="csm", qL=q, P=p, rho=r) for q, p, r in itertools.product(QL, PC, RHO)]
    t0 = time.time(); cfg = o.cfg_of(N=256)
    with op.pool() as p:
        out = op.tune_eval(p, cfg, fam)
    np.savez_compressed("results/perchannel/cbg_n256csm.npz", **{n: r["gp"] for n, r in out.items()})
    h = out["hill_ack_cbg"]["gp"]
    res = {n: dict(mean=float(r["gp"].mean()), ci=float(o.ci(r["gp"])[1]), diff=list(map(float, o.ci(r["gp"] - h))),
                   stored=st[n]["mean"], kw={k: v for k, v in r["kw"].items() if k in ("qL", "P", "rho", "m", "delta", "decay", "adopt")})
           for n, r in out.items()}
    json.dump(dict(case="G4 N=256 csm grid extension", res=res), open("results/cbg_n256csm.json", "w"), indent=1)
    print(f"== N=256 csm extension ({time.time() - t0:.0f}s)")
    for n, r in res.items():
        print(f"  {n:13s} {r['mean']:.3f} ± {r['ci']:.3f} (stored {r['stored']:.3f})  minus hill_ack_cbg {r['diff'][0]:+.3f} ± {r['diff'][1]:.3f}  {r['kw']}")
