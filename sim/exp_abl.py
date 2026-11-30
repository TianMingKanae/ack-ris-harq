"""E2 ablation of the ACK hill climber, RSRP-quality sweep, data-phase OLLA target; results/abl_*.json.
Each variant tuned on 200 channels (seed 101), evaluated on 1000 (seed 202), paired CI vs the full method."""
import sys, time, json, itertools
sys.path.insert(0, ".")
import numpy as np
import o5lib2 as o
import o5par2 as op
from exp_final import S, R, P_, Q_, RH
from exp_supp import summ

HILL = lambda **f: [S(**dict(dict(m=m, P=p, delta=dl, decay=dc), **f)) for m, p, dl, dc in
                    itertools.product((1, 2, 3, 4), P_ + (3000,), (0.05, 0.1, 0.2), (0.0025, 0.005, 0.01, 0.02, 0.05))]


def abl(N):
    return {
        "full": HILL(),
        "no_cert_rate": [S(m=m, P=p, comparator="ack_olla", qs=qs) for m, p, qs in itertools.product((1, 2, 4), P_ + (3000,), (0.1, 0.3, 0.5, 0.7, 0.9))],
        "no_backoff": [S(m=m, P=p, delta=dl, decay=0.0) for m, p, dl in itertools.product((1, 2, 3, 4), P_ + (3000,), (0.05, 0.1, 0.2))],
        "no_rescue": HILL(rescue="cand"),
        "m_eq_N": [S(m=N, P=p, delta=dl, decay=dc) for p in P_ for dl in (0.05, 0.1, 0.2, 0.4) for dc in (0.0, 0.01)],
    }


def sigma_fams():
    f = {}
    for sg in (0.0, 0.5, 1.0, 2.0, 3.0):
        f[f"hill_rsrpq_s{sg}"] = [S(dict(rsrp_sigma=sg), m=m, P=p, comparator="rsrpq", hyst=hy, pair=pr)
                                  for m, p, hy, pr in itertools.product((1, 2, 4, 8), (256, 512, 1024, 2048), (0.0, 0.5, 1.0, 2.0), (False, True))]
        f[f"csm_rsrpq_s{sg}"] = [R(dict(rsrp_sigma=sg), learn=True, qL=q, retx="rescue", stat="rsrpq", P=p, rho=r) for p in P_ for q in Q_ for r in RH]
    f["full"] = HILL()
    return f


def qdata_fams():
    f = {}
    for qd in (0.02, 0.05, 0.1, 0.2, 0.3):
        c = dict(q_data=qd)
        f[f"csi_q{qd}"] = [R(c, learn=False, base="csi")]
        f[f"hill_q{qd}"] = [S(c, m=m, P=p, delta=0.1, decay=dc) for m, p, dc in itertools.product((2, 3, 4), (256, 512), (0.005, 0.01, 0.02))]
        f[f"csm_ack_q{qd}"] = [R(c, learn=True, qL=q, retx="rescue", P=p, rho=r) for p in (256, 512) for q in Q_ for r in RH]
        f[f"csm_rsrp_q{qd}"] = [R(c, learn=True, qL=q, retx="rescue", stat="rsrp", P=p, rho=r) for p in (256, 512) for q in Q_ for r in RH]
    f["csi_g"] = [R(learn=False, base="csi_g")]
    return f


def go(p, name, cfg, fam, ref):
    t0 = time.time()
    out = op.tune_eval(p, cfg, fam)
    h = out[ref]["gp"]
    res = {n: dict(summ(r), diff=list(map(float, o.ci(h - r["gp"])))) for n, r in out.items()}
    json.dump(res, open(f"results/abl_{name}.json", "w"), indent=1)
    print(f"== {name} ({time.time() - t0:.0f}s)")
    for n, r in res.items():
        kw = {k: v for k, v in r["kw"].items() if k in ("m", "P", "delta", "decay", "qs", "hyst", "pair", "qL", "rho")}
        print(f"  {n:18s} {r['mean']:5.2f} ± {r['ci']:.2f}  final {r['fdb']:5.1f} dB  {ref}-this {r['diff'][0]:+.2f} ± {r['diff'][1]:.2f}  {kw}")
    sys.stdout.flush()


if __name__ == "__main__":
    with op.pool() as p:
        for name, kw in (("default", {}), ("nodirect", dict(beta0=0.0)), ("tau3000", dict(tau_c=3000)), ("N128", dict(N=128))):
            cfg = o.cfg_of(**kw)
            go(p, "ablation_" + name, cfg, abl(cfg["N"]), "full")
        go(p, "sigma_default", o.cfg_of(), sigma_fams(), "full")
        go(p, "qdata_default", o.cfg_of(), qdata_fams(), "csi_g")
