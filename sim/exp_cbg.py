"""CBG-level HARQ feedback experiments (system specification, checklist C1-C7).
Same protocol as before: every family tuned on 200 channels (seed 101), evaluated on 1000 (seed 202), paired CIs
against the proposed hill_ack_cbg. results/cbg_<case>.json.
  python exp_cbg.py check          C1: G = 1 must reproduce the stored default-case results
  python exp_cbg.py [case ...]     C2-C4, C7 (case names below; default: all)"""
import sys, time, json, itertools
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import o5lib2 as o
import o5par2 as op
from exp_final import fname
from exp_supp import summ

B = lambda G, fb, **kw: ("cbg", dict(kw, G=G, fb=fb), {})
# One grid per parameter, shared by both feedback modes (v2, 11-30 night: the first run had unequal grids, see system specification)
PA = (32, 64, 128, 256, 512, 1024, 3000)          # probe budget (3000 = never stop)
PC = PA[:-1]                                      # CSM probe budget
MA = (1, 2, 3, 4, 8); DL = (0.05, 0.1, 0.2); DC = (0.0025, 0.005, 0.01, 0.02, 0.05, 0.1)


def families(G, N=64):
    MA = (1, 2, 3, 4, 8) if N <= 64 else (2, 4, 8, 16, 32)   # m grid scales with N (N = 256 chose the edge m = 8 with the small grid)
    MR = (1, 2, 4, 8) if N <= 64 else (2, 4, 8, 16, 32)
    f = {
        "fixed": [B(G, "tb", method="fixed")],
        "csi": [B(G, "tb", method="csi")],
        "csi_g": [B(G, "tb", method="csi_g")],
        "hill_ack_cbg": [B(G, "cbg", method="hill", m=m, P=p, delta=dl, decay=dc, adopt=a)
                         for m, p, dl, dc, a in itertools.product(MA, PA, DL, DC, ("pick", "merge"))],
        "hill_ack_tb": [B(G, "tb", method="hill", m=m, P=p, delta=dl, decay=dc) for m, p, dl, dc in itertools.product(MA, PA, DL, DC)],
    }
    for fb in ("cbg", "tb"):
        f["csm_ack_" + fb] = [B(G, fb, method="csm", qL=q, P=p, rho=r) for q, p, r in itertools.product((0.1, 0.3, 0.5, 0.7), PC, (1.0, 0.25, 0.1))]
        f["csm_rsrp_" + fb] = [B(G, fb, method="csm", stat="rsrp", qL=q, P=p, rho=r) for q, p, r in itertools.product((0.1, 0.3, 0.5), PC, (1.0, 0.25, 0.1))]
    for fb in ("cbg", "tb"):
        cs = (False, True) if fb == "cbg" else (False,)
        f["hill_rsrpq1_" + fb] = [B(G, fb, method="hill", comparator="rsrpq", m=m, P=p, hyst=h, ctrl=c)
                                  for m, p, h, c in itertools.product(MR, PA, (0.0, 0.5, 1.0, 2.0), cs)]
        f["hill_rsrp_" + fb] = [B(G, fb, method="hill", comparator="rsrp", m=m, P=p, ctrl=c) for m, p, c in itertools.product(MR[:3] if N <= 64 else MR, PA, cs)]
    return {k: f[k] for k in ("fixed", "csi", "csi_g", "hill_ack_cbg", "hill_ack_tb", "csm_ack_cbg", "csm_ack_tb", "csm_rsrp_cbg",
                              "csm_rsrp_tb", "hill_rsrpq1_cbg", "hill_rsrpq1_tb", "hill_rsrp_cbg", "hill_rsrp_tb")}


CASES = [("G4 default", 4, {}), ("G2", 2, {}), ("G8", 8, {}),
         ("G4 tau=3000", 4, dict(tau_c=3000)), ("G4 tau=1000", 4, dict(tau_c=1000)),
         ("G4 D=4", 4, dict(delay=4)), ("G4 D=8", 4, dict(delay=8)),
         ("G4 no direct link", 4, dict(beta0=0.0)), ("G4 ACK errors 1%/0.1%", 4, dict(e_a2n=0.01, e_n2a=0.001)),
         ("G4 ACK errors 10%/1%", 4, dict(e_a2n=0.1, e_n2a=0.01)),
         ("G4 256QAM", 4, dict(mcs=o.MCS_256)), ("G4 n=100", 4, dict(n_cu=100)), ("G4 N=256", 4, dict(N=256))]


def check(p):
    """C1: G = 1 with the stored default-case parameters, evaluation set only."""
    d = json.load(open(fname("default")))["res"]
    kw = lambda n: {k: (int(v) if k in ("m", "P") else v) for k, v in d[n]["kw"].items()}
    h, c, q, cr = kw("hill_ack"), kw("csm_ack"), kw("hill_rsrpq1_stored"), kw("csm_rsrp")
    fam = {"fixed": [B(1, "tb", method="fixed")], "csi": [B(1, "tb", method="csi")], "csi_g": [B(1, "tb", method="csi_g")],
           "hill_ack": [B(1, "tb", method="hill", m=h["m"], P=h["P"], delta=h["delta"], decay=h["decay"])],
           "csm_ack": [B(1, "tb", method="csm", qL=c["qL"], P=c["P"], rho=c["rho"])],
           "hill_rsrpq1_stored": [B(1, "tb", method="hill", comparator="rsrpq", m=q["m"], P=q["P"], hyst=q["hyst"])],
           "csm_rsrp": [B(1, "tb", method="csm", stat="rsrp", qL=cr["qL"], P=cr["P"], rho=cr["rho"])]}
    out = op.tune_eval(p, o.cfg_of(), fam)
    for n, r in out.items():
        m_, h_ = o.ci(r["gp"])
        print(f"  {n:20s} cbg-sim {m_:.3f} ± {h_:.3f}   stored {d[n]['mean']:.3f} ± {d[n]['ci']:.3f}   diff {m_ - d[n]['mean']:+.3f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    with op.pool() as p:
        if args == ["check"]:
            check(p); sys.exit()
        for title, G, kw in CASES:
            if args and not any(a == title for a in args):
                continue
            t0 = time.time(); cfg = o.cfg_of(**kw)
            out = op.tune_eval(p, cfg, families(G, cfg["N"]))
            h = out["hill_ack_cbg"]["gp"]; hr = out["hill_ack_cbg"]["gpr"]
            res = {}
            for n, r in out.items():
                res[n] = dict(summ(r), diff=list(map(float, o.ci(h - r["gp"]))), gpr=float(r["gpr"].mean()),
                              diff_r=list(map(float, o.ci(hr - r["gpr"]))), probe_nack=float(r.get("probe_nack", 0.0)))
            json.dump(dict(case=title, G=G, cfg=kw if "mcs" not in kw else dict(kw, mcs="256QAM"), res=res),
                      open("results/cbg_" + "".join(ch if ch.isalnum() else "_" for ch in title) + ".json", "w"), indent=1)
            print(f"== {title} ({time.time() - t0:.0f}s)")
            for n, r in res.items():
                kk = {k: v for k, v in r["kw"].items() if k not in ("G", "fb", "method")}
                print(f"  {n:16s} {r['mean']:5.2f} ± {r['ci']:.2f}  per-res {r['gpr']:5.2f}  final {r['fdb']:5.1f} dB  "
                      f"cbg-this {r['diff'][0]:+.2f} ± {r['diff'][1]:.2f}  {kk}")
            sys.stdout.flush()
