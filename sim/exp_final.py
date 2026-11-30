"""system specification around the ACK hill climber. Every family tuned on 200 channels (seed 101), evaluated on
1000 fresh channels (seed 202); per-case JSON in results/. Usage: python exp_final.py [case-substring ...]"""
import sys, time, json, itertools
sys.path.insert(0, ".")
import numpy as np
import o5lib2 as o
import o5par2 as op
S = lambda co=None, **k: ("search", k, co or {})
R = lambda co=None, **k: ("run", k, co or {})
P_, Q_, RH = (128, 256, 512, 1024), (0.1, 0.3, 0.5, 0.7), (1.0, 0.25, 0.1)


def fname(title):
    """Result file of a case; + and - kept as p and m so that e.g. +5 dB and -5 dB do not collide."""
    t = title.replace("+", "p").replace("-", "m")
    return "results/" + "".join(ch if ch.isalnum() else "_" for ch in t) + ".json"


def families(N):
    return {
        "fixed": [R(learn=False)],
        "hop": [R(learn=False, base="hop", qL=q) for q in Q_],
        "csm_ack": [R(learn=True, qL=q, retx="rescue", P=p, rho=r) for p in P_ for q in Q_ for r in RH],
        "rms_ack": [S(m=N, P=p, delta=dl, decay=dc) for p in P_ for dl in (0.05, 0.1, 0.2, 0.4) for dc in (0.0, 0.01)],
        "hill_ack": [S(m=m, P=p, delta=dl, decay=dc) for m, p, dl, dc in itertools.product((1, 2, 3, 4), P_ + (3000,),
                     (0.05, 0.1, 0.2), (0.0025, 0.005, 0.01, 0.02, 0.05))],
        "csm_rsrp": [R(learn=True, qL=q, retx="rescue", stat="rsrp", P=p, rho=r) for p in P_ for q in Q_ for r in RH],
        "csm_rsrpq1": [R(dict(rsrp_sigma=1.0), learn=True, qL=q, retx="rescue", stat="rsrpq", P=p, rho=r) for p in P_ for q in Q_ for r in RH],
        "rfocus": [R(learn=True, qL=q, retx="rescue", stat="vote", P=p, rho=r) for p in P_ for q in Q_ for r in RH],
        "rms_rsrp": [R(learn=True, qL=q, retx="rescue", stat="rsrp", est="rms", P=p) for p in P_ for q in Q_],
        "hill_rsrp": [S(m=m, P=p, comparator="rsrp") for m, p in itertools.product((1, 2, 4), (256, 512, 1024, 2048, 3000))],
        "hill_rsrpq1": [S(dict(rsrp_sigma=1.0), m=m, P=p, comparator="rsrpq", hyst=hy)
                        for m, p, hy in itertools.product((1, 2, 4, 8), (256, 512, 1024, 2048, 3000), (0.0, 0.5, 1.0, 2.0, 3.0))],
        "csi": [R(learn=False, base="csi")],
    }


CASES = [("default", {}), ("no direct link", dict(beta0=0.0)), ("ACK errors 1%/0.1%", dict(e_a2n=0.01, e_n2a=0.001)),
         ("ACK errors 10%/1%", dict(e_a2n=0.1, e_n2a=0.01)), ("256QAM MCS table", dict(mcs=o.MCS_256)),
         ("N=32", dict(N=32)), ("N=128", dict(N=128)), ("snr0=-6 dB", dict(snr0=0.25)), ("snr0=+4 dB", dict(snr0=2.5)),
         ("n=100", dict(n_cu=100)), ("n=2000", dict(n_cu=2000)), ("T=1500", dict(T_tot=1500)), ("T=6000", dict(T_tot=6000)),
         ("beta0=0.3", dict(beta0=0.3)), ("beta0=3", dict(beta0=3.0)),
         ("AR(1) tau=30000", dict(tau_c=30000)), ("AR(1) tau=10000", dict(tau_c=10000)), ("AR(1) tau=3000", dict(tau_c=3000)),
         ("AR(1) tau=1000", dict(tau_c=1000)), ("delay D=4", dict(delay=4)), ("delay D=8", dict(delay=8)),
         ("Rician K=1", dict(rician=1.0)), ("Rician K=10", dict(rician=10.0)), ("K=2 phases", dict(K=2)), ("K=8 phases", dict(K=8)),
         ("first rate +5 dB", dict(r0_off_db=5.0)), ("first rate -5 dB", dict(r0_off_db=-5.0)), ("OLLA step d=0.25", dict(d=0.25)),
         ("OLLA step d=1.0", dict(d=1.0))]

if __name__ == "__main__":
    sel = sys.argv[1:]
    cases = [c for c in CASES if not sel or any(s in c[0] for s in sel)]
    with op.pool() as p:
        for title, kw in cases:
            t0 = time.time(); cfg = o.cfg_of(**kw)
            if cfg["T_tot"] != 3000:
                fam = families(cfg["N"])
                for k in ("hill_ack", "hill_rsrp", "hill_rsrpq1"):
                    fam[k] = [(a, dict(b, P=min(b["P"], cfg["T_tot"])), c) for a, b, c in fam[k]]
            else:
                fam = families(cfg["N"])
            out = op.tune_eval(p, cfg, fam)
            op.report(out, f"{title} ({time.time() - t0:.0f}s)", ref="hill_ack",
                      vs=["csm_ack", "csm_rsrp", "csm_rsrpq1", "rfocus", "hill_rsrp", "hill_rsrpq1"])
            js = {n: dict(mean=float(r["gp"].mean()), ci=float(o.ci(r["gp"])[1]), fdb=float(r["fdb"].mean()), drop=float(r["drop"]),
                          tpp=float(r["tpp"]), kw={k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in r["kw"].items()},
                          bins=[float(x) for x in r["bins"]]) for n, r in out.items()}
            js["_diff_vs_hill"] = {n: list(map(float, o.ci(out["hill_ack"]["gp"] - r["gp"]))) for n, r in out.items() if n != "hill_ack"}
            fn = fname(title)
            json.dump(dict(case=title, cfg={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in kw.items()}, res=js), open(fn, "w"), indent=1)
            sys.stdout.flush()
