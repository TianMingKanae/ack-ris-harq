"""E17, the reviewer risk "learn the channel from the ACKs, then optimize".
csm_ack_map: the same random-configuration ACK probing as csm_ack (OLLA at q_L, rescue retransmissions), but the final
configuration is the MAP fit of the cascaded channel to the probe ACKs under the exact FBL model and the true
large-scale prior (o5lib2.fit_map). Tuned over P x q_L x rho with the usual protocol (200 channels seed 101, 1000
channels seed 202); hill_ack and csm_ack are rerun with their stored default-protocol parameters so the differences
are paired. results/e17_<case>.json.  python exp_e17.py [case-substring ...] [--workers n]"""
import sys, time, json, itertools
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import o5lib2 as o
import o5par2 as op
from exp_final import fname, CASES

R = lambda co=None, **k: ("run", k, co or {})
S = lambda co=None, **k: ("search", k, co or {})
SEL = ("default", "no direct link", "N=32", "n=2000", "T=6000", "snr0=+4 dB", "N=128", "256QAM MCS table")


def stored(title, n):
    d = json.load(open(fname(title)))["res"][n]["kw"]
    return {k: (int(v) if k in ("m", "P") else v) for k, v in d.items()}


def fam(title, cfg):
    ps = (128, 256, 512, 1024) + ((2048,) if cfg["T_tot"] >= 6000 else ())
    h, c = stored(title, "hill_ack"), stored(title, "csm_ack")
    c["learn"] = True
    return {"hill_ack": [S(**h)], "csm_ack": [R(**c)],
            "csm_ack_map": [R(learn=True, qL=q, retx="rescue", est="map", P=p, rho=r)
                            for p, q, r in itertools.product(ps, (0.1, 0.3, 0.5, 0.7), (1.0, 0.25, 0.1))]}


if __name__ == "__main__":
    a = sys.argv[1:]; nw = op.WORKERS
    if "--workers" in a:
        i = a.index("--workers"); nw = int(a[i + 1]); a = a[:i] + a[i + 2:]
    titles = [t for t in SEL if not a or any(s in t for s in a)]
    kws = dict(CASES)
    with op.pool(nw) as p:
        for title in titles:
            t0 = time.time(); kw = kws[title]; cfg = o.cfg_of(**kw)
            out = op.tune_eval(p, cfg, fam(title, cfg))
            st = json.load(open(fname(title)))["res"]
            res = {}
            for n, r in out.items():
                res[n] = dict(mean=float(r["gp"].mean()), ci=float(o.ci(r["gp"])[1]), fdb=float(r["fdb"].mean()),
                              kw={k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in r["kw"].items()},
                              stored_mean=float(st[n]["mean"]) if n in st else None)
            res["_map_minus_hill"] = list(map(float, o.ci(out["csm_ack_map"]["gp"] - out["hill_ack"]["gp"])))
            res["_map_minus_csm"] = list(map(float, o.ci(out["csm_ack_map"]["gp"] - out["csm_ack"]["gp"])))
            json.dump(dict(case=title, res=res), open("results/e17_" + fname(title).split("/")[-1], "w"), indent=1)
            print(f"== {title} ({time.time() - t0:.0f}s)")
            for n in ("hill_ack", "csm_ack", "csm_ack_map"):
                r = res[n]
                print(f"  {n:12s} {r['mean']:5.2f} ± {r['ci']:.2f} (stored {r['stored_mean']})  final {r['fdb']:5.1f} dB  {r['kw']}")
            print(f"  map - hill {res['_map_minus_hill'][0]:+.2f} ± {res['_map_minus_hill'][1]:.2f}   "
                  f"map - csm {res['_map_minus_csm'][0]:+.2f} ± {res['_map_minus_csm'][1]:.2f}")
            sys.stdout.flush()
