"""parallel tune/evaluate for o5lib2 (14 workers, one BLAS thread each).
A family is a list of (kind, kw, cfg_over): kind 'run' -> o5lib2.run, 'search' -> o5lib2.run_search."""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import itertools
import numpy as np
from multiprocessing import Pool
import o5lib2 as o

WORKERS = 14
_cache = {}


def _key(cfg, seed):
    return seed, tuple(sorted((k, tuple(v.tolist()) if hasattr(v, "tolist") else v) for k, v in cfg.items()))


def _job(args):
    kind, cfg, env_seed, kw, seed = args
    ecfg = {k: cfg[k] for k in ("N", "K", "n_ch", "beta0", "beta1", "snr0", "rician", "r0_off_db")}
    k = _key(ecfg, env_seed)
    if k not in _cache:
        _cache[k] = o.make_env(cfg, env_seed)
    if kind == "cbg":
        import o5cbg
        f = o5cbg.run_cbg
    else:
        f = o.run if kind == "run" else o.run_search
    return f(cfg, _cache[k], seed=seed, **kw)


def pool(n=WORKERS):
    return Pool(n)


def families(N, ps=(128, 256, 512, 1024), qs=(0.1, 0.3, 0.5, 0.7), rhos=(1.0, 0.25, 0.1)):
    P_, Q_, R_ = list(ps), list(qs), list(rhos)
    run = lambda **k: ("run", k, {})
    fam = {
        "fixed": [run(learn=False)],
        "hop": [run(learn=False, base="hop", qL=q) for q in Q_],
        "ack10": [run(learn=True, qL=0.1, retx="hop", P=p, rho=r) for p in P_ for r in R_],
        "la_rescue": [run(learn=True, qL=q, retx="rescue", P=p, rho=r) for p in P_ for q in Q_ for r in R_],
        "rms_ack": [("search", dict(m=N, P=p, delta=dl, decay=dc), {}) for p in P_ for dl in (0.05, 0.1, 0.2, 0.4) for dc in (0.0, 0.01)],
        "hill_ack": [("search", dict(m=m, P=p, delta=dl, decay=dc), {}) for m in (1, 2, 4, 8) for p in (512, 1024, 2048, 2999)
                     for dl in (0.02, 0.05, 0.1, 0.2) for dc in (0.0, 0.01)],
        "csm_rsrp": [run(learn=True, qL=q, retx="rescue", stat="rsrp", P=p, rho=r) for p in P_ for q in Q_ for r in R_],
        "csm_rsrpq1": [("run", dict(learn=True, qL=q, retx="rescue", stat="rsrpq", P=p, rho=r), dict(rsrp_sigma=1.0))
                       for p in P_ for q in Q_ for r in R_],
        "rfocus": [run(learn=True, qL=q, retx="rescue", stat="vote", P=p, rho=r) for p in P_ for q in Q_ for r in R_],
        "rms_rsrp": [run(learn=True, qL=q, retx="rescue", stat="rsrp", est="rms", P=p) for p in P_ for q in Q_],
        "csi": [run(learn=False, base="csi")],
    }
    return fam


def tune_eval(p, cfg, fam, tune_seed=101, eval_seed=202, n_eval=1000):
    names, jobs = [], []
    for n, grid in fam.items():
        for kind, kw, co in grid:
            c = dict(cfg); c.update(co)
            names.append((n, kind, kw, co)); jobs.append((kind, c, tune_seed, kw, tune_seed + 17))
    res = p.map(_job, jobs, chunksize=1)
    best = {}
    for (n, kind, kw, co), r in zip(names, res):
        s = r["gp"].mean()
        if n not in best or s > best[n][0]:
            best[n] = (s, kind, kw, co)
    order = list(fam.keys()); ej = []
    for n in order:
        _, kind, kw, co = best[n]
        c = dict(cfg); c.update(co); c["n_ch"] = n_eval
        ej.append((kind, c, eval_seed, kw, eval_seed + 17))
    ev = p.map(_job, ej, chunksize=1)
    out = {}
    for n, r in zip(order, ev):
        r["kw"] = best[n][2]; out[n] = r
    return out


def report(out, title, ref="la_rescue", vs=("ack10", "hill_ack", "csm_rsrp", "csm_rsrpq1")):
    print(f"== {title}")
    for n, r in out.items():
        m, h = o.ci(r["gp"])
        kw = {k: v for k, v in r["kw"].items() if k in ("P", "qL", "rho", "m", "delta", "decay")}
        print(f"  {n:11s} {m:5.2f} ± {h:4.2f}  final {r['fdb'].mean():5.1f} dB  drop {100 * r['drop']:4.2f}%  tx/pkt {r['tpp']:.2f}  {kw}")
    for a in [ref] + [x for x in ("hill_ack",) if x != ref]:
        for b in vs:
            if b == a or a not in out or b not in out:
                continue
            m, h = o.ci(out[a]["gp"] - out[b]["gp"])
            print(f"  {a} - {b}: {m:+.2f} ± {h:.2f} (ratio {out[a]['gp'].mean() / out[b]['gp'].mean():.3f})")
