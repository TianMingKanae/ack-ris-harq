"""E4 learning curves (SNR gain of the current estimate versus number of probes, 1000 channels, T = 6000)
and the probe NACK-target check for the ACK hill climber (measured probe NACK rate versus delta / (delta + decay))."""
import sys, json
sys.path.insert(0, ".")
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
import o5lib2 as o
CPS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
JOBS = {
    "hill_ack": ("search", dict(m=4, P=2048, delta=0.1, decay=0.005)),
    "hill_ack m2": ("search", dict(m=2, P=2048, delta=0.1, decay=0.01)),
    "hill_rsrp": ("search", dict(m=1, P=2048, comparator="rsrp")),
    "rms_ack": ("search", dict(m=64, P=2048, delta=0.4, decay=0.0)),
    "csm_ack": ("run", dict(learn=True, qL=0.5, retx="rescue", P=2048, rho=0.1)),
    "csm_rsrp": ("run", dict(learn=True, qL=0.1, retx="rescue", stat="rsrp", P=2048, rho=0.1)),
    "rfocus": ("run", dict(learn=True, qL=0.1, retx="rescue", stat="vote", P=2048, rho=0.1)),
    "rms_rsrp": ("run", dict(learn=True, qL=0.1, retx="rescue", stat="rsrp", est="rms", P=2048)),
}


def job(a):
    name, kind, kw, cfgkw = a
    cfg = o.cfg_of(**cfgkw); env = o.make_env(cfg, 202)
    f = o.run if kind == "run" else o.run_search
    r = f(cfg, env, seed=219, curve=CPS if "curve" not in kw else None, **kw)
    return name, np.nanmean(r["curve"], 0).tolist() if r["curve"].size else None, float(r["gp"].mean()), r.get("probe_nack")


if __name__ == "__main__":
    big = dict(T_tot=6000, n_ch=1000)
    jobs = [(n, k, kw, big) for n, (k, kw) in JOBS.items()]
    qjobs = []
    for m in (2, 4):
        for q in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99):
            qjobs.append((f"q{q} m{m}", "search", dict(m=m, P=256, delta=0.1, decay=0.1 * (1 - q) / q), dict(n_ch=1000)))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        res = p.map(job, jobs + qjobs, chunksize=1)
    out = {}
    print("SNR gain (dB) of the current estimate after k probes: k = " + " ".join(map(str, CPS)))
    for n, cur, gp, pn in res[:len(jobs)]:
        print(f"  {n:12s} " + " ".join(f"{x:5.1f}" for x in cur)); out[n] = cur
    print("ACK hill climber, P = 256, delta = 0.1: target q = delta/(delta+decay) -> measured probe NACK rate, goodput")
    for n, cur, gp, pn in res[len(jobs):]:
        print(f"  {n:10s} measured {pn:.3f}  goodput {gp:.2f}"); out[n] = dict(probe_nack=pn, gp=gp)
    json.dump(out, open("results/curves_qcheck.json", "w"), indent=1)
