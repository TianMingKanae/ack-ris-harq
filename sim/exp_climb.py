"""C6 second half, climb speed against G. CBG hill climbing never stops (P = T), fixed parameters
(m = 2, delta = 0.1, decay = 0.02: the G = 4 default tuned values), adopt pick and merge; mean SNR gain of the incumbent
over random after t slots, 200 channels. TB-level feedback (G = 1 search on a 4-CB TB) as the reference.
results/climb.json"""
import sys, json, itertools
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import o5lib2 as o
import o5par2 as op

CP = [25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000]
if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 14
    cfg = o.cfg_of()
    keys, jobs = [], []
    for G, a in itertools.product((2, 4, 8), ("pick", "merge")):
        keys.append(f"G{G} {a}"); jobs.append(("cbg", cfg, 101, dict(method="hill", G=G, fb="cbg", m=2, P=3000, delta=0.1, decay=0.02, adopt=a, curve=CP), 118))
    for G in (1, 4):
        keys.append(f"G{G} tb"); jobs.append(("cbg", cfg, 101, dict(method="hill", G=G, fb="tb", m=2, P=3000, delta=0.1, decay=0.02, curve=CP), 118))
    with op.pool(nw) as p:
        res = p.map(op._job, jobs, chunksize=1)
    out = {}
    print("slots      " + " ".join(f"{c:6d}" for c in CP))
    for k, r in zip(keys, res):
        m = np.nanmean(r["curve"], 0); out[k] = m.tolist()
        print(f"{k:10s} " + " ".join(f"{v:6.1f}" for v in m))
    json.dump(dict(slots=CP, curves=out), open("results/climb.json", "w"), indent=1)
