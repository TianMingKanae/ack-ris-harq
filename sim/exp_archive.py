"""archive aligned per-channel goodput for every stored selection, so every paired
interval can be rebuilt independently. Each stored winner (kw) is re-run on the evaluation set (1000 channels, env seed
202, run seed 219, as op.tune_eval) and its mean is checked against the stored mean.
Covers: G = 1 suite (exp_final + exp_supp, N_256), CBG suite (cbg_*.json), E17 (e17_*.json).
Not covered: abl_*.json (ablation files store differences only, no kw).
Output: results/perchannel/<json name>.npz (one array per family), results/perchannel/ARCHIVE_CHECK.md."""
import sys, json, glob, os, time
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import o5lib2 as o
import o5par2 as op
from exp_final import fname

SEARCH = ("hill_ack", "rms_ack", "hill_rsrp", "hill_rsrpq1", "hill_rsrp_stored", "hill_rsrpq1_stored")
SIG1 = ("csm_rsrpq1", "hill_rsrpq1", "hill_rsrpq1_stored")


def cfg_kw(c):
    c = dict(c or {})
    if "mcs" in c:
        c["mcs"] = o.MCS_256 if isinstance(c["mcs"], str) else np.asarray(c["mcs"])
    return c


def clean(kw):
    out = {}
    for k, v in kw.items():
        if k in ("m", "P", "G"):
            v = int(v)
        elif k in ("learn", "pair", "ctrl"):
            v = bool(v)
        out[k] = v
    return out


def jobs_of(path):
    d = json.load(open(path)); base = os.path.basename(path)
    if base.startswith("cbg_"):
        from exp_cbg import CASES
        kw = dict({t: k for t, _, k in CASES}[d["case"]])
        return [(n, ("cbg", cfg_kw(kw), clean(r["kw"]), {}), r["mean"]) for n, r in d["res"].items() if isinstance(r, dict) and "kw" in r]
    if base.startswith("e17_"):
        kw = json.load(open(fname(d["case"]))).get("cfg", {})
    else:
        kw = d.get("cfg", {})
    out = []
    for n, r in d["res"].items():
        if n.startswith("_") or not isinstance(r, dict) or "kw" not in r:
            continue
        kind = "search" if n in SEARCH else "run"
        out.append((n, (kind, cfg_kw(kw), clean(r["kw"]), dict(rsrp_sigma=1.0) if n in SIG1 else {}), r["mean"]))
    return out


if __name__ == "__main__":
    files = sorted(f for f in glob.glob("results/*.json")
                   if not os.path.basename(f).startswith(("abl_", "cbg_abl", "cbg_iso", "cbg_n256", "climb", "curves", "delay.", "diag", "theory", "transfer")))
    plan = []
    for f in files:
        try:
            for n, spec, mean in jobs_of(f):
                plan.append((f, n, spec, mean))
        except Exception as e:
            print(f"  skip {f}: {e!r}")
    jobs = []
    for f, n, (kind, kw, rkw, co), _ in plan:
        c = o.cfg_of(**kw); c.update(co); c["n_ch"] = 1000
        jobs.append((kind, c, 202, rkw, 219))
    t0 = time.time()
    with op.pool() as p:
        res = p.map(op._job, jobs, chunksize=1)
    rows, per = [], {}
    for (f, n, _, mean), r in zip(plan, res):
        per.setdefault(f, {})[n] = r["gp"]
        rows.append((os.path.basename(f), n, float(r["gp"].mean()), mean))
    for f, arrs in per.items():
        np.savez_compressed("results/perchannel/" + os.path.basename(f).replace(".json", ".npz"), **arrs)
    bad = [x for x in rows if abs(x[2] - x[3]) > 1e-9]
    with open("results/perchannel/ARCHIVE_CHECK.md", "w", encoding="utf-8") as fh:
        fh.write(f"# Per-channel archive check ({len(rows)} selections, {len(per)} files, {time.time() - t0:.0f}s)\n\n")
        fh.write(f"Replayed mean equals stored mean (|diff| <= 1e-9) for {len(rows) - len(bad)} of {len(rows)}.\n\n")
        fh.write("| file | family | replay | stored | diff |\n|---|---|---|---|---|\n")
        for a, n, m, s in rows:
            fh.write(f"| {a} | {n} | {m:.10f} | {s:.10f} | {m - s:+.2e} |\n")
    print(f"archive: {len(rows)} selections, {len(bad)} mismatches ({time.time() - t0:.0f}s)")
    for x in bad:
        print("  MISMATCH", x)
