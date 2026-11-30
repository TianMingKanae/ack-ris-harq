"""stronger references in every case, merged into results/<case>.json.
csi_g: full-CSI phases + genie rate (renewal-optimal for HARQ-CC with the case's feedback errors).
hill_rsrp / hill_rsrpq1: re-tuned over stored and paired (same-slot) incumbent measurements; the stored form was crippled
under time variation. The 256QAM case is re-run in full (ACK probe rate now rounded up to the next MCS; the old floor
rounding froze the certified rate). hill_ack is re-evaluated with its tuned parameters so that the new families get paired
CIs (the re-evaluation must reproduce the stored mean)."""
import sys, time, json, itertools
sys.path.insert(0, ".")
import numpy as np
import o5lib2 as o
import o5par2 as op
from exp_final import CASES, families, S, R, fname


def ints(kw):
    return {k: (int(v) if k in ("m", "P") else (bool(v) if k == "learn" else v)) for k, v in kw.items()}


def supp():
    return {
        "csi_g": [R(learn=False, base="csi_g")],
        "hill_rsrp": [S(m=m, P=p, comparator="rsrp", pair=pr) for m, p, pr in itertools.product((1, 2, 4), (256, 512, 1024, 2048, 3000), (False, True))],
        "hill_rsrpq1": [S(dict(rsrp_sigma=1.0), m=m, P=p, comparator="rsrpq", hyst=hy, pair=pr)
                        for m, p, hy, pr in itertools.product((1, 2, 4, 8), (256, 512, 1024, 2048, 3000), (0.0, 0.5, 1.0, 2.0, 3.0), (False, True))],
    }


def summ(r):
    return dict(mean=float(r["gp"].mean()), ci=float(o.ci(r["gp"])[1]), fdb=float(r["fdb"].mean()), drop=float(r["drop"]), tpp=float(r["tpp"]),
                kw={k: (float(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else v) for k, v in r["kw"].items()},
                bins=[float(x) for x in r["bins"]])


if __name__ == "__main__":
    sel = sys.argv[1:]
    with op.pool() as p:
        for title, kw in CASES:
            if sel and not any(s in title for s in sel):
                continue
            t0 = time.time(); cfg = o.cfg_of(**kw)
            fn = fname(title)
            d = json.load(open(fn)); res = d["res"]
            if d.get("supp"):
                print(f"  skip {title} (already supplemented)"); continue
            full = "256QAM" in title
            fam = families(cfg["N"]) if full else {"hill_ack": [S(**ints(res["hill_ack"]["kw"]))]}
            fam.update(supp())
            if cfg["T_tot"] != 3000:
                for k in ("hill_ack", "hill_rsrp", "hill_rsrpq1"):
                    fam[k] = [(a, dict(b, P=min(b["P"], cfg["T_tot"])), c) for a, b, c in fam[k]]
            out = op.tune_eval(p, cfg, fam)
            h = out["hill_ack"]["gp"]
            if not full:
                print(f"  check hill_ack re-eval {h.mean():.4f} vs stored {res['hill_ack']['mean']:.4f}")
                for k in ("hill_rsrp", "hill_rsrpq1"):
                    res[k + "_stored"] = res.pop(k); res["_diff_vs_hill"][k + "_stored"] = res["_diff_vs_hill"].pop(k)
            else:
                res = {}; res["_diff_vs_hill"] = {}
            for n, r in out.items():
                res[n] = summ(r)
                if n != "hill_ack":
                    res["_diff_vs_hill"][n] = list(map(float, o.ci(h - r["gp"])))
            d["res"] = res; d["supp"] = "exp_supp 11-30"
            json.dump(d, open(fn, "w"), indent=1)
            print(f"== {title} ({time.time() - t0:.0f}s)  hill_ack {h.mean():.2f}  csi_g {out['csi_g']['gp'].mean():.2f}  "
                  f"hill_rsrp {out['hill_rsrp']['gp'].mean():.2f} {ints(out['hill_rsrp']['kw'])}  hill_rsrpq1 {out['hill_rsrpq1']['gp'].mean():.2f} "
                  f"{ints(out['hill_rsrpq1']['kw'])}  H-q1 {res['_diff_vs_hill']['hill_rsrpq1'][0]:+.2f}±{res['_diff_vs_hill']['hill_rsrpq1'][1]:.2f}")
            sys.stdout.flush()
