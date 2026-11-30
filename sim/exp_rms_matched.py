"""rms_ack (random-max ACK sampling = hill_ack with m = N) was tuned over a different
P / delta / decay grid than hill_ack (exp_final.py:23-31). Re-tune it over exactly hill_ack's grid in every G = 1 case and
pair it with the stored hill_ack selection on the same 1000 evaluation channels. results/rms_matched.json,
per-channel goodput in results/perchannel/rms_matched.npz (keys '<case>|hill_ack', '<case>|rms_ack_matched')."""
import sys, time, json, itertools
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import o5lib2 as o
import o5par2 as op
from exp_final import CASES, fname

PH = (128, 256, 512, 1024, 3000)          # hill_ack's P grid in exp_final (P_ + 3000)

if __name__ == "__main__":
    out_js, arrs = {}, {}
    with op.pool() as p:
        for title, kw in list(CASES) + [("N=256", dict(N=256))]:
            t0 = time.time(); cfg = o.cfg_of(**kw)
            st = json.load(open(fname(title) if title != "N=256" else "results/N_256.json"))["res"]
            hk = {k: (int(v) if k in ("m", "P") else v) for k, v in st["hill_ack"]["kw"].items()}
            T = cfg["T_tot"]
            fam = {"hill_ack": [("search", hk, {})],
                   "rms_ack_matched": [("search", dict(m=cfg["N"], P=min(pp, T), delta=dl, decay=dc), {})
                                       for pp, dl, dc in itertools.product(PH, (0.05, 0.1, 0.2), (0.0025, 0.005, 0.01, 0.02, 0.05))]}
            r = op.tune_eval(p, cfg, fam)
            d = r["hill_ack"]["gp"] - r["rms_ack_matched"]["gp"]
            out_js[title] = dict(hill=float(r["hill_ack"]["gp"].mean()), hill_stored=st["hill_ack"]["mean"],
                                 rms_matched=float(r["rms_ack_matched"]["gp"].mean()), rms_stored=st["rms_ack"]["mean"],
                                 diff=list(map(float, o.ci(d))), kw={k: float(v) for k, v in r["rms_ack_matched"]["kw"].items()})
            arrs[title + "|hill_ack"] = r["hill_ack"]["gp"]; arrs[title + "|rms_ack_matched"] = r["rms_ack_matched"]["gp"]
            x = out_js[title]
            print(f"{title:20s} hill {x['hill']:.3f} (stored {x['hill_stored']:.3f})  rms matched {x['rms_matched']:.3f} (old {x['rms_stored']:.3f})  "
                  f"hill-rms {x['diff'][0]:+.3f} ± {x['diff'][1]:.3f}  {x['kw']}  ({time.time() - t0:.0f}s)")
            sys.stdout.flush()
    json.dump(out_js, open("results/rms_matched.json", "w"), indent=1)
    np.savez_compressed("results/perchannel/rms_matched.npz", **arrs)
