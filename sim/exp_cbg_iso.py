"""isolate the two parts of the CBG-vs-TB gain.
All families: ACK hill climbing, adopt 'pick', one shared grid (m, P, delta, decay), tuned on 200 channels (seed 101),
evaluated on 1000 (seed 202). Same budget (630 grid points) for every family.
  tb            TB-level feedback in search and data                                   (= hill_ack_tb)
  same_all      CBG HARQ throughout, ONE candidate on all CBGs, pass iff every CB ACKs (TB-equivalent test)
  same_any      CBG HARQ throughout, ONE candidate on all CBGs, pass if any CB ACKs
  distinct      CBG HARQ throughout, G distinct candidates, pass if any CB ACKs     (proposed, pick only)
  same_all_tbd  as same_all, TB-level HARQ after the search
  distinct_tbd  as distinct, TB-level HARQ after the search
Contrasts: tb -> same_all = HARQ mode (selective retransmission, per-CB bits), same_all -> distinct = G distinct
candidates with the HARQ mode held fixed; same_all_tbd -> distinct_tbd = the same with a common TB-level data phase.
results/cbg_iso_<case>.json, per-channel goodput in results/perchannel/cbg_iso_<case>.npz."""
import sys, time, json, itertools
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import o5lib2 as o
import o5par2 as op
from exp_cbg import PA, DL, DC

B = lambda G, fb, **kw: ("cbg", dict(kw, G=G, fb=fb, method="hill", adopt="pick"), {})
VAR = {"tb": dict(fb="tb"), "same_all": dict(fb="cbg", cand="same", rule="all"), "same_any": dict(fb="cbg", cand="same", rule="any"),
       "distinct": dict(fb="cbg"), "same_all_tbd": dict(fb="cbg", cand="same", rule="all", data_fb="tb"),
       "distinct_tbd": dict(fb="cbg", data_fb="tb")}
CASES = [("G4 default", 4, {}), ("G2", 2, {}), ("G8", 8, {}), ("G4 tau=3000", 4, dict(tau_c=3000)),
         ("G4 tau=1000", 4, dict(tau_c=1000)), ("G4 ACK errors 10%/1%", 4, dict(e_a2n=0.1, e_n2a=0.01))]
CON = [("same_all", "tb", "HARQ mode"), ("distinct", "same_all", "G distinct candidates (CBG HARQ fixed)"),
       ("distinct", "same_any", "distinct vs repeated candidate, same any-rule"),
       ("distinct_tbd", "same_all_tbd", "G distinct candidates (TB data phase)"), ("distinct_tbd", "tb", "search only (common TB data phase)"),
       ("distinct", "tb", "total")]


def fams(G, N):
    MA = (1, 2, 3, 4, 8) if N <= 64 else (2, 4, 8, 16, 32)
    out = {}
    for n, v in VAR.items():
        v = dict(v); fb = v.pop("fb")
        out[n] = [B(G, fb, m=m, P=p, delta=dl, decay=dc, **v) for m, p, dl, dc in itertools.product(MA, PA, DL, DC)]
    return out


if __name__ == "__main__":
    sel = sys.argv[1:]
    with op.pool() as p:
        for title, G, kw in CASES:
            if sel and title not in sel:
                continue
            t0 = time.time(); cfg = o.cfg_of(**kw)
            out = op.tune_eval(p, cfg, fams(G, cfg["N"]))
            tag = "".join(ch if ch.isalnum() else "_" for ch in title)
            np.savez_compressed(f"results/perchannel/cbg_iso_{tag}.npz", **{n: r["gp"] for n, r in out.items()})
            res = {n: dict(mean=float(r["gp"].mean()), ci=float(o.ci(r["gp"])[1]), gpr=float(r["gpr"].mean()), fdb=float(r["fdb"].mean()),
                           tpp=float(r["tpp"]), drop=float(r["drop"]),
                           kw={k: v for k, v in r["kw"].items() if k not in ("G", "method")}) for n, r in out.items()}
            con = {f"{a} - {b}": list(map(float, o.ci(out[a]["gp"] - out[b]["gp"]))) for a, b, _ in CON}
            json.dump(dict(case=title, G=G, cfg=kw, res=res, contrasts=con), open(f"results/cbg_iso_{tag}.json", "w"), indent=1)
            print(f"== {title} ({time.time() - t0:.0f}s)")
            for n, r in res.items():
                kk = {k: v for k, v in r["kw"].items() if k in ("m", "P", "delta", "decay")}
                print(f"  {n:13s} {r['mean']:5.3f} ± {r['ci']:.3f}  per-res {r['gpr']:5.2f}  final {r['fdb']:5.1f} dB  tx/CB {r['tpp']:.3f}  {kk}")
            for a, b, lab in CON:
                m_, h_ = con[f"{a} - {b}"]
                print(f"  {a} - {b}: {m_:+.3f} ± {h_:.3f}   [{lab}]")
            sys.stdout.flush()
