"""E18 diagnosis of the loss of hill_ack against quantized-RSRP greedy at tau <= 3000.
Hypotheses:
  H1 (stale certified rate): under drift R_b no longer matches the incumbent, so probes at R_b + delta mis-compare.
     Test: comparator 'ack_oracle' (probe at C(true incumbent SNR) + delta). If it recovers most of the gap, H1 holds.
  H2 (continuous tracking): the RSRP greedy wins by never stopping (it picked P = 3000), which costs it little because its
     probes go at the OLLA rate. Test: RSRP greedy restricted to P <= 1024 (it must stop and freeze like hill_ack).
Same protocol: tune on 200 channels, evaluate on 1000, paired CI vs hill_ack. results/diag_tau.json."""
import sys, time, json, itertools
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
import o5lib2 as o
import o5par2 as op
from exp_final import S
from exp_abl import HILL
from exp_supp import summ


def fams():
    rq = lambda Ps: [S(dict(rsrp_sigma=1.0), m=m, P=p, comparator="rsrpq", hyst=hy, pair=pr)
                     for m, p, hy, pr in itertools.product((1, 2, 4, 8), Ps, (0.0, 0.5, 1.0, 2.0), (False, True))]
    return {"hill_ack": HILL(), "hill_ack_oracle": HILL(comparator="ack_oracle"),
            "hill_rsrpq1": rq((256, 512, 1024, 2048, 3000)), "hill_rsrpq1_stop": rq((256, 512, 1024))}


if __name__ == "__main__":
    allres = {}
    with op.pool() as p:
        for tau in (1000, 3000):
            t0 = time.time(); cfg = o.cfg_of(tau_c=tau)
            out = op.tune_eval(p, cfg, fams())
            h = out["hill_ack"]["gp"]
            res = {n: dict(summ(r), diff=list(map(float, o.ci(h - r["gp"])))) for n, r in out.items()}
            allres[f"tau{tau}"] = res
            json.dump(allres, open("results/diag_tau.json", "w"), indent=1)
            print(f"== tau={tau} ({time.time() - t0:.0f}s)")
            for n, r in res.items():
                kw = {k: v for k, v in r["kw"].items() if k in ("m", "P", "delta", "decay", "hyst", "pair", "comparator")}
                print(f"  {n:18s} {r['mean']:5.2f} ± {r['ci']:.2f}  final {r['fdb']:5.1f} dB  hill_ack-this {r['diff'][0]:+.2f} ± {r['diff'][1]:.2f}  {kw}")
            sys.stdout.flush()
