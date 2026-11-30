"""feedback delay. The transfer run showed that hill_ack with the default-case parameters loses 11.5% at
D = 4 and 40% at D = 8. Under delay, D probes are drawn from the same incumbent before any result returns, and a late
ACK can replace an incumbent that an earlier ACK has already improved. Test the stale-result rules of run_search:
'use' (original), 'ignore' (drop stale results), 'cert' (adopt a late ACK only if its probe rate beats the current R_b).
RSRP greedy gets the same choice ('use' or 'ignore') in its grid, so the comparison stays equal-effort.
Also: untuned transfer of the default-case parameters with each rule. results/delay.json."""
import sys, time, json, itertools
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
import o5lib2 as o
import o5par2 as op
from exp_final import S, fname
from exp_abl import HILL
from exp_supp import summ, ints


def fams(kw0):
    rq = [S(dict(rsrp_sigma=1.0), m=m, P=p, comparator="rsrpq", hyst=hy, pair=pr, stale=st)
          for m, p, hy, pr, st in itertools.product((1, 2, 4, 8), (256, 512, 1024, 2048, 3000), (0.0, 0.5, 1.0), (False, True), ("use", "ignore"))]
    rr = [S(m=m, P=p, comparator="rsrp", pair=pr, stale=st) for m, p, pr, st in itertools.product((1, 2, 4), (256, 512, 1024, 2048, 3000), (False, True), ("use", "ignore"))]
    f = {"hill_ack": HILL(), "hill_ack_ignore": HILL(stale="ignore"), "hill_ack_cert": HILL(stale="cert"),
         "hill_rsrpq1": rq, "hill_rsrp": rr}
    for st in ("use", "ignore", "cert"):
        f["tr_" + st] = [S(**dict(kw0, stale=st))]
    return f


if __name__ == "__main__":
    kw0 = ints(json.load(open(fname("default")))["res"]["hill_ack"]["kw"])
    print("default-case parameters:", kw0)
    allres = {}
    with op.pool() as p:
        for D in (4, 8):
            t0 = time.time(); cfg = o.cfg_of(delay=D)
            out = op.tune_eval(p, cfg, fams(kw0))
            h = out["hill_ack_cert"]["gp"]
            res = {n: dict(summ(r), diff=list(map(float, o.ci(h - r["gp"])))) for n, r in out.items()}
            allres[f"D{D}"] = res
            json.dump(allres, open("results/delay.json", "w"), indent=1)
            print(f"== D={D} ({time.time() - t0:.0f}s)")
            for n, r in res.items():
                kw = {k: v for k, v in r["kw"].items() if k in ("m", "P", "delta", "decay", "hyst", "pair", "stale")}
                print(f"  {n:16s} {r['mean']:5.2f} ± {r['ci']:.2f}  final {r['fdb']:5.1f} dB  cert-this {r['diff'][0]:+.2f} ± {r['diff'][1]:.2f}  {kw}")
            sys.stdout.flush()
