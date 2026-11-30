"""C6 check of the quantile-tracking result (system specification).
Claim: once the climb stalls, the certified-rate rule (+delta when a probe slot has a pass, -decay otherwise) settles
where a probe slot passes with probability alpha = decay / (delta + decay). With G candidates against one rate, a single
candidate then passes with probability 1 - (1 - alpha)^(1/G).
Test: never stop searching (P = T = 6000), measure the pass rates over the second half, for alpha in {0.02, ..., 0.33}
and G in {1, 2, 4, 8}. results/theory_alpha.json."""
import sys, json, itertools
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import o5lib2 as o
import o5par2 as op

if __name__ == "__main__":
    cfg = o.cfg_of(T_tot=6000, n_ch=200)
    jobs, keys = [], []
    for G, delta, alpha in itertools.product((1, 2, 4, 8), (0.05, 0.1), (0.02, 0.05, 0.1, 0.2, 0.333)):
        decay = delta * alpha / (1 - alpha)
        kw = dict(method="hill", G=G, fb="cbg" if G > 1 else "tb", m=4, P=6000, delta=delta, decay=decay)
        jobs.append(("cbg", cfg, 101, kw, 118)); keys.append((G, delta, alpha))
    with op.pool(6) as p:
        res = p.map(op._job, jobs, chunksize=1)
    out = []
    print(" G  delta  alpha | slot pass (pred alpha) | candidate pass (pred 1-(1-a)^(1/G)) | final SNR")
    for (G, delta, alpha), r in zip(keys, res):
        pc = 1 - (1 - alpha) ** (1 / G)
        out.append(dict(G=G, delta=delta, alpha=alpha, slot_pass=r["late_slot_pass"], cand_pass=r["late_pass"], pred_cand=pc,
                        fdb=float(r["fdb"].mean()), gp=float(r["gp"].mean())))
        print(f" {G}  {delta:.2f}  {alpha:.3f} | {r['late_slot_pass']:.3f} | {r['late_pass']:.4f} ({pc:.4f}) | {r['fdb'].mean():5.1f} dB")
    json.dump(out, open("results/theory_alpha.json", "w"), indent=1)
