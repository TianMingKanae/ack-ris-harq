"""E6 reliability table from the stored G = 1 results (drop = residual loss after L transmissions,
tpp = transmissions per packet). results/*.json written by exp_final / exp_supp. Prints markdown."""
import json, glob, sys
sys.stdout.reconfigure(encoding="utf-8")
M = ["hill_ack", "csm_ack", "hill_rsrpq1", "csm_rsrp", "csi", "fixed"]
print("| case | " + " | ".join(f"{m} drop % / tx per pkt" for m in M) + " |")
print("|---|" + "---|" * len(M))
worst = {m: 0.0 for m in M}
for f in sorted(x for x in glob.glob("results/*.json") if not any(s in x for s in ("e17_", "cbg_", "abl_"))):
    d = json.load(open(f))
    if not isinstance(d, dict) or "res" not in d or "case" not in d or "hill_ack" not in d["res"]:
        continue
    r = d["res"]; row = []
    for m in M:
        if m in r and "drop" in r[m]:
            row.append(f"{100 * r[m]['drop']:.2f} / {r[m]['tpp']:.2f}"); worst[m] = max(worst[m], r[m]["drop"])
        else:
            row.append("-")
    print(f"| {d['case']} | " + " | ".join(row) + " |")
print("\nworst-case drop %: " + ", ".join(f"{m} {100 * v:.2f}" for m, v in worst.items()))
