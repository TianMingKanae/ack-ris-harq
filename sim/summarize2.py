"""Compact table of results/*.json after exp_supp goodput per family, hill_ack minus the key baselines with
paired 95% CI, hill_ack relative to the two full-CSI references. Usage: python summarize2.py [md]"""
import json, sys
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
from exp_final import CASES, fname

fams = ["fixed", "hop", "csm_ack", "rms_ack", "hill_ack", "csm_rsrp", "csm_rsrpq1", "rfocus", "hill_rsrp", "hill_rsrpq1", "csi", "csi_g"]
short = ["fix", "hop", "csmA", "rmsA", "HILL", "csmR", "csmRq", "rfoc", "hilR", "hilRq", "csi", "csiG"]
md = len(sys.argv) > 1 and sys.argv[1] == "md"
extra = ["H-csmA", "H-csmRq", "H-hilRq", "H/hilR", "H/csiG"]
if md:
    print("| case | " + " | ".join(short + extra) + " |")
    print("|---" * (1 + len(short) + len(extra)) + "|")
else:
    print(f"{'case':20s}" + "".join(f"{s:>6s}" for s in short) + "".join(f"{s:>13s}" for s in extra))
for title, _ in CASES + [("N=256", None)]:
    fn = fname(title)
    try:
        j = json.load(open(fn))
    except FileNotFoundError:
        continue
    d = j["res"]
    if "csi_g" not in d:
        continue
    df = d["_diff_vs_hill"]
    h = d["hill_ack"]["mean"]
    vals = [f"{d[f]['mean']:.2f}" if f in d else "-" for f in fams]
    pm = lambda k: f"{df[k][0]:+.2f}±{df[k][1]:.2f}" if k in df else "-"
    ex = [pm("csm_ack"), pm("csm_rsrpq1"), pm("hill_rsrpq1"), f"{h / d['hill_rsrp']['mean']:.2f}", f"{h / d['csi_g']['mean']:.2f}"]
    if md:
        print(f"| {title} | " + " | ".join(vals + ex) + " |")
    else:
        print(f"{title:20s}" + "".join(f"{v:>6s}" for v in vals) + "".join(f"{v:>13s}" for v in ex))
