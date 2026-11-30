"""Compact table of results/*.json (exp_final): goodput per family, hill_ack minus each, final SNR of hill_ack."""
import json, glob, sys
import sys; sys.path.insert(0, ".")
from exp_final import CASES, fname
fams = ["fixed", "csm_ack", "rms_ack", "hill_ack", "csm_rsrp", "csm_rsrpq1", "rfocus", "rms_rsrp", "hill_rsrp", "hill_rsrpq1", "csi"]
short = ["fix", "csmA", "rmsA", "HILL", "csmR", "csmRq", "rfoc", "rmsR", "hilR", "hilRq", "csi"]
print(f"{'case':20s}" + "".join(f"{s:>6s}" for s in short) + "  H/csmA  H-csmR       H-hilRq      H/csi")
for title, _ in CASES:
    fn = fname(title)
    try:
        d = json.load(open(fn))["res"]
    except FileNotFoundError:
        continue
    row = f"{title:20s}" + "".join(f"{d[f]['mean']:6.2f}" for f in fams)
    df = d["_diff_vs_hill"]
    h = d["hill_ack"]["mean"]
    row += f"  {h / d['csm_ack']['mean']:5.2f}  {df['csm_rsrp'][0]:+.2f}±{df['csm_rsrp'][1]:.2f}  {df['hill_rsrpq1'][0]:+.2f}±{df['hill_rsrpq1'][1]:.2f}  {h / d['csi']['mean']:.2f}"
    print(row)
