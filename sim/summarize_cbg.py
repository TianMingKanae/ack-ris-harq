"""markdown tables for the CBG extension, E17 and the theory checks ."""
import sys, json, os, glob
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
from exp_cbg import CASES
from exp_e17 import SEL as E17SEL
from exp_final import fname

fn = lambda t: "results/cbg_" + "".join(ch if ch.isalnum() else "_" for ch in t) + ".json"
COLS = ["hill_ack_cbg", "hill_ack_tb", "csm_ack_cbg", "csm_rsrp_cbg", "hill_rsrpq1_cbg", "hill_rsrp_cbg", "csi_g"]


def pm(d):
    return f"{d[0]:+.2f} ± {d[1]:.2f}"


def main_table():
    print("| case | CBG-ACK hill (proposed) | per resource | TB-level ACK hill | CSM CBG-ACK | CSM ideal RSRP/CBG | greedy quant. RSRP/CBG | greedy ideal RSRP/CBG | full CSI |")
    print("|---|---|---|---|---|---|---|---|---|")
    for title, G, kw in CASES:
        if not os.path.exists(fn(title)):
            continue
        r = json.load(open(fn(title)))["res"]
        h = r["hill_ack_cbg"]
        cells = [f"**{h['mean']:.2f}**", f"{h['gpr']:.2f}"]
        for k in COLS[1:-1]:
            cells.append(f"{r[k]['mean']:.2f} ({pm([-r[k]['diff'][0], r[k]['diff'][1]])})")
        cells.append(f"{r['csi_g']['mean']:.2f}")
        print(f"| {title} | " + " | ".join(cells) + " |")
    print("\nIn brackets: the baseline minus the proposed, paired 95% CI over 1000 evaluation channels (negative = the proposed is better).")


def params():
    print("\n| case | proposed (m, P, Δ, δ, adopt) | TB-level hill (m, P, Δ, δ) |")
    print("|---|---|---|")
    for title, G, kw in CASES:
        if not os.path.exists(fn(title)):
            continue
        r = json.load(open(fn(title)))["res"]; a = r["hill_ack_cbg"]["kw"]; b = r["hill_ack_tb"]["kw"]
        print(f"| {title} | {int(a['m'])}, {int(a['P'])}, {a['delta']}, {a['decay']}, {a['adopt']} | "
              f"{int(b['m'])}, {int(b['P'])}, {b['delta']}, {b['decay']} |")


def abl():
    fs = sorted(glob.glob("results/cbg_abl_*.json"))
    if not fs:
        return
    print("\n| case | merge | pick | merge + ctrl | pick + ctrl | TB-level |")
    print("|---|---|---|---|---|---|")
    for f in fs:
        d = json.load(open(f)); r = d["res"]
        cells = [f"{r['merge']['mean']:.2f}"] + [f"{r[k]['mean']:.2f} ({pm(r[k]['diff_vs_merge'])})" for k in ("pick", "merge+ctrl", "pick+ctrl", "tb")]
        print(f"| {d['case']} | " + " | ".join(cells) + " |")


def e17():
    print("\n| case | ACK hill (G = 1) | CSM from ACKs | MAP fit from ACKs | MAP − hill | MAP − CSM | MAP final SNR | MAP (P, q_L, ρ) |")
    print("|---|---|---|---|---|---|---|---|")
    for t in E17SEL:
        f = "results/e17_" + fname(t).split("/")[-1]
        if not os.path.exists(f):
            continue
        r = json.load(open(f))["res"]; m = r["csm_ack_map"]
        print(f"| {t} | {r['hill_ack']['mean']:.2f} | {r['csm_ack']['mean']:.2f} | {m['mean']:.2f} | {pm(r['_map_minus_hill'])} | "
              f"{pm(r['_map_minus_csm'])} | {m['fdb']:.1f} dB (hill {r['hill_ack']['fdb']:.1f}) | {int(m['kw']['P'])}, {m['kw']['qL']}, {m['kw']['rho']} |")


if __name__ == "__main__":
    main_table(); params(); abl(); e17()
