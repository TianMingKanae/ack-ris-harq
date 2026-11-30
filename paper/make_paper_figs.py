"""Generate IEEE-column vector PDF and 300-dpi PNG figures for paper/figs/ from sim/results/*.json."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.normpath(os.path.join(HERE, "..", "sim", "results"))
OUT_DIR = os.path.join(HERE, "figs")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.65,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linewidth": 0.45,
    "lines.linewidth": 1.25,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_res(filename):
    with open(os.path.join(RES_DIR, filename), encoding="utf-8") as f:
        return json.load(f)["res"]


ST_TIME = [
    ("csi_g", "Full CSI (reference)", "#111111", None, "-", 1.2),
    ("hill_rsrp", "Greedy, ideal RSRP", "#2c3e50", None, "-.", 1.2),
    ("hill_ack", "ACK hill climbing (prop.)", "#c0392b", None, "-", 1.65),
    ("csm_rsrp", "CSM, ideal RSRP", "#16a085", None, "--", 1.15),
    ("hill_rsrpq1", "Greedy, quantized RSRP", "#2980b9", None, "-", 1.2),
    ("rfocus", "RFocus, ideal RSRP", "#8e44ad", None, "--", 1.15),
    ("csm_ack", "CSM from ACKs", "#6c7a89", None, "--", 1.15),
    ("rms_ack", "Random-max from ACKs", "#95a5a6", None, ":", 1.15),
    ("fixed", "Fixed random", "#b2bec3", None, ":", 1.05),
]

# Fig. 3 CBG baselines read from cbg_G*.json; proposed CBG curve reads pick-only rows
# (sim/results/cbg_iso_G{2,4_default,8}.json -> res.distinct.mean) matching Algorithm 1.
ST_CBG = [
    ("csi_g", "csi_g", "Full CSI (reference)", "#111111", None, "-", 1.2),
    ("hill_rsrp_cbg", "hill_rsrp", "Greedy, ideal RSRP / CBG", "#2c3e50", "P", "-.", 1.2),
    ("distinct_iso", "hill_ack", "CBG-ACK hill climbing (prop.)", "#c0392b", "o", "-", 1.6),
    ("csm_rsrp_cbg", "csm_rsrp", "CSM, ideal RSRP / CBG", "#16a085", "v", "--", 1.15),
    ("hill_ack_tb", "hill_ack", "ACK hill climbing (TB-ACK)", "#e67e22", "s", "--", 1.25),
    ("hill_rsrpq1_cbg", "hill_rsrpq1", "Greedy, quant. RSRP / CBG", "#2980b9", "^", "-", 1.2),
    ("csm_ack_cbg", "csm_ack", "CSM from CBG-ACKs", "#6c7a89", "x", ":", 1.15),
]


def make_fig_time():
    d = load_res("default.json")
    fig, ax = plt.subplots(figsize=(3.5, 2.08))
    for k, lab, c, mk, ls, lw in ST_TIME:
        b = np.array(d[k]["bins"], dtype=float)
        t = (np.arange(len(b)) + 0.5) * 100.0
        assert len(b) == 30
        ax.plot(t, b, color=c, ls=ls, lw=lw, label=lab)
    ax.set_xlim(0, 3000)
    ax.set_ylim(0.6, 7.05)
    ax.set_xticks([0, 500, 1000, 1500, 2000, 2500, 3000])
    ax.set_xlabel("Slot index")
    ax.set_ylabel("Goodput per 100 slots (b/s/Hz)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.48, 1.02),
        frameon=False,
        columnspacing=0.9,
        handlelength=1.6,
        handletextpad=0.45,
        labelspacing=0.28,
    )
    fig.tight_layout(pad=0.35)
    out = os.path.join(OUT_DIR, "fig_goodput_vs_time.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.replace(".pdf", ".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out


def make_fig_cbg():
    d1 = load_res("default.json")
    dd = [load_res("cbg_G2.json"), load_res("cbg_G4_default.json"), load_res("cbg_G8.json")]
    di = [load_res("cbg_iso_G2.json"), load_res("cbg_iso_G4_default.json"), load_res("cbg_iso_G8.json")]
    Gs = [1, 2, 4, 8]
    fig, ax = plt.subplots(figsize=(3.5, 1.98))
    for k, k1, lab, col, mk, ls, lw in ST_CBG:
        if k == "distinct_iso":
            y = [d1[k1]["mean"]] + [d["distinct"]["mean"] for d in di]
        else:
            y = [d1[k1]["mean"]] + [d[k]["mean"] for d in dd]
        assert all(isinstance(v, float) and v > 0 for v in y)
        ax.plot(
            Gs, y,
            color=col, marker=mk, ls=ls, lw=lw,
            ms=4.0 if mk else None,
            markeredgewidth=0.6,
            label=lab,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(Gs)
    ax.set_xticklabels([str(g) for g in Gs])
    ax.set_xlim(0.92, 8.7)
    ax.set_ylim(3.5, 6.85)
    ax.set_xlabel("Code-block groups per transport block, $G$")
    ax.set_ylabel("Mean decoded-payload goodput (b/s/Hz)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.48, 1.02),
        frameon=False,
        columnspacing=0.85,
        handlelength=1.65,
        handletextpad=0.45,
        labelspacing=0.28,
    )
    fig.tight_layout(pad=0.35)
    out = os.path.join(OUT_DIR, "fig_cbg_vs_G.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.replace(".pdf", ".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = make_fig_time()
    p2 = make_fig_cbg()
    print("OK", p1, p2)
