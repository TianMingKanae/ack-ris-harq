"""letter figures from results/*.json -> ../figs/*.png (preliminary styling)."""
import sys, json
sys.path.insert(0, ".")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from exp_final import fname

J = lambda case: json.load(open(fname(case)))["res"]
ST = {  # name: (label, color, marker, linestyle)
    "hill_ack": ("ACK hill climbing (proposed)", "#c0392b", "o", "-"),
    "csm_ack": ("CSM from ACKs", "#7f8c8d", "s", "--"),
    "rms_ack": ("Random-max from ACKs", "#95a5a6", "x", ":"),
    "hill_rsrpq1": ("Greedy, quantized RSRP", "#2980b9", "^", "-"),
    "csm_rsrp": ("CSM, ideal RSRP", "#16a085", "v", "--"),
    "rfocus": ("RFocus, ideal RSRP", "#8e44ad", "D", "--"),
    "hill_rsrp": ("Greedy, ideal RSRP", "#2c3e50", "P", "-."),
    "csi_g": ("Full CSI (reference)", "#000000", None, "-"),
    "fixed": ("Fixed random", "#bdc3c7", None, ":"),
}
plt.rcParams.update({"font.size": 9, "font.family": "Calibri", "axes.grid": True, "grid.alpha": 0.3})


def save(fig, ax, path, ncol=2):
    """Legend below the axes so that it never hides a curve."""
    ax.legend(fontsize=6, ncol=ncol, loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight")


def fig_n():
    Ns = [32, 64, 128, 256]; cases = ["N=32", "default", "N=128", "N=256"]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for k, (lab, c, mk, ls) in ST.items():
        y = [J(cs)[k]["mean"] for cs in cases]
        ax.plot(Ns, y, color=c, marker=mk, ls=ls, label=lab, ms=4, lw=1.2)
    ax.set_xscale("log", base=2); ax.set_xticks(Ns); ax.set_xticklabels(Ns)
    ax.set_xlabel("Number of RIS elements N"); ax.set_ylabel("Goodput (b/s/Hz)")
    save(fig, ax, "../figs/fig_goodput_vs_N.png")


def fig_time():
    d = J("default"); fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for k, (lab, c, mk, ls) in ST.items():
        b = np.array(d[k]["bins"]); t = (np.arange(len(b)) + 0.5) * 100
        ax.plot(t, b, color=c, ls=ls, label=lab, lw=1.2)
    ax.set_xlabel("Slot"); ax.set_ylabel("Goodput per 100 slots (b/s/Hz)")
    save(fig, ax, "../figs/fig_goodput_vs_time.png")


def fig_curve():
    c = json.load(open("results/curves_qcheck.json")); x = [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for k in ("hill_ack", "csm_ack", "rms_ack", "csm_rsrp", "rfocus", "hill_rsrp"):
        lab, col, mk, ls = ST[k]
        ax.plot(x, c[k], color=col, marker=mk, ls=ls, label=lab, ms=4, lw=1.2)
    ax.axhline(J("default")["csi_g"]["fdb"], color="k", lw=1, label="Full CSI (reference)")
    ax.set_xscale("log", base=2); ax.set_xlabel("Number of probes"); ax.set_ylabel("SNR gain over random (dB)")
    save(fig, ax, "../figs/fig_learning_curve.png")


def fig_tau():
    taus = ["default", "AR(1) tau=30000", "AR(1) tau=10000", "AR(1) tau=3000", "AR(1) tau=1000"]
    x = [1e6, 30000, 10000, 3000, 1000]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for k, (lab, c, mk, ls) in ST.items():
        ax.plot(x, [J(cs)[k]["mean"] for cs in taus], color=c, marker=mk, ls=ls, label=lab, ms=4, lw=1.2)
    ax.set_xscale("log"); ax.invert_xaxis(); ax.set_xticks(x); ax.set_xticklabels(["static", "3e4", "1e4", "3e3", "1e3"])
    ax.set_xlabel("Channel correlation time (slots)"); ax.set_ylabel("Goodput (b/s/Hz)")
    save(fig, ax, "../figs/fig_goodput_vs_tau.png")


# ---- CBG extension (system specification)
JC = lambda case: json.load(open("results/cbg_" + "".join(ch if ch.isalnum() else "_" for ch in case) + ".json"))["res"]
STC = {  # CBG-run family -> (label, color, marker, linestyle, family in the G = 1 runs)
    "hill_ack_cbg": ("CBG-ACK hill climbing (proposed)", "#c0392b", "o", "-", "hill_ack"),
    "hill_ack_tb": ("ACK hill climbing, TB-level ACK", "#e67e22", "s", "--", "hill_ack"),
    "csm_ack_cbg": ("CSM from CBG-ACKs", "#7f8c8d", "x", ":", "csm_ack"),
    "hill_rsrpq1_cbg": ("Greedy, quantized RSRP per CBG", "#2980b9", "^", "-", "hill_rsrpq1"),
    "csm_rsrp_cbg": ("CSM, ideal RSRP per CBG", "#16a085", "v", "--", "csm_rsrp"),
    "hill_rsrp_cbg": ("Greedy, ideal RSRP per CBG", "#2c3e50", "P", "-.", "hill_rsrp"),
    "csi_g": ("Full CSI (reference)", "#000000", None, "-", "csi_g"),
}


def fig_cbg_climb():
    c = json.load(open("results/climb.json")); x = c["slots"]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for k, lab, col, mk in (("G1 tb", "G = 1 (TB-level ACK)", "#e67e22", "s"), ("G2 pick", "G = 2", "#f1948a", "^"),
                            ("G4 pick", "G = 4", "#c0392b", "o"), ("G8 pick", "G = 8", "#78281f", "D")):
        ax.plot(x, c["curves"][k], color=col, marker=mk, label=lab, ms=3.5, lw=1.2)
    ax.axhline(J("default")["csi_g"]["fdb"], color="k", lw=1, label="Full CSI (reference)")
    ax.set_xscale("log"); ax.set_xlabel("Slot"); ax.set_ylabel("SNR gain over random (dB)")
    save(fig, ax, "../figs/fig_cbg_climb.png")


def fig_cbg_G():
    Gs = [1, 2, 4, 8]; d1 = J("default"); dd = [JC("G2"), JC("G4 default"), JC("G8")]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for k, (lab, col, mk, ls, k1) in STC.items():
        y = [d1[k1]["mean"]] + [d[k]["mean"] for d in dd]
        ax.plot(Gs, y, color=col, marker=mk, ls=ls, label=lab, ms=4, lw=1.2)
    ax.set_xscale("log", base=2); ax.set_xticks(Gs); ax.set_xticklabels(Gs)
    ax.set_xlabel("Code-block groups per TB, G"); ax.set_ylabel("Goodput (b/s/Hz)")
    save(fig, ax, "../figs/fig_cbg_vs_G.png")


def fig_cbg_limits():
    cases = ["G4 default", "G4 tau=3000", "G4 tau=1000", "G4 D=4", "G4 D=8", "G4 N=256"]
    labs = ["static", "τ=3000", "τ=1000", "D=4", "D=8", "N=256"]
    ks = ["hill_ack_cbg", "hill_ack_tb", "hill_rsrpq1_cbg", "csm_rsrp_cbg", "hill_rsrp_cbg"]
    fig, ax = plt.subplots(figsize=(3.5, 2.6)); w = 0.16; x = np.arange(len(cases))
    for i, k in enumerate(ks):
        lab, col = STC[k][0], STC[k][1]
        ax.bar(x + (i - 2) * w, [JC(c)[k]["mean"] for c in cases], w, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7); ax.set_ylabel("Goodput (b/s/Hz)")
    save(fig, ax, "../figs/fig_cbg_limits.png")


if __name__ == "__main__":
    for f in (fig_n, fig_time, fig_curve, fig_tau, fig_cbg_climb, fig_cbg_G, fig_cbg_limits):
        try:
            f(); print("ok", f.__name__)
        except Exception as e:
            print("fail", f.__name__, e)
