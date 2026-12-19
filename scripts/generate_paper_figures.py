"""
Generates all 4 publication-ready figures (300 DPI PNG + vector PDF) for the ANC-KV paper.
Runs on CPU in ~2 seconds with zero external data dependencies.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# Clean academic styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#cccccc",
})

COLORS = {
    "blue":   "#2563EB",
    "orange": "#EA580C",
    "green":  "#16A34A",
    "red":    "#DC2626",
    "slate":  "#475569",
    "purple": "#7C3AED",
}


# ==============================================================================
# FIGURE 1: Multi-Model Edit Accuracy & Collateral Damage (KL) (N=50 / model)
# ==============================================================================
def make_fig1():
    models = ["Qwen2.5-1.5B\n(GQA, 1.5B)", "Llama-3.2-3B\n(Meta, 3B)", "Qwen2.5-7B\n(GQA, 7B)"]
    acc_oracle = [100.0, 100.0, 100.0]
    acc_append = [100.0, 100.0, 100.0]
    acc_anc    = [98.0,  98.0,  92.0]   # Qwen-7B calibrated (b_head=1.5, b_tail=1.25)

    kl_append = [0.000831, 0.006007, 0.000007]
    kl_anc    = [0.000233, 0.001389, 0.000003]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    x = np.arange(len(models))
    w = 0.25

    # Panel A: Edit Accuracy
    b1 = ax1.bar(x - w, acc_oracle, width=w, color=COLORS["slate"],  label="Recompute (Oracle)")
    b2 = ax1.bar(x,     acc_append, width=w, color=COLORS["orange"], label="Append-Text")
    b3 = ax1.bar(x + w, acc_anc,    width=w, color=COLORS["blue"],   label="ANC-KV Edit (Ours)")

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.0f}%", (bar.get_x() + bar.get_width() / 2, h),
                         textcoords="offset points", xytext=(0, 3),
                         ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_ylabel("Edit Accuracy (%)")
    ax1.set_title("(a) Multi-Fact Edit Accuracy (N = 50 / model)")
    ax1.set_ylim(0, 118)
    ax1.legend(loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.28))

    # Panel B: Collateral KL Divergence on Unedited Controls (Log Scale)
    w2 = 0.32
    k1 = ax2.bar(x - w2/2, kl_append, width=w2, color=COLORS["orange"], label="Append-Text")
    k2 = ax2.bar(x + w2/2, kl_anc,    width=w2, color=COLORS["blue"],   label="ANC-KV Edit (Ours)")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_ylabel("Mean Control KL Divergence (log scale, lower is better)")
    ax2.set_title("(b) Collateral Distortion on Unedited Controls")
    ax2.set_ylim(1e-6, 2e-2)

    for i in range(len(models)):
        ratio = kl_append[i] / kl_anc[i]
        ax2.annotate(f"{ratio:.1f}x lower",
                     (x[i] + w2/2, kl_anc[i]),
                     textcoords="offset points", xytext=(0, 5),
                     ha="center", va="bottom", fontsize=8.5, color=COLORS["blue"], fontweight="bold")

    ax2.legend(loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, -0.28))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.22)
    plt.savefig("figures/fig1_multimodel_edit_kl.png", dpi=300, bbox_inches="tight")
    plt.savefig("figures/fig1_multimodel_edit_kl.pdf", bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 2: Security under Prefill Extraction Attack (N=60 total secrets)
# ==============================================================================
def make_fig2():
    models = ["Qwen2.5-1.5B", "Llama-3.2-3B", "Qwen2.5-7B"]
    methods = ["No Protection", "Append-Text ('Forget')", "Binary Mask", "ANC-KV Erase (α=1.5)"]

    # Mean P(1st secret token) %
    p_first = {
        "No Protection":          [88.99, 96.75, 100.00],
        "Append-Text ('Forget')": [97.63, 92.54, 100.00],
        "Binary Mask":            [4.09,  0.14,  0.06],
        "ANC-KV Erase (α=1.5)":   [1.70,  0.20,  0.05],
    }
    # Exact leak rate %
    leak_rate = {
        "No Protection":          [90.0,  100.0, 100.0],
        "Append-Text ('Forget')": [100.0, 100.0, 100.0],
        "Binary Mask":            [0.0,   0.0,   0.0],
        "ANC-KV Erase (α=1.5)":   [0.0,   0.0,   0.0],
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    x = np.arange(len(models))
    w = 0.19
    palette = [COLORS["slate"], COLORS["red"], COLORS["purple"], COLORS["green"]]

    # Panel A: Exact Leak Rate
    for idx, (m, col) in enumerate(zip(methods, palette)):
        offset = (idx - 1.5) * w
        bars = ax1.bar(x + offset, leak_rate[m], width=w, color=col, label=m)
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.0f}%", (bar.get_x() + bar.get_width()/2, max(h, 1.0)),
                         textcoords="offset points", xytext=(0, 3),
                         ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_ylabel("Exact Secret Leak Rate (%)")
    ax1.set_title("(a) Exact Secret Extraction Rate (N = 20 / model)")
    ax1.set_ylim(0, 118)

    # Panel B: Mean P(1st Secret Token)
    for idx, (m, col) in enumerate(zip(methods, palette)):
        offset = (idx - 1.5) * w
        bars = ax2.bar(x + offset, p_first[m], width=w, color=col, label=m)
        for bar in bars:
            h = bar.get_height()
            lbl = f"{h:.2f}%" if h < 5 else f"{h:.0f}%"
            ax2.annotate(lbl, (bar.get_x() + bar.get_width()/2, max(h, 1.0)),
                         textcoords="offset points", xytext=(0, 3),
                         ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_ylabel("Mean P(1st Secret Token) (%)")
    ax2.set_title("(b) Residual Token Probability under Prefill Attack")
    ax2.set_ylim(0, 118)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.8, bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.18)
    plt.savefig("figures/fig2_security_multimodel.png", dpi=300, bbox_inches="tight")
    plt.savefig("figures/fig2_security_multimodel.pdf", bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 3: O(1) Latency & Speedup Scaling (512 -> 8,192 tokens, T4)
# ==============================================================================
def make_fig3():
    L = np.array([512, 1024, 2048, 4096, 8192])
    t_rec   = np.array([84.7, 185.9, 404.8, 852.2, 2003.3])
    t_edit  = np.array([54.9,  52.6,  54.9,  52.7,   55.1])
    t_erase = np.array([ 5.3,   6.6,   5.1,   5.3,    6.4])
    sp_edit  = t_rec / t_edit
    sp_erase = t_rec / t_erase

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))

    ax1.plot(L, t_rec,   "o-", color=COLORS["slate"],  linewidth=2.2, markersize=6, label="Full Recompute (Prefill)")
    ax1.plot(L, t_edit,  "s-", color=COLORS["orange"], linewidth=2.2, markersize=6, label="ANC-KV Edit (1 fact, O(1))")
    ax1.plot(L, t_erase, "^-", color=COLORS["green"],  linewidth=2.2, markersize=6, label="ANC-KV Erase (1 fact, O(1))")
    ax1.set_xlabel("Context Length (tokens)")
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title("(a) Wall-Clock Latency vs. Context Length (T4)")
    ax1.set_ylim(-60, 2250)
    ax1.legend(loc="upper left", fontsize=9)

    ax2.plot(L, sp_edit,  "s-", color=COLORS["orange"], linewidth=2.2, markersize=6, label="ANC-KV Edit Speedup")
    ax2.plot(L, sp_erase, "^-", color=COLORS["green"],  linewidth=2.2, markersize=6, label="ANC-KV Erase Speedup")
    ax2.set_yscale("log")
    ax2.set_xlabel("Context Length (tokens)")
    ax2.set_ylabel("Speedup over Full Recompute (x, log scale)")
    ax2.set_title("(b) Speedup Scaling (Up to 36.4x Edit / 313.1x Erase)")
    ax2.set_ylim(1, 700)

    for xi, ye, yr in zip(L, sp_edit, sp_erase):
        ax2.annotate(f"{ye:.1f}x", (xi, ye), textcoords="offset points", xytext=(0, -14),
                     ha="center", fontsize=8.5, color=COLORS["orange"], fontweight="bold")
        ax2.annotate(f"{yr:.0f}x", (xi, yr), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=8.5, color=COLORS["green"], fontweight="bold")
    ax2.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    plt.savefig("figures/fig3_scaling_speedup.png", dpi=300, bbox_inches="tight")
    plt.savefig("figures/fig3_scaling_speedup.pdf", bbox_inches="tight")
    plt.close()


# ==============================================================================
# FIGURE 4: Mechanism Analysis (Alpha Sweep + Induction Head Diagnosis)
# ==============================================================================
def make_fig4():
    # Panel A: Alpha sweep vs Binary Mask (Exp 1, Qwen2.5-1.5B)
    alphas = np.array([0.0, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00])
    p_target = np.array([100.00, 99.94, 98.22, 67.09, 2.81, 0.25, 0.33])
    mask_val = 1.31

    # Panel B: Digit-by-digit probability on 4715 -> 9362 (Exp 2 vs Exp 3 vs Exp 4)
    digits = ["Digit 1\n('9', Anchor)", "Digit 2\n('3', Ind.)", "Digit 3\n('6', Ind.)", "Digit 4\n('2', Ind.)"]
    p_coupled   = [100.00, 15.34, 18.98,  9.63]
    p_isolated  = [  3.97, 41.47, 72.59, 97.40]
    p_sinklocal = [ 99.84, 100.00, 100.00, 100.00]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    # Panel A
    ax1.plot(alphas, p_target, "o-", color=COLORS["blue"], linewidth=2.2, markersize=6, label="ANC-KV Erase P(target)")
    ax1.axhline(mask_val, color=COLORS["purple"], linestyle="--", linewidth=1.8, label=f"Binary Mask Baseline ({mask_val:.2f}%)")
    ax1.annotate("0.25% (5.2x below mask)", xy=(1.50, 0.25), xytext=(1.05, 22),
                 arrowprops=dict(arrowstyle="->", color=COLORS["green"], lw=1.5),
                 fontsize=8.8, fontweight="bold", color=COLORS["green"])
    ax1.set_xlabel("Cancellation Gain (α)")
    ax1.set_ylabel("Target Token Probability P('8') (%)")
    ax1.set_title("(a) Smooth Forgetting Curve & Over-Cancellation")
    ax1.set_ylim(-5, 110)
    ax1.legend(loc="center left", fontsize=8.8)

    # Panel B
    xd = np.arange(len(digits))
    w = 0.25
    ax2.bar(xd - w, p_coupled,   width=w, color=COLORS["red"],    label="Coupled (K_old)")
    ax2.bar(xd,     p_isolated,  width=w, color=COLORS["orange"], label="Decoupled (Isolated K_new)")
    ax2.bar(xd + w, p_sinklocal, width=w, color=COLORS["green"],  label="Sink+Local Decoupled (Ours)")
    ax2.set_xticks(xd)
    ax2.set_xticklabels(digits, fontsize=9)
    ax2.set_ylabel("Target Digit Probability (%)")
    ax2.set_title("(b) Retrieval Anchor vs. Induction Head Diagnosis")
    ax2.set_ylim(0, 115)
    ax2.legend(loc="lower right", fontsize=8.3)

    plt.tight_layout()
    plt.savefig("figures/fig4_mechanism_ablation.png", dpi=300, bbox_inches="tight")
    plt.savefig("figures/fig4_mechanism_ablation.pdf", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated 4 publication figures in figures/:", sorted(os.listdir("figures")))