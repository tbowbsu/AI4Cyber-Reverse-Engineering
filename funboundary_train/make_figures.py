"""
Figures and a LaTeX table for the report, from results/results.json.
Static figures for an IEEE two-column paper (3.5 in column width), PNG (300 dpi) + PDF.
Colors: reference palette categorical slots 1-3 (validated all-pairs, CVD-safe).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = json.load(open("results/results.json"))
os.makedirs("figures", exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": "#bdbdbd", "axes.spines.top": False, "axes.spines.right": False,
})

LABELS = {
    "baseline": "Heuristic",
    "E1_handbook": "E1\nhandbook",
    "E2a_real_orig": "E2a\nrealistic",
    "E2b_real_fix": "E2b\n+fix",
    "E2c_real_wt": "E2c\n+wt. loss",
}


def style(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1.08)


def save(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---- Fig 1: P/R/F1 per method on the realistic lua test set ----
keys = [k for k in LABELS if k in R]
SEEDS = json.load(open("results/seeds.json")) if os.path.exists("results/seeds.json") else {}


def all_runs(k):  # seed 0 from results.json, plus extra seeds if present
    return [R[k]["test_real"]] + [v for _s, v in sorted(SEEDS.get(k, {}).items())]


fig, ax = plt.subplots(figsize=(3.5, 2.3))
w = 0.26
for j, (metric, color) in enumerate([("precision", BLUE), ("recall", ORANGE), ("f1", AQUA)]):
    xs = [i + (j - 1) * w for i in range(len(keys))]
    runs = [[r[metric] for r in all_runs(k)] for k in keys]
    vals = [sum(r) / len(r) for r in runs]
    errs = [(sum((x - v) ** 2 for x in r) / (len(r) - 1)) ** 0.5 if len(r) > 1 else 0
            for r, v in zip(runs, vals)]
    ax.bar(xs, vals, width=w - 0.03, color=color, label=metric.capitalize() if metric != "f1" else "F1",
           edgecolor="white", linewidth=0.8, yerr=errs,
           error_kw={"elinewidth": 0.7, "capsize": 1.5, "ecolor": TEXT2})
    if metric == "f1":  # direct-label the headline metric only
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=TEXT)
ax.set_xticks(range(len(keys)))
ax.set_xticklabels([LABELS[k] for k in keys])
ax.set_ylabel("Score (function starts)")
style(ax)
ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16))
save(fig, "fig1_methods")

# ---- Fig 2: compiler generalization, F1 by optimization level (small multiples) ----
opts = ["O0", "O1", "O2", "O3"]
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
for ax, (exp, title) in zip(axes, [("E2c_real_wt", "Trained on gcc + clang"),
                                   ("E3_gcc_only", "Trained on gcc only")]):
    if exp not in R:
        continue
    pb = R[exp]["per_binary"]
    for j, (cc, color) in enumerate([("gcc", BLUE), ("clang", ORANGE)]):
        xs = [i + (j - 0.5) * 0.38 for i in range(4)]
        ax.bar(xs, [pb[f"{cc}-{o}"]["f1"] for o in opts], width=0.35, color=color,
               label=f"lua built with {cc}", edgecolor="white", linewidth=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(opts)
    ax.set_title(title, color=TEXT)
    style(ax)
axes[0].set_ylabel("F1 on lua")
axes[0].legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(1.05, 1.32))
save(fig, "fig2_compiler")

# ---- Fig 3: validation F1 per epoch ----
fig, ax = plt.subplots(figsize=(3.5, 2.0))
for exp, color, name in [("E2a_real_orig", BLUE, "E2a original Bi-LSTM"),
                         ("E2b_real_fix", ORANGE, "E2b fixed Bi-LSTM"),
                         ("E2c_real_wt", AQUA, "E2c fixed + weighted loss")]:
    if exp not in R:
        continue
    h = R[exp]["history"]
    ax.plot([e["epoch"] for e in h], [e["f1"] for e in h], color=color, linewidth=1.6,
            marker="o", markersize=3, label=name)
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation F1")
ax.yaxis.grid(True, color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower right")
save(fig, "fig3_training")

# ---- LaTeX table ----
TABLE_NAMES = {"baseline": "Heuristic baseline (ret/padding)",
               "E1_handbook": "E1 handbook sampling",
               "E2a_real_orig": "E2a realistic windows",
               "E2b_real_fix": "E2b + Bi-LSTM fix",
               "E2c_real_wt": "E2c + weighted loss",
               "E3_gcc_only": "E3 trained on gcc only"}
rows = []
for k in keys + (["E3_gcc_only"] if "E3_gcc_only" in R else []):
    t = R[k]["test_real"]
    name = TABLE_NAMES[k]
    rows.append(f"{name} & {t['precision']:.3f} & {t['recall']:.3f} & {t['f1']:.3f} \\\\")
if "test_handbook_style" in R.get("E1_handbook", {}):
    t = R["E1_handbook"]["test_handbook_style"]
    rows.insert(2, f"E1 on handbook-style test & {t['precision']:.3f} & "
                   f"{t['recall']:.3f} & {t['f1']:.3f} \\\\")
table = ("\\begin{table}[t]\n\\centering\n\\caption{Function start identification on unseen "
         "lua binaries (gcc and clang, O0--O3)}\n\\label{tab:results}\n"
         "\\begin{tabular}{lccc}\n\\hline\nMethod & Precision & Recall & F1 \\\\\n\\hline\n"
         + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n\\end{table}\n")
open("figures/results_table.tex", "w").write(table)
print(table)
print("figures written to figures/")
