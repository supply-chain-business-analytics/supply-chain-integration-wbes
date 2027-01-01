"""Figure S1 (Online Supplement): capability along the growth distribution, Study 1. Reads aggregate results only.
Usage (from the repository root): python code/27_supplement_figure.py [outdir]"""
import os, sys
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/figures"; os.makedirs(OUT, exist_ok=True)
have = {x.name for x in fm.fontManager.ttflist}; FONT = next((x for x in ("Liberation Sans", "Arial", "Helvetica") if x in have), "DejaVu Sans")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [FONT, "DejaVu Sans"], "font.size": 8, "axes.linewidth": .6, "xtick.major.width": .6,
    "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
B, O, G = "#0B4F8A", "#D1610A", "#7A7A7A"
U, V = pd.read_csv("results/table17_quantile_regression.csv"), pd.read_csv("results/table22_weighted_quantile.csv")
U = U[U["quantile"] != "OLS (mean)"].copy(); U["quantile"] = U["quantile"].astype(float)
f, ax = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=True, gridspec_kw=dict(wspace=.10))
for a, o, s, t in ((ax[0], "sales_growth", "a", "Sales growth"), (ax[1], "emp_growth", "b", "Employment growth")):
    u = U[(U.outcome == o) & (U.term == "SCI_internal")].sort_values("quantile"); v = V[(V.outcome == o) & (V.term == "SCI_internal")].sort_values("quantile")
    a.axhline(0, color=G, lw=.6); m = v.merge(u, on="quantile")
    for r in m.itertuples(): a.plot([r.quantile]*2, [r.coef, r.coef_weighted], color=G, lw=.6, ls=(0, (1, 1.5)))
    a.plot(v["quantile"], v.coef_weighted, color=O, lw=1.4, marker="D", ms=4.5, mfc="white", mew=1.2); a.plot(u["quantile"], u.coef, color=B, lw=1.4, marker="o", ms=4.5)
    a.text(.935, v.coef_weighted.iloc[-1], "Weighted", color=O, va="center"); a.text(.935, u.coef.iloc[-1], "Unweighted", color=B, va="center")
    a.set(xlim=(.06, 1.10), xticks=[.1, .25, .5, .75, .9], xlabel="Quantile of growth (slowest to fastest)"); a.set_xticklabels(["10th", "25th", "50th", "75th", "90th"]); a.spines["bottom"].set_bounds(.1, .9)
    a.text(0, 1.04, f"({s})", transform=a.transAxes, weight="bold", fontsize=9, va="bottom"); a.text(0, 1.04, "       " + t, transform=a.transAxes, va="bottom")
ax[0].set_ylabel("Coefficient of internal capability"); ax[1].spines["left"].set_visible(False); ax[1].tick_params(left=False)
for e in ("pdf", "svg", "png"): f.savefig(f"{OUT}/figS1_growth_distribution.{e}", bbox_inches="tight", pad_inches=.03, dpi=300)
print(U[U.term == "SCI_internal"][["outcome", "quantile", "coef"]].to_string(index=False))
