"""Step 15 - Figures for decision relevance and heterogeneity:
(A) ROC and precision-recall curves for identifying high-growth firms (top decile of within-survey growth),
    controls-only vs full model, using exactly the models, split and seed of script 10, with bootstrap CIs;
(B) forest plot of internal-integration coefficients by subgroup (from table7, with BH-adjusted significance)."""
import numpy as np, pandas as pd, xgboost as xgb, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
from statsmodels.stats.multitest import multipletests

plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "stixsans",
                     "font.size": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "svg.fonttype": "path",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
MM = 1 / 25.4
fmt = lambda t: t.replace("-", "\u2212")
from matplotlib.ticker import MaxNLocator
COL = {"Controls only": "#8C8C8C", "Full model (with SCI)": "#3C64A8"}
OUT = {"sales_growth": "Sales growth", "emp_growth": "Employment growth"}

# ------------------------------------------------------------------ (A) ROC and PR
df = pd.read_parquet("data/wbes_model.parquet")
df.loc[df["d30a"] > 4, "d30a"] = np.nan; df.loc[df["d30b"] > 4, "d30b"] = np.nan
df["ln_age"] = np.log1p(df["age"].clip(upper=df["age"].quantile(0.99)))
df["sector_code"] = pd.factorize(df["stra_sector"].astype(str))[0]
df["region_code"] = pd.factorize(df["region"].astype(str))[0]
blocks = {"Supplier": ["fi_share", "k3f_share", "e6"], "Internal": ["b8", "l10", "h1", "h5", "h8"],
          "Customer": ["ex_share", "exporter"], "Digital": ["c22b", "c22a"]}
controls = ["ln_size", "ln_age", "b2b", "a7", "sector_code", "region_code", "year", "d30a", "d30b", "c6"]
full = controls + sum(blocks.values(), [])
P = dict(n_estimators=800, max_depth=6, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
         tree_method="hist", n_jobs=-1, random_state=42)
rng = np.random.default_rng(42); B = 500
summ, curves = [], {}
for y in ["sales_growth", "emp_growth"]:
    d = df[df[y].notna()].copy()
    d["target"] = d[y] - d.groupby("country")[y].transform("mean")
    tr, te = train_test_split(d.index, test_size=0.2, random_state=42)
    yt = d.loc[te, "target"]; hg = (yt >= yt.quantile(0.9)).astype(int).values
    preds = {}
    for name, cols in [("Controls only", controls), ("Full model (with SCI)", full)]:
        m = xgb.XGBRegressor(**P).fit(d.loc[tr, cols], d.loc[tr, "target"])
        preds[name] = m.predict(d.loc[te, cols])
    curves[y] = {"hg": hg, "preds": preds}
    n = len(hg); dauc, dap = [], []
    pc, pf = preds["Controls only"], preds["Full model (with SCI)"]
    for _ in range(B):
        ix = rng.integers(0, n, n)
        if hg[ix].min() == hg[ix].max(): continue
        dauc.append(roc_auc_score(hg[ix], pf[ix]) - roc_auc_score(hg[ix], pc[ix]))
        dap.append(average_precision_score(hg[ix], pf[ix]) - average_precision_score(hg[ix], pc[ix]))
    for name, p in preds.items():
        summ.append({"outcome": y, "model": name, "AUC": roc_auc_score(hg, p), "AP": average_precision_score(hg, p),
                     "prevalence": hg.mean(), "N_test": n})
    summ.append({"outcome": y, "model": "Difference (full - controls)",
                 "AUC": roc_auc_score(hg, pf) - roc_auc_score(hg, pc),
                 "AP": average_precision_score(hg, pf) - average_precision_score(hg, pc),
                 "AUC_CI_low": np.percentile(dauc, 2.5), "AUC_CI_high": np.percentile(dauc, 97.5),
                 "AP_CI_low": np.percentile(dap, 2.5), "AP_CI_high": np.percentile(dap, 97.5),
                 "bootstrap_reps": len(dauc), "N_test": n})
    print(f"done: {y}", flush=True)
S = pd.DataFrame(summ); S.round(4).to_csv("results/table25_roc_pr_summary.csv", index=False)
print(S.round(4).to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(120 * MM, 104 * MM))
letters = iter("abcd")
for r, y in enumerate(["sales_growth", "emp_growth"]):
    hg, preds = curves[y]["hg"], curves[y]["preds"]
    dif = S[(S.outcome == y) & (S.model.str.startswith("Difference"))].iloc[0]
    axr, axp = axes[r, 0], axes[r, 1]
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(hg, p); prec, rec, _ = precision_recall_curve(hg, p)
        auc, ap = roc_auc_score(hg, p), average_precision_score(hg, p)
        lab = "Controls only" if name.startswith("Controls") else "Full (with SCI)"
        axr.plot(fpr, tpr, color=COL[name], lw=1.0, label=f"{lab}  AUC = {auc:.3f}")
        axp.plot(rec, prec, color=COL[name], lw=1.0, label=f"{lab}  AP = {ap:.3f}")
    axr.plot([0, 1], [0, 1], ls="--", lw=0.6, color="#BBBBBB", label="Random")
    axp.axhline(hg.mean(), ls="--", lw=0.6, color="#BBBBBB", label=f"Base rate = {hg.mean():.2f}")
    axr.set_xlabel("False-positive rate"); axr.set_ylabel("True-positive rate")
    axp.set_xlabel("Recall"); axp.set_ylabel("Precision")
    axr.set_xlim(0, 1); axr.set_ylim(0, 1); axp.set_xlim(0, 1); axp.set_ylim(0, 0.6)
    axr.text(0.97, 0.05, fmt(f"$\\Delta$AUC = {dif.AUC:+.4f}\n95% CI [{dif.AUC_CI_low:+.4f}, {dif.AUC_CI_high:+.4f}]"),
             ha="right", va="bottom", fontsize=6, transform=axr.transAxes)
    axp.text(0.97, 0.42, fmt(f"$\\Delta$AP = {dif.AP:+.4f}\n95% CI [{dif.AP_CI_low:+.4f}, {dif.AP_CI_high:+.4f}]"),
             ha="right", va="bottom", fontsize=6, transform=axp.transAxes)
    for a_, t in [(axr, f"ROC: {OUT[y].lower()}"), (axp, f"Precision-recall: {OUT[y].lower()}")]:
        a_.set_title(t, fontsize=7, loc="left", pad=3)
        a_.text(-0.2, 1.06, next(letters), transform=a_.transAxes, fontsize=8.5, fontweight="bold", va="bottom")
        a_.legend(fontsize=5.8, loc="upper right" if a_ is axp else "upper left", handlelength=1.6)
fig.tight_layout(w_pad=2.0, h_pad=1.6)
for ext in ["pdf", "png"]:
    fig.savefig(f"results/figures/fig_roc_pr.{ext}", dpi=600 if ext == "png" else None)
plt.close(fig)

# ------------------------------------------------------------------ (B) Forest plot
h = pd.read_csv("results/table7_heterogeneity.csv")
h["p_BH"] = multipletests(h["p"], method="fdr_bh")[1]
h["group"] = h["group"].astype(str)
names = {("size", "1.0"): "Small (<20)", ("size", "2.0"): "Medium (20-99)", ("size", "3.0"): "Large (100+)",
         ("sector_MS", "Manufacturing"): "Manufacturing", ("sector_MS", "Services"): "Services",
         ("region", "1"): "Sub-Saharan Africa", ("region", "2"): "East Asia & Pacific",
         ("region", "3"): "Europe & Central Asia", ("region", "4"): "Latin America & Caribbean",
         ("region", "5"): "MENAAP", ("region", "6"): "South Asia"}
order = list(names)
pooled = {}
try:
    t3 = pd.read_csv("results/table3_regressions.csv")
    for y in OUT:
        pooled[y] = t3[(t3.outcome == y) & (t3.model == "M2_dimensions") & (t3.term == "SCI_internal")]["coef"].iloc[0]
except Exception:
    pass
hi = h[h.term == "SCI_internal"].copy()
fig, axes = plt.subplots(1, 2, figsize=(150 * MM, 84 * MM), sharey=True)
ypos = []; labels = []; yy = 0
for split, title in [("size", "Firm size"), ("sector_MS", "Sector"), ("region", "Region")]:
    labels.append((yy, title, True)); yy -= 1
    for k in [o for o in order if o[0] == split]:
        labels.append((yy, names[k], False)); ypos.append((k, yy)); yy -= 1
    yy -= 0.4
for ci, y in enumerate(OUT):
    ax = axes[ci]; g = hi[hi.outcome == y].set_index(["split", "group"])
    for k, yv in ypos:
        if k not in g.index: continue
        r = g.loc[k]; lo, up = r.coef - 1.96 * r.se, r.coef + 1.96 * r.se
        sig = r.p_BH < 0.05
        ax.plot([lo, up], [yv, yv], color="#3C64A8", lw=0.9)
        ax.plot(r.coef, yv, marker="o", ms=3.6, mfc="#3C64A8" if sig else "white", mec="#3C64A8", mew=0.9)
    ax.axvline(0, color="#999999", lw=0.6)
    if y in pooled: ax.axvline(pooled[y], color="#C8650A", lw=0.8, ls="--")
    ax.set_title(OUT[y], fontsize=7, loc="left", pad=3)
    ax.set_xlabel("Internal-integration coefficient (95% CI)")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.text(-0.07 if ci else -0.62, 1.07, "ab"[ci], transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom")
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks([l[0] for l in labels])
axes[0].set_yticklabels([l[1] for l in labels])
for t, l in zip(axes[0].get_yticklabels(), labels):
    if l[2]: t.set_fontweight("bold")
axes[0].set_ylim(yy + 0.6, 0.6)
from matplotlib.lines import Line2D
hd = [Line2D([], [], marker="o", ls="", mfc="#3C64A8", mec="#3C64A8", ms=3.6, label="BH-adjusted p < 0.05"),
      Line2D([], [], marker="o", ls="", mfc="white", mec="#3C64A8", ms=3.6, label="not significant after BH"),
      Line2D([], [], color="#C8650A", ls="--", lw=0.8, label="pooled estimate (Model M2)")]
fig.tight_layout(w_pad=1.5, rect=(0, 0.07, 1, 1))
fig.legend(handles=hd, fontsize=5.8, loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.0))
for ext in ["pdf", "png"]:
    fig.savefig(f"results/figures/fig_forest_internal.{ext}", dpi=600 if ext == "png" else None)
plt.close(fig)
print("\nSaved results/table25_roc_pr_summary.csv, results/figures/fig_roc_pr.(pdf|png), fig_forest_internal.(pdf|png)")
