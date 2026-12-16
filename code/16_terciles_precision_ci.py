"""Step 16 - (A) Coefficient plot of external integration by tercile of internal integration (from table24);
(B) bootstrap 95% CIs for precision at the top 5/10/20% of predicted growth (same models, split and seed as
scripts 10 and 15) and for the gain from adding SCI."""
import numpy as np, pandas as pd, xgboost as xgb, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.model_selection import train_test_split

plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "stixsans",
                     "font.size": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
MM = 1 / 25.4
fmt = lambda t: t.replace("-", "−")
OUT = {"sales_growth": "Sales growth", "emp_growth": "Employment growth"}

# ------------------------------------------------------------------ (A) tercile coefficient plot
t = pd.read_csv("results/table24_sequencing_tests.csv")
dims = [("SCI_supplier", "Supplier", "#C8650A", "o"), ("SCI_customer", "Customer", "#3C64A8", "s"),
        ("SCI_digital", "Basic digital adoption", "#8C8C8C", "^")]
terc = ["Low", "Medium", "High"]
fig, axes = plt.subplots(1, 2, figsize=(150 * MM, 62 * MM))
for ci, y in enumerate(OUT):
    ax = axes[ci]
    s = t[(t.outcome == y) & (t.model == "Split by internal-integration tercile")]
    for j, (term, lab, col, mk) in enumerate(dims):
        g = s[s.term == term].set_index("group").reindex(terc)
        x = np.arange(3) + (j - 1) * 0.18
        ax.errorbar(x, g.coef, yerr=1.96 * g.se, fmt=mk, ms=3.6, color=col, ecolor=col, elinewidth=0.9,
                    capsize=0, mfc=col if term == "SCI_supplier" else "white", mew=0.9,
                    lw=0, zorder=3 if term == "SCI_supplier" else 2)
        if term == "SCI_supplier":
            ax.plot(x, g.coef, color=col, lw=0.6, ls="-", alpha=0.6, zorder=2)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{k}" for k in terc])
    ax.set_xlabel("Tercile of internal integration")
    if ci == 0: ax.set_ylabel("Coefficient (95% CI)")
    ax.set_title(OUT[y], fontsize=7, loc="left", pad=3)
    ax.text(-0.13, 1.06, "ab"[ci], transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom")
    d = t[(t.outcome == y) & (t.model == "High minus Low tercile") & (t.term == "SCI_supplier")].iloc[0]
    ax.text(0.98, 0.96, fmt(f"Supplier, high $-$ low: {d.coef:+.3f} (p = {d.p:.3f})"), transform=ax.transAxes,
            ha="right", va="top", fontsize=6, color="#C8650A")
hd = [Line2D([], [], marker=m, ls="", color=c, mfc=c if l == "Supplier" else "white", ms=3.6, label=l + " integration"
             if l != "Basic digital adoption" else l) for _, l, c, m in dims]
fig.tight_layout(w_pad=2.0, rect=(0, 0.08, 1, 1))
fig.legend(handles=hd, fontsize=6, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
for ext in ["pdf", "png"]:
    fig.savefig(f"results/figures/fig_sequencing_terciles.{ext}", dpi=600 if ext == "png" else None)
plt.close(fig)
print("Saved results/figures/fig_sequencing_terciles.(pdf|png)", flush=True)

# ------------------------------------------------------------------ (B) precision@k with bootstrap CIs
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
K = [0.05, 0.10, 0.20]; B = 500; rng = np.random.default_rng(42)

def prec_at(y, p, k):
    n = int(k * len(p)); top = np.argpartition(-p, n - 1)[:n]
    return y[top].mean()

rows = []
for y in OUT:
    d = df[df[y].notna()].copy()
    d["target"] = d[y] - d.groupby("country")[y].transform("mean")
    tr, te = train_test_split(d.index, test_size=0.2, random_state=42)
    yt = d.loc[te, "target"]; hg = (yt >= yt.quantile(0.9)).astype(int).values
    pc = xgb.XGBRegressor(**P).fit(d.loc[tr, controls], d.loc[tr, "target"]).predict(d.loc[te, controls])
    pf = xgb.XGBRegressor(**P).fit(d.loc[tr, full], d.loc[tr, "target"]).predict(d.loc[te, full])
    n = len(hg)
    boot = {k: {"c": [], "f": [], "d": []} for k in K}
    for _ in range(B):
        ix = rng.integers(0, n, n); yy = hg[ix]
        for k in K:
            c_, f_ = prec_at(yy, pc[ix], k), prec_at(yy, pf[ix], k)
            boot[k]["c"].append(c_); boot[k]["f"].append(f_); boot[k]["d"].append(f_ - c_)
    for k in K:
        c0, f0 = prec_at(hg, pc, k), prec_at(hg, pf, k)
        q = lambda v: np.percentile(v, [2.5, 97.5])
        rows.append({"outcome": y, "top_share": k, "precision_controls": c0, "precision_controls_CI": q(boot[k]["c"]).round(4).tolist(),
                     "precision_full": f0, "precision_full_CI": q(boot[k]["f"]).round(4).tolist(),
                     "gain": f0 - c0, "gain_CI_low": q(boot[k]["d"])[0], "gain_CI_high": q(boot[k]["d"])[1],
                     "share_boot_gain_le_0": float(np.mean(np.array(boot[k]["d"]) <= 0)), "N_test": n})
    print(f"done: {y}", flush=True)
R = pd.DataFrame(rows); R.round(4).to_csv("results/table26_precision_ci.csv", index=False)
pd.set_option("display.width", 200)
print(R.round(4).to_string(index=False))
print("\nSaved results/table26_precision_ci.csv")
