"""Step 13 - Reviewer robustness: measurement validity, coefficient stability (Oster bounds),
survey-weighted XGBoost, survey-weighted quantile regression and multiple-testing corrections."""
import os, warnings
import numpy as np, pandas as pd, patsy
import statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import xgboost as xgb, shap
warnings.filterwarnings("ignore")
N_TREES = int(os.environ.get("N_TREES", 800))

df = pd.read_parquet("data/wbes_model.parquet")
df.loc[df["d30a"] > 4, "d30a"] = np.nan; df.loc[df["d30b"] > 4, "d30b"] = np.nan
df["ln_age"] = np.log1p(df["age"].clip(upper=df["age"].quantile(0.99)))
df["survey"] = df["country"].astype(str)
items = {"supplier": ["fi_share", "k3f_share", "e6"], "internal": ["b8", "l10", "h1", "h5", "h8"],
         "customer": ["ex_share", "exporter"], "digital": ["c22b", "c22a"]}
labels = {"fi_share": "Foreign inputs share", "k3f_share": "Supplier/customer credit", "e6": "Foreign licensed technology",
          "b8": "Quality certification", "l10": "Formal training", "h1": "Product innovation", "h5": "Process innovation",
          "h8": "R&D spending", "ex_share": "Export share", "exporter": "Exporter", "c22b": "Website",
          "c22a": "E-mail with clients/suppliers"}
allitems = sum(items.values(), [])
sci = ["SCI_supplier", "SCI_internal", "SCI_customer", "SCI_digital"]
for c in allitems:
    df["z_" + c] = (df[c] - df[c].mean()) / df[c].std()
Y = ["sales_growth", "emp_growth"]
ctrl = "ln_size + ln_age + b2b + C(stra_sector) + C(survey)"

# ---------------------------------------------------------------- A. Measurement
print("=" * 70 + "\nA. MEASUREMENT VALIDITY\n" + "=" * 70)
corr = df[allitems].corr().round(3)
corr.to_csv("results/table18_item_correlations.csv")
print("Item correlations:\n" + corr.to_string())

def pc1(cols, ref):
    Z = df[["z_" + c for c in cols]]
    ok = Z.notna().all(axis=1)
    X = Z[ok].values
    vals, vecs = np.linalg.eigh(np.cov(X, rowvar=False))
    load = vecs[:, -1]
    s = pd.Series(np.nan, index=df.index); s[ok] = X @ load
    if s.corr(df[ref]) < 0:
        s, load = -s, -load
    return (s - s.mean()) / s.std(), load, vals[-1] / vals.sum(), int(ok.sum())

pca_rows = []
for dim, cols in items.items():
    s, load, share, n = pc1(cols, "SCI_" + dim)
    df["PC_" + dim] = s
    for c, l in zip(cols, load):
        pca_rows.append({"dimension": dim, "item": labels[c], "loading": round(l, 3),
                         "variance_share_PC1": round(share, 3), "N_complete": n})
pca = pd.DataFrame(pca_rows); pca.to_csv("results/table18b_pca_loadings.csv", index=False)
print("\nFirst-principal-component loadings:\n" + pca.to_string(index=False))
df["SUP_noCredit"] = df[["z_fi_share", "z_e6"]].mean(axis=1)

def fit(y, terms):
    d = df[[y, "wt", "survey", "stra_sector", "ln_size", "ln_age", "b2b"] + terms].dropna()
    m = smf.wls(f"{y} ~ {' + '.join(terms)} + {ctrl}", data=d, weights=d["wt"]).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["survey"])[0]})
    return m, d

base = ["SCI_supplier", "SCI_internal", "SCI_customer", "SCI_digital"]
def swap(old, new): return [x for t in base for x in (new if t == old else [t])]
specs = {
    "Baseline (equal-weight indices)": base,
    "Supplier: foreign inputs only": swap("SCI_supplier", ["z_fi_share"]),
    "Supplier: without trade credit": swap("SCI_supplier", ["SUP_noCredit"]),
    "Supplier: first principal component": swap("SCI_supplier", ["PC_supplier"]),
    "Supplier: items entered separately": swap("SCI_supplier", ["z_fi_share", "z_k3f_share", "z_e6"]),
    "Internal: first principal component": swap("SCI_internal", ["PC_internal"]),
    "Customer: export share only": swap("SCI_customer", ["z_ex_share"]),
    "Customer: exporter dummy only": swap("SCI_customer", ["exporter"]),
    "Digital: items entered separately": swap("SCI_digital", ["z_c22b", "z_c22a"]),
    "All dimensions: principal components": ["PC_supplier", "PC_internal", "PC_customer", "PC_digital"],
    "Item level: all 12 items": ["z_" + c for c in allitems],
}
rows = []
for y in Y:
    for name, terms in specs.items():
        m, d = fit(y, terms)
        for k in terms:
            rows.append({"outcome": y, "spec": name, "term": k, "coef": m.params[k], "se": m.bse[k],
                         "p": m.pvalues[k], "N": int(m.nobs), "R2": m.rsquared})
        print(f"{y:12s} | {name:38s} | N={int(m.nobs):7,} | " +
              "  ".join(f"{k}={m.params[k]:+.4f}{'*' if m.pvalues[k] < 0.05 else ' '}" for k in terms), flush=True)
pd.DataFrame(rows).round(5).to_csv("results/table19_alternative_measures.csv", index=False)

# ---------------------------------------------------------------- B. Coefficient stability (Oster 2019)
print("\n" + "=" * 70 + "\nB. COEFFICIENT STABILITY (Oster 2019, Rmax = 1.3 x R2_full)\n" + "=" * 70)
orows = []
for y in Y:
    mf, d = fit(y, base)
    ms = smf.wls(f"{y} ~ {' + '.join(base)} + C(survey)", data=d, weights=d["wt"]).fit()
    rf, rs = mf.rsquared, ms.rsquared; rmax = min(1.0, 1.3 * rf)
    for k in base:
        bf, bs = mf.params[k], ms.params[k]
        delta = bf * (rf - rs) / ((bs - bf) * (rmax - rf)) if bs != bf else np.inf
        bstar = bf - (bs - bf) * (rmax - rf) / (rf - rs) if rf != rs else np.nan
        orows.append({"outcome": y, "term": k, "beta_short": bs, "R2_short": rs, "beta_full": bf, "R2_full": rf,
                      "Rmax": rmax, "delta_for_beta0": delta, "beta_star_delta1": bstar})
        print(f"{y:12s} | {k:13s} | b_short={bs:+.4f} b_full={bf:+.4f} | R2 {rs:.4f}->{rf:.4f} | "
              f"delta={delta:+.2f} | beta*(delta=1)={bstar:+.4f}", flush=True)
pd.DataFrame(orows).round(5).to_csv("results/table20_oster_bounds.csv", index=False)

# ---------------------------------------------------------------- C. Survey-weighted XGBoost
print("\n" + "=" * 70 + "\nC. SURVEY-WEIGHTED XGBOOST\n" + "=" * 70)
df["sector_code"] = pd.factorize(df["stra_sector"].astype(str))[0]
df["region_code"] = pd.factorize(df["region"].astype(str))[0]
feats = dict(labels, **{"d30a": "Transport obstacle", "d30b": "Customs obstacle", "c6": "Power outages",
             "ln_size": "Firm size (log)", "ln_age": "Firm age (log)", "b2b": "Foreign ownership %",
             "a7": "Part of larger firm", "sector_code": "Sector", "region_code": "Region", "year": "Survey year"})
construct = {labels[c]: dim for dim, cols in items.items() for c in cols}
xrows, irows = [], []
for y in Y:
    d = df[df[y].notna()].copy()
    d["target"] = d[y] - d.groupby("country")[y].transform("mean")
    X = d[list(feats)].rename(columns=feats); t = d["target"]; w = d["wt"] / d["wt"].mean()
    Xtr, Xte, ytr, yte, wtr, wte = train_test_split(X, t, w, test_size=0.2, random_state=42)
    Xs = Xte.sample(min(20000, len(Xte)), random_state=42)
    imp = {}
    for kind, sw in [("unweighted", None), ("survey-weighted", wtr)]:
        m = xgb.XGBRegressor(n_estimators=N_TREES, max_depth=6, learning_rate=0.03, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=42)
        m.fit(Xtr, ytr, sample_weight=sw)
        p = m.predict(Xte)
        sv = np.abs(shap.TreeExplainer(m).shap_values(Xs)).mean(0)
        imp[kind] = pd.Series(sv, index=Xs.columns)
        tot = imp[kind].sum()
        shares = {f"share_{dim}": round(float(imp[kind][[c for c in imp[kind].index if construct.get(c) == dim]].sum() / tot), 4)
                  for dim in items}
        xrows.append({"outcome": y, "model": kind, "R2_test_unweighted": round(r2_score(yte, p), 4),
                      "R2_test_weighted": round(r2_score(yte, p, sample_weight=wte), 4), **shares})
        print(xrows[-1], flush=True)
    rho = spearmanr(imp["unweighted"], imp["survey-weighted"]).correlation
    sci_items = [labels[c] for c in allitems]
    rho_sci = spearmanr(imp["unweighted"][sci_items], imp["survey-weighted"][sci_items]).correlation
    xrows[-1]["spearman_all_features"] = round(rho, 3); xrows[-1]["spearman_SCI_items"] = round(rho_sci, 3)
    print(f"{y}: Spearman rank correlation of mean|SHAP| (all features) = {rho:.3f}; SCI items only = {rho_sci:.3f}")
    for f in imp["unweighted"].index:
        irows.append({"outcome": y, "feature": f, "mean_abs_SHAP_unweighted": imp["unweighted"][f],
                      "mean_abs_SHAP_weighted": imp["survey-weighted"][f]})
pd.DataFrame(xrows).to_csv("results/table21_weighted_xgboost.csv", index=False)
pd.DataFrame(irows).round(5).to_csv("results/table21b_weighted_shap_importance.csv", index=False)

# ---------------------------------------------------------------- D. Survey-weighted quantile regression
print("\n" + "=" * 70 + "\nD. SURVEY-WEIGHTED QUANTILE REGRESSION (Canay two-step, weighted)\n" + "=" * 70)
rhsq = " + ".join(sci) + " + ln_size + ln_age + b2b + C(stra_sector)"
qrows = []
for y in Y:
    d = df[[y, "country", "stra_sector", "ln_size", "ln_age", "b2b", "wt"] + sci].dropna().copy()
    d["w"] = d["wt"].clip(upper=d["wt"].quantile(0.99)); d["w"] = d["w"] / d["w"].mean()
    wm = (d[y] * d["w"]).groupby(d["country"]).transform("sum") / d["w"].groupby(d["country"]).transform("sum")
    d["yw"] = d[y] - wm
    d["stra_sector"] = d["stra_sector"].astype(str)
    yy, XX = patsy.dmatrices(f"yw ~ {rhsq}", d, return_type="dataframe")
    ww = d.loc[yy.index, "w"]
    for q in [0.10, 0.50, 0.90]:
        # rho_q(w*u) = w*rho_q(u) for w>0, so scaling rows by w gives the weighted check-loss estimator
        m = sm.QuantReg(yy.mul(ww, axis=0), XX.mul(ww, axis=0)).fit(q=q, max_iter=5000)
        for k in sci:
            qrows.append({"outcome": y, "quantile": q, "term": k, "coef_weighted": m.params[k], "se": m.bse[k],
                          "p": m.pvalues[k], "N": int(m.nobs)})
        print(f"{y} | q={q:.2f} | N={int(m.nobs):,} | " +
              "  ".join(f"{k[4:]}={m.params[k]:+.4f}{'*' if m.pvalues[k] < 0.05 else ' '}" for k in sci), flush=True)
qw = pd.DataFrame(qrows)
if os.path.exists("results/table17_quantile_regression.csv"):
    t17 = pd.read_csv("results/table17_quantile_regression.csv")
    t17 = t17[t17["quantile"] != "OLS (mean)"].copy(); t17["quantile"] = t17["quantile"].astype(float).round(2)
    qw["quantile"] = qw["quantile"].round(2)
    qw = qw.merge(t17[["outcome", "quantile", "term", "coef"]].rename(columns={"coef": "coef_unweighted"}),
                  on=["outcome", "quantile", "term"], how="left")
qw.round(5).to_csv("results/table22_weighted_quantile.csv", index=False)

# ---------------------------------------------------------------- E. Multiple testing in heterogeneity analysis
print("\n" + "=" * 70 + "\nE. MULTIPLE-TESTING CORRECTION (heterogeneity, table7)\n" + "=" * 70)
h = pd.read_csv("results/table7_heterogeneity.csv")
h["p_BH_all"] = multipletests(h["p"], method="fdr_bh")[1]
h["p_Holm_all"] = multipletests(h["p"], method="holm")[1]
h["p_BH_within_outcome"] = h.groupby("outcome")["p"].transform(lambda s: multipletests(s, method="fdr_bh")[1])
h.round(5).to_csv("results/table23_heterogeneity_multiple_testing.csv", index=False)
print(f"Tests: {len(h)} | p<0.05 raw: {(h.p < 0.05).sum()} | BH (all): {(h.p_BH_all < 0.05).sum()} | "
      f"Holm (all): {(h.p_Holm_all < 0.05).sum()} | BH within outcome: {(h.p_BH_within_outcome < 0.05).sum()}")
print("\nTests significant at p<0.05 before correction:")
print(h[h.p < 0.05][["outcome", "split", "group", "term", "coef", "p", "p_BH_all", "p_Holm_all"]].round(4).to_string(index=False))
print("\nSaved: results/table18*, table19, table20, table21*, table22, table23 CSVs")
