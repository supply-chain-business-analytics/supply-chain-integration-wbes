import pandas as pd, numpy as np, xgboost as xgb, lightgbm as lgb, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, roc_auc_score
from scipy.stats import spearmanr
df = pd.read_parquet("data/wbes_model.parquet")
df.loc[df["d30a"] > 4, "d30a"] = np.nan; df.loc[df["d30b"] > 4, "d30b"] = np.nan
df["ln_age"] = np.log1p(df["age"].clip(upper=df["age"].quantile(0.99)))
df["sector_code"] = pd.factorize(df["stra_sector"].astype(str))[0]
df["region_code"] = pd.factorize(df["region"].astype(str))[0]
blocks = {"Supplier": ["fi_share","k3f_share","e6"], "Internal": ["b8","l10","h1","h5","h8"],
          "Customer": ["ex_share","exporter"], "Digital": ["c22b","c22a"]}
controls = ["ln_size","ln_age","b2b","a7","sector_code","region_code","year","d30a","d30b","c6"]
full = controls + sum(blocks.values(), [])
item2b = {f: b for b, fs in blocks.items() for f in fs}
SEEDS = [1, 2, 3, 4, 5]
stab, cstab, bench, calib = [], [], [], []
for y in ["sales_growth", "emp_growth"]:
    d = df[df[y].notna()].copy()
    d["target"] = d[y] - d.groupby("country")[y].transform("mean")
    tr, te = train_test_split(d.index, test_size=0.2, random_state=42)
    Xte = d.loc[te, full]; yte = d.loc[te, "target"]; Xs = Xte.sample(10000, random_state=42)
    # (2) SHAP stability: 5 seeds x 80% bootstrap subsamples of the training set
    imps = []
    for sd in SEEDS:
        sub = pd.Index(np.random.default_rng(sd).choice(tr, int(0.8*len(tr)), replace=False))
        m = xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             tree_method="hist", n_jobs=-1, random_state=sd).fit(d.loc[sub, full], d.loc[sub, "target"])
        C = pd.DataFrame(m.get_booster().predict(xgb.DMatrix(Xs), pred_contribs=True)[:, :-1], columns=full)
        imp = C.abs().mean(); imps.append(imp)
        tot = sum(C[c].sum(axis=1).abs().mean() for c in list(blocks.values()) + [controls])
        for b, c in blocks.items(): cstab.append({"outcome": y, "seed": sd, "construct": b, "share_pct": 100*C[c].sum(axis=1).abs().mean()/tot})
        print(f"{y}: stability seed {sd} done", flush=True)
    I = pd.concat(imps, axis=1); R = I.rank(ascending=False)
    rho = [spearmanr(I.iloc[:, i], I.iloc[:, j])[0] for i in range(5) for j in range(i+1, 5)]
    for f in full:
        stab.append({"outcome": y, "feature": f, "block": item2b.get(f, "Control"), "mean_abs_SHAP": I.loc[f].mean(),
                     "cv_pct": 100*I.loc[f].std()/I.loc[f].mean(), "mean_rank": R.loc[f].mean(),
                     "min_rank": R.loc[f].min(), "max_rank": R.loc[f].max(), "spearman_mean_all_runs": np.mean(rho)})
    # (6) benchmarking on the same split
    imp_ = SimpleImputer(strategy="median").fit(d.loc[tr, full])
    def lin_X(idx):
        X = pd.DataFrame(imp_.transform(d.loc[idx, full]), columns=full, index=idx)
        X = pd.get_dummies(X, columns=["sector_code","region_code","year"], drop_first=True, dtype=float)
        return X
    Xl_tr = lin_X(tr); Xl_te = lin_X(te).reindex(columns=Xl_tr.columns, fill_value=0)
    hg = (yte >= yte.quantile(0.9)).astype(int)
    models = {
     "Baseline (training mean)": None,
     "Linear regression (OLS)": LinearRegression(),
     "Random forest": RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=50, max_samples=0.3, n_jobs=-1, random_state=42),
     "LightGBM": lgb.LGBMRegressor(n_estimators=800, learning_rate=0.03, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1),
     "XGBoost (controls only)": xgb.XGBRegressor(n_estimators=800, max_depth=6, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=42),
     "XGBoost (full, with SCI)": xgb.XGBRegressor(n_estimators=800, max_depth=6, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=42)}
    for name, m in models.items():
        if m is None: p = np.full(len(te), d.loc[tr, "target"].mean())
        elif name.startswith("Linear"): p = m.fit(Xl_tr, d.loc[tr, "target"]).predict(Xl_te)
        elif name.startswith("Random"): p = m.fit(imp_.transform(d.loc[tr, full]), d.loc[tr, "target"]).predict(imp_.transform(Xte))
        elif "controls only" in name: p = m.fit(d.loc[tr, controls], d.loc[tr, "target"]).predict(d.loc[te, controls])
        else: p = m.fit(d.loc[tr, full], d.loc[tr, "target"]).predict(Xte)
        bench.append({"outcome": y, "model": name, "R2": r2_score(yte, p), "RMSE": mean_squared_error(yte, p)**0.5,
                      "MAE": mean_absolute_error(yte, p), "AUC_top_decile": (roc_auc_score(hg, p) if m is not None else 0.5)})
        print(f"{y}: {name} R2={bench[-1]['R2']:.4f}", flush=True)
        if name == "XGBoost (full, with SCI)":
            q = pd.qcut(p, 10, labels=False, duplicates="drop")
            cal = pd.DataFrame({"pred": p, "actual": yte.values, "decile": q}).groupby("decile").mean()
            slope = np.polyfit(p, yte.values, 1)[0]
            for k, r in cal.iterrows(): calib.append({"outcome": y, "decile": int(k)+1, "mean_pred": r["pred"], "mean_actual": r["actual"], "calibration_slope": slope})
            plt.figure(figsize=(4.5, 4)); plt.plot(cal["pred"], cal["actual"], "o-", label="XGBoost (full)")
            lim = [min(cal.min()), max(cal.max())]; plt.plot(lim, lim, "k--", label="Perfect calibration")
            plt.xlabel("Mean predicted growth (decile)"); plt.ylabel("Mean actual growth"); plt.legend()
            plt.title(f"Calibration: {y} (slope {slope:.2f})"); plt.tight_layout()
            plt.savefig(f"results/figures/fig_calibration_{y}.png", dpi=300); plt.close()
stab = pd.DataFrame(stab); cstab = pd.DataFrame(cstab); bench = pd.DataFrame(bench); calib = pd.DataFrame(calib)
stab.round(5).to_csv("results/table14_shap_stability.csv", index=False)
cstab.round(3).to_csv("results/table14b_construct_share_by_seed.csv", index=False)
bench.round(5).to_csv("results/table15_model_benchmark.csv", index=False)
calib.round(5).to_csv("results/table16_calibration.csv", index=False)
print("\n(2) SHAP stability - top 12 features by mean importance:")
for y, g in stab.groupby("outcome"):
    print(y, "| mean Spearman rho between runs =", round(g["spearman_mean_all_runs"].iloc[0], 3))
    print(g.nlargest(12, "mean_abs_SHAP")[["feature","block","mean_abs_SHAP","cv_pct","mean_rank","min_rank","max_rank"]].round(4).to_string(index=False))
print("\n(2) Construct share across seeds (mean, sd):")
print(cstab.groupby(["outcome","construct"])["share_pct"].agg(["mean","std","min","max"]).round(2).to_string())
print("\n(6) Benchmark:\n", bench.round(4).to_string(index=False))
print("\n(6) Calibration slope:", calib.groupby("outcome")["calibration_slope"].first().round(3).to_dict())
