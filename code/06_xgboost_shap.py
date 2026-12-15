import pandas as pd, numpy as np, xgboost as xgb, shap, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
df = pd.read_parquet("data/wbes_model.parquet")
df.loc[df["d30a"] > 4, "d30a"] = np.nan; df.loc[df["d30b"] > 4, "d30b"] = np.nan
df["ln_age"] = np.log1p(df["age"].clip(upper=df["age"].quantile(0.99)))
df["sector_code"] = pd.factorize(df["stra_sector"].astype(str))[0]
df["region_code"] = pd.factorize(df["region"].astype(str))[0]
feats = {"fi_share":"Foreign inputs share","k3f_share":"Supplier/customer credit","e6":"Foreign licensed technology",
 "b8":"Quality certification","l10":"Formal training","h1":"Product innovation","h5":"Process innovation",
 "h8":"R&D spending","ex_share":"Export share","exporter":"Exporter","c22b":"Website","c22a":"E-mail with clients/suppliers",
 "d30a":"Transport obstacle","d30b":"Customs obstacle","c6":"Power outages","ln_size":"Firm size (log)",
 "ln_age":"Firm age (log)","b2b":"Foreign ownership %","a7":"Part of larger firm","sector_code":"Sector",
 "region_code":"Region","year":"Survey year"}
perf = []
for y in ["sales_growth", "emp_growth"]:
    d = df[df[y].notna()].copy()
    d["target"] = d[y] - d.groupby("country")[y].transform("mean")   # within-survey: removes country-year shocks
    X = d[list(feats)].rename(columns=feats); t = d["target"]
    Xtr, Xte, ytr, yte = train_test_split(X, t, test_size=0.2, random_state=42)
    m = xgb.XGBRegressor(n_estimators=800, max_depth=6, learning_rate=0.03, subsample=0.8,
                         colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=42)
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    perf.append({"outcome": y, "N_train": len(Xtr), "N_test": len(Xte), "R2_test": round(r2_score(yte, p), 4),
                 "RMSE_test": round(mean_squared_error(yte, p) ** 0.5, 4)})
    print(perf[-1])
    Xs = Xte.sample(20000, random_state=42)
    sv = shap.TreeExplainer(m).shap_values(Xs)
    imp = pd.DataFrame({"feature": Xs.columns, "mean_abs_SHAP": np.abs(sv).mean(0)}).sort_values("mean_abs_SHAP", ascending=False)
    imp.round(5).to_csv(f"results/table4_shap_importance_{y}.csv", index=False)
    print(imp.round(5).to_string(index=False))
    shap.summary_plot(sv, Xs, show=False, max_display=22); plt.tight_layout()
    plt.savefig(f"results/figures/fig_shap_summary_{y}.png", dpi=300); plt.close()
    for f in ["Formal training", "Product innovation", "Export share", "Foreign inputs share", "Website"]:
        shap.dependence_plot(f, sv, Xs, interaction_index="Transport obstacle", show=False)
        plt.tight_layout(); plt.savefig(f"results/figures/fig_dep_{y}_{f.replace(' ','_')}.png", dpi=300); plt.close()
pd.DataFrame(perf).to_csv("results/table5_ml_performance.csv", index=False)
print("\nSaved: results/table4_*, table5_ml_performance.csv, results/figures/*.png")
