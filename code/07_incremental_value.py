import pandas as pd, numpy as np, xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
df = pd.read_parquet("data/wbes_model.parquet")
df.loc[df["d30a"] > 4, "d30a"] = np.nan; df.loc[df["d30b"] > 4, "d30b"] = np.nan
df["ln_age"] = np.log1p(df["age"].clip(upper=df["age"].quantile(0.99)))
df["sector_code"] = pd.factorize(df["stra_sector"].astype(str))[0]
df["region_code"] = pd.factorize(df["region"].astype(str))[0]
controls = ["ln_size","ln_age","b2b","a7","sector_code","region_code","year","d30a","d30b","c6"]
blocks = {"Supplier": ["fi_share","k3f_share","e6"], "Internal": ["b8","l10","h1","h5","h8"],
          "Customer": ["ex_share","exporter"], "Digital": ["c22b","c22a"]}
sets = {"Controls only": controls}
for b, c in blocks.items(): sets[f"Controls + {b}"] = controls + c
sets["Full model (all SCI)"] = controls + sum(blocks.values(), [])
rows = []
for y in ["sales_growth", "emp_growth"]:
    d = df[df[y].notna()].copy()
    d["target"] = d[y] - d.groupby("country")[y].transform("mean")
    kf = KFold(3, shuffle=True, random_state=42)
    for name, cols in sets.items():
        r2 = []
        for tr, te in kf.split(d):
            m = xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=42)
            m.fit(d.iloc[tr][cols], d.iloc[tr]["target"])
            r2.append(r2_score(d.iloc[te]["target"], m.predict(d.iloc[te][cols])))
        rows.append({"outcome": y, "model": name, "R2_mean": np.mean(r2), "R2_sd": np.std(r2)})
        print(f"{y:13s} | {name:22s} | R2 = {np.mean(r2):.4f} (sd {np.std(r2):.4f})", flush=True)
out = pd.DataFrame(rows)
base = out[out.model == "Controls only"].set_index("outcome")["R2_mean"]
out["delta_R2_vs_controls"] = out["R2_mean"] - out["outcome"].map(base)
out["pct_gain"] = 100 * out["delta_R2_vs_controls"] / out["outcome"].map(base)
out.round(5).to_csv("results/table6_incremental_value.csv", index=False)
print("\n", out.round(4).to_string(index=False))
