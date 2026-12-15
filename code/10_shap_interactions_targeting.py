import pandas as pd, numpy as np, xgboost as xgb, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
df = pd.read_parquet("data/wbes_model.parquet")
df.loc[df["d30a"] > 4, "d30a"] = np.nan; df.loc[df["d30b"] > 4, "d30b"] = np.nan
df["ln_age"] = np.log1p(df["age"].clip(upper=df["age"].quantile(0.99)))
df["sector_code"] = pd.factorize(df["stra_sector"].astype(str))[0]
df["region_code"] = pd.factorize(df["region"].astype(str))[0]
blocks = {"Supplier": ["fi_share","k3f_share","e6"], "Internal": ["b8","l10","h1","h5","h8"],
          "Customer": ["ex_share","exporter"], "Digital": ["c22b","c22a"]}
controls = ["ln_size","ln_age","b2b","a7","sector_code","region_code","year","d30a","d30b","c6"]
full = controls + sum(blocks.values(), [])
item2block = {f: b for b, fs in blocks.items() for f in fs}
P = dict(n_estimators=800, max_depth=6, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
         tree_method="hist", n_jobs=-1, random_state=42)
names = list(blocks); cons, inter_rows, pair_rows, tgt = [], [], [], []
for y in ["sales_growth", "emp_growth"]:
    d = df[df[y].notna()].copy()
    d["target"] = d[y] - d.groupby("country")[y].transform("mean")
    tr, te = train_test_split(d.index, test_size=0.2, random_state=42)
    mf = xgb.XGBRegressor(**P).fit(d.loc[tr, full], d.loc[tr, "target"])
    mc = xgb.XGBRegressor(**P).fit(d.loc[tr, controls], d.loc[tr, "target"])
    # (7) construct-level SHAP
    Xs = d.loc[te, full].sample(20000, random_state=42)
    C = pd.DataFrame(mf.get_booster().predict(xgb.DMatrix(Xs), pred_contribs=True)[:, :-1], columns=full)
    agg = {g: C[c].sum(axis=1).abs().mean() for g, c in {**blocks, "Controls": controls}.items()}
    tot = sum(agg.values())
    for g, v in agg.items(): cons.append({"outcome": y, "construct": g, "mean_abs_SHAP": v, "share_pct": 100*v/tot})
    # (1) SHAP interaction values
    Xi = Xs.iloc[:3000]
    I = mf.get_booster().predict(xgb.DMatrix(Xi), pred_interactions=True)[:, :-1, :-1]
    ix = {f: i for i, f in enumerate(full)}
    M = pd.DataFrame(0.0, index=names, columns=names)
    for a in names:
        for b in names:
            ia, ib = [ix[f] for f in blocks[a]], [ix[f] for f in blocks[b]]
            sub = I[:, ia][:, :, ib]
            s = sub.sum((1, 2)) - (np.trace(sub, axis1=1, axis2=2) if a == b else 0)
            M.loc[a, b] = np.abs(s).mean() * (1 if a == b else 2)
            if a < b or a == b: inter_rows.append({"outcome": y, "pair": f"{a} x {b}", "mean_abs_interaction": M.loc[a, b]})
    F = len(full)
    for i in range(F):
        for j in range(i+1, F):
            pair_rows.append({"outcome": y, "feature_1": full[i], "feature_2": full[j],
                              "block_1": item2block.get(full[i], "Control"), "block_2": item2block.get(full[j], "Control"),
                              "mean_abs_interaction": 2*np.abs(I[:, i, j]).mean()})
    plt.figure(figsize=(5, 4)); plt.imshow(M.values, cmap="Blues")
    plt.xticks(range(4), names, rotation=30); plt.yticks(range(4), names)
    for a in range(4):
        for b in range(4): plt.text(b, a, f"{M.values[a,b]:.4f}", ha="center", va="center", fontsize=8)
    plt.colorbar(label="mean |SHAP interaction|"); plt.title(f"SCI construct interactions: {y}")
    plt.tight_layout(); plt.savefig(f"results/figures/fig_interaction_heatmap_{y}.png", dpi=300); plt.close()
    # (5) targeting / lift
    yt = d.loc[te, "target"]; hg = (yt >= yt.quantile(0.9)).astype(int).values
    plt.figure(figsize=(5, 4))
    for name, m, cols in [("Controls only", mc, controls), ("Full model (with SCI)", mf, full)]:
        p = m.predict(d.loc[te, cols]); hits = hg[np.argsort(-p)]
        row = {"outcome": y, "model": name, "AUC_top_decile": roc_auc_score(hg, p)}
        for k in [0.05, 0.10, 0.20]:
            n = int(k*len(p)); row[f"precision_top{int(k*100)}"] = hits[:n].mean(); row[f"lift_top{int(k*100)}"] = hits[:n].mean()/hg.mean()
        tgt.append(row)
        plt.plot(np.arange(1, len(hits)+1)/len(hits), np.cumsum(hits)/hits.sum(), label=name)
    plt.plot([0, 1], [0, 1], "k--", label="Random"); plt.xlabel("Share of firms targeted (ranked by prediction)")
    plt.ylabel("Share of high-growth firms captured"); plt.legend(); plt.title(f"Cumulative gains: {y}")
    plt.tight_layout(); plt.savefig(f"results/figures/fig_gains_{y}.png", dpi=300); plt.close()
    print(f"done: {y}", flush=True)
cons = pd.DataFrame(cons); inter = pd.DataFrame(inter_rows); pairs = pd.DataFrame(pair_rows); tgt = pd.DataFrame(tgt)
cons.round(5).to_csv("results/table11_construct_shap.csv", index=False)
inter.round(5).to_csv("results/table12_construct_interactions.csv", index=False)
pairs.sort_values(["outcome","mean_abs_interaction"], ascending=[True, False]).round(5).to_csv("results/table12b_item_interactions.csv", index=False)
tgt.round(4).to_csv("results/table13_targeting_lift.csv", index=False)
print("\n(7) Construct-level SHAP:\n", cons.round(4).to_string(index=False))
print("\n(1) Construct interactions:\n", inter.round(5).to_string(index=False))
print("\n(1) Top 12 item-pair interactions per outcome:")
for y, g in pairs.groupby("outcome"): print(y); print(g.nlargest(12, "mean_abs_interaction").round(5).to_string(index=False))
print("\n(5) Targeting high-growth firms (top decile):\n", tgt.round(4).to_string(index=False))
