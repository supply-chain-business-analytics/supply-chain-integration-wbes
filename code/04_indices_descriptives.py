import pandas as pd, numpy as np
df = pd.read_parquet("data/wbes_clean.parquet")
z = lambda s: (s - s.mean()) / s.std()
def index(cols, minn):
    Z = pd.concat([z(df[c]) for c in cols], axis=1)
    return Z.mean(axis=1).where(Z.notna().sum(axis=1) >= minn)
def alpha(cols):
    X = df[cols].dropna(); k = len(cols)
    return round(k / (k - 1) * (1 - X.var().sum() / X.sum(axis=1).var()), 3)
df["k3f_share"] = df["k3f"] / 100
df["fi_share"]  = df["foreign_inputs_share"] / 100
df["ex_share"]  = df["export_share"] / 100
blocks = {
 "SCI_supplier": (["fi_share","k3f_share","e6"], 2),
 "SCI_internal": (["b8","l10","h1","h5","h8"], 3),
 "SCI_customer": (["ex_share","exporter"], 1),
 "SCI_digital":  (["c22b","c22a"], 1)}
rel = []
for name, (cols, m) in blocks.items():
    df[name] = index(cols, m)
    rel.append({"index": name, "items": ", ".join(cols), "cronbach_alpha": alpha(cols)})
df["SCI_overall"] = df[list(blocks)].mean(axis=1).where(df[list(blocks)].notna().sum(axis=1) >= 3)
pd.DataFrame(rel).to_csv("results/table0_index_reliability.csv", index=False)
print("Index reliability (Cronbach's alpha):"); print(pd.DataFrame(rel).to_string(index=False))
vars_ = ["emp_growth","sales_growth","SCI_overall"] + list(blocks) + \
        ["fi_share","k3f_share","e6","b8","l10","h1","h5","h8","ex_share","exporter","c22b",
         "d30a","d30b","c6","age","ln_size","b2b"]
t1 = df[vars_].describe().T[["count","mean","std","min","max"]]
w = df["wt"]
t1["weighted_mean"] = [np.average(df[v][df[v].notna()], weights=w[df[v].notna()]) for v in vars_]
t1 = t1.round(3); t1.to_csv("results/table1_descriptives.csv")
print("\nTable 1 - Descriptive statistics:"); print(t1.to_string())
t2 = df[["emp_growth","sales_growth","SCI_overall"] + list(blocks)].corr().round(3)
t2.to_csv("results/table2_correlations.csv")
print("\nTable 2 - Correlations:"); print(t2.to_string())
df.to_parquet("data/wbes_model.parquet", index=False)
print("\nSaved: data/wbes_model.parquet, results/table0/1/2 CSVs")
