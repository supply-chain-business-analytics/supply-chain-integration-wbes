import pandas as pd, numpy as np, json
df = pd.read_parquet("data/wbes_analysis.parquet")
lab = json.load(open("results/value_labels.json"))
num = df.select_dtypes("number").columns
df[num] = df[num].where(df[num] >= 0)            # -9/-8/-7 codes -> missing
df["year"] = df["country"].astype(str).str.extract(r"((?:19|20)\d{2})")[0].astype(float)
df["economy"] = df["country"].astype(str).str.replace(r"\s*(19|20)\d{2}.*", "", regex=True).str.strip()
def yes1(v):                                      # map Yes->1, No->0 using the file's own labels
    m = {float(k): (1.0 if str(t).strip().lower().startswith("yes") else 0.0 if str(t).strip().lower().startswith("no") else np.nan)
         for k, t in lab.get(v, {}).items()}
    return df[v].map(m) if m else df[v]
for v in ["b8","l10","h1","h5","h8","e6","c22a","c22b","c6","d13","a7"]:
    if v in df: df[v] = yes1(v)
df["h5"] = df["h5"].map({1: 1.0, 2: 0.0})  # h5 unlabelled: 1=Yes, 2=No
dhs = lambda a, b: (a - b) / ((a + b) / 2)        # bounded growth rate, -2..+2
df["emp_growth"]   = dhs(df["l1"], df["l2"])
df["sales_growth"] = dhs(df["d2"], df["n3"])
df["export_share"] = df[["d3b","d3c"]].sum(axis=1, min_count=1)
df["exporter"]     = (df["export_share"] > 0).astype(float).where(df["export_share"].notna())
df["foreign_inputs_share"] = df["d12b"]
df["age"] = (df["year"] - df["b5"]).where(lambda s: s.between(0, 200))
df["ln_size"] = np.log1p(df["l1"])
df.to_parquet("data/wbes_clean.parquet", index=False)
print("Economies:", df["economy"].nunique(), "| Surveys:", df["country"].nunique(),
      "| Years:", int(df["year"].min()), "-", int(df["year"].max()))
core = ["emp_growth","sales_growth","foreign_inputs_share","k3f","e6","b8","l10","h1","h5","h8",
        "export_share","exporter","c22b","d30a","d30b","c6","age","ln_size","b2b"]
print("\nCore variables: non-missing N and mean")
print(df[core].agg(["count","mean"]).T.round(3).to_string())
print("\nFirms with BOTH outcome emp_growth and all core integration vars:",
      int(df[core].dropna().shape[0]))
