import pyreadstat, pandas as pd, json
f = "data/WBES-Combined-Standardized-Surveys-Database-Global-Methodology_November_11_2026.dta"
keep = ["idstd","country","region","sample","wt","wt_rs","strata_all","a14y","a20y",
 "stra_sector","sector_MS","isic_v4","size","size_num","a7","b1","b2b","b2c","b5","b7","k30",
 "d12b","d13","d16","k1c","k3f","c24b","e6",
 "b8","r2","r3","r4","l10","h1","h5","h8","f1",
 "d3b","d3c","c1","c2","k2c","d17","c24c","k33",
 "c22a","c22b","c23","k38",
 "d10","d11","d14","d4","d30a","d30b","c6","c9a",
 "d2","d2a1","n3","l1","l2","e3"]
_, meta = pyreadstat.read_dta(f, metadataonly=True)
keep = [v for v in keep if v in meta.column_names]
print("Reading", len(keep), "variables from", meta.number_rows, "firms (takes a few minutes)...")
df, meta = pyreadstat.read_dta(f, usecols=keep)
df.to_parquet("data/wbes_analysis.parquet", index=False)
json.dump({k: {str(a): b for a, b in v.items()} for k, v in meta.variable_value_labels.items()},
          open("results/value_labels.json", "w"), indent=1)
print("Saved data/wbes_analysis.parquet:", df.shape)
print("Countries:", df["country"].nunique(), "| Survey years:", sorted(df["a14y"].dropna().astype(int).unique())[:3], "...", sorted(df["a14y"].dropna().astype(int).unique())[-3:])
miss = (df.isna() | (df.select_dtypes("number").reindex(columns=df.columns) < 0)).mean().mul(100).round(1)
print("\n% missing or negative code (-9 don't know, -7 not applicable) per variable:")
print(miss.sort_values().to_string())
