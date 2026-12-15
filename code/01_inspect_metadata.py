import pyreadstat, pandas as pd
f = "data/WBES-Combined-Standardized-Surveys-Database-Global-Methodology_November_11_2026.dta"
_, meta = pyreadstat.read_dta(f, metadataonly=True)
print("Firms (rows):", meta.number_rows)
print("Variables (columns):", meta.number_columns)
v = pd.DataFrame({"variable": meta.column_names, "label": meta.column_labels})
v.to_csv("results/wbes_variables.csv", index=False)
print("Full variable list saved to results/wbes_variables.csv")
kw = ["input","supplier","inventor","export","import","certif","website","email",
      "innovat","sales","employ","foreign","transport","delivery","product"]
hits = v[v["label"].fillna("").str.lower().str.contains("|".join(kw))]
print(f"\n{len(hits)} variables match supply-chain keywords. First 60:")
print(hits.head(60).to_string(index=False))
