import pandas as pd, numpy as np, statsmodels.formula.api as smf
df = pd.read_parquet("data/wbes_model.parquet")
df["ln_age"] = np.log1p(df["age"].clip(upper=df["age"].quantile(0.99)))
df["survey"] = df["country"].astype(str)
for c in ["size", "sector_MS", "region"]: df[c] = df[c].astype(str)
sci = ["SCI_supplier","SCI_internal","SCI_customer","SCI_digital"]
rhs = " + ".join(sci) + " + ln_size + ln_age + b2b + C(stra_sector) + C(survey)"
rows = []
for y in ["sales_growth", "emp_growth"]:
    for grp in ["size", "sector_MS", "region"]:
        for g, d in df.groupby(grp):
            d = d[[y, "wt", "survey", "stra_sector", "ln_size", "ln_age", "b2b"] + sci].dropna()
            if len(d) < 3000 or d["survey"].nunique() < 10: continue
            m = smf.wls(f"{y} ~ {rhs}", data=d, weights=d["wt"]).fit(
                    cov_type="cluster", cov_kwds={"groups": pd.factorize(d["survey"])[0]})
            for k in sci:
                rows.append({"outcome": y, "split": grp, "group": g, "term": k, "coef": m.params[k],
                             "se": m.bse[k], "p": m.pvalues[k], "N": int(m.nobs)})
            print(f"{y:12s} | {grp:9s} = {g:25s} | N={int(m.nobs):7,} | " +
                  "  ".join(f"{k[4:]}={m.params[k]:+.3f}{'*' if m.pvalues[k]<0.05 else ' '}" for k in sci), flush=True)
pd.DataFrame(rows).round(4).to_csv("results/table7_heterogeneity.csv", index=False)
print("\nSaved results/table7_heterogeneity.csv  (* = p<0.05)")
