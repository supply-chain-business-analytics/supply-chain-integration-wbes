import pandas as pd, numpy as np, statsmodels.formula.api as smf
df = pd.read_parquet("data/wbes_model.parquet")
df.loc[df["d30a"] > 4, "d30a"] = np.nan; df.loc[df["d30b"] > 4, "d30b"] = np.nan
df["ln_age"] = np.log1p(df["age"].clip(upper=df["age"].quantile(0.99)))
df["survey"] = df["country"].astype(str)
ctrl = "ln_size + ln_age + b2b + C(stra_sector) + C(survey)"
specs = {
 "M1_overall":    "SCI_overall + " + ctrl,
 "M2_dimensions": "SCI_supplier + SCI_internal + SCI_customer + SCI_digital + " + ctrl,
 "M3_moderation": "SCI_overall * d30a + " + ctrl}
rows = []
for y in ["emp_growth", "sales_growth"]:
    for name, rhs in specs.items():
        cols = list({c for c in ["SCI_overall","SCI_supplier","SCI_internal","SCI_customer","SCI_digital",
                     "d30a","ln_size","ln_age","b2b","stra_sector","survey","wt"] if c in rhs or c in ["wt","survey"]})
        d = df[[y] + cols].dropna()
        m = smf.wls(f"{y} ~ {rhs}", data=d, weights=d["wt"]).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(d["survey"])[0]})
        keep = [k for k in m.params.index if not k.startswith(("C(", "Intercept"))]
        for k in keep:
            rows.append({"outcome": y, "model": name, "term": k, "coef": m.params[k], "se": m.bse[k],
                         "p": m.pvalues[k], "N": int(m.nobs), "R2": m.rsquared})
        print(f"\n=== {y} | {name} | N={int(m.nobs):,} | R2={m.rsquared:.3f} ===")
        print(pd.DataFrame({"coef": m.params[keep], "se": m.bse[keep], "p": m.pvalues[keep]}).round(4).to_string())
out = pd.DataFrame(rows).round(4)
out.to_csv("results/table3_regressions.csv", index=False)
print("\nSaved results/table3_regressions.csv")
