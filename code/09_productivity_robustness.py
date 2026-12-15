import pandas as pd, numpy as np, pyreadstat, statsmodels.formula.api as smf
df = pd.read_parquet("data/wbes_model.parquet")
pr, _ = pyreadstat.read_dta("data/Firm Level Factor Ratios_November_11_2026.dta",
                            usecols=["idstd", "d2_l1", "VA_l1"])
df = df.merge(pr, on="idstd", how="left")
print("Firms matched to productivity data:", int(df["d2_l1"].notna().sum()), "/", len(df))
df["ln_sales_per_worker"] = np.log(df["d2_l1"].where(df["d2_l1"] > 0))
df["ln_va_per_worker"]    = np.log(df["VA_l1"].where(df["VA_l1"] > 0))
df["ln_age"] = np.log1p(df["age"].clip(upper=df["age"].quantile(0.99)))
df["survey"] = df["country"].astype(str)
ctrl = "ln_size + ln_age + b2b + C(stra_sector) + C(survey)"
specs = {"M1_overall": "SCI_overall + " + ctrl,
         "M2_dimensions": "SCI_supplier + SCI_internal + SCI_customer + SCI_digital + " + ctrl}
rows = []
for y in ["ln_sales_per_worker", "ln_va_per_worker"]:
    for name, rhs in specs.items():
        need = [y, "wt", "survey", "stra_sector", "ln_size", "ln_age", "b2b"] + \
               [c for c in ["SCI_overall","SCI_supplier","SCI_internal","SCI_customer","SCI_digital"] if c in rhs]
        d = df[need].dropna()
        m = smf.wls(f"{y} ~ {rhs}", data=d, weights=d["wt"]).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(d["survey"])[0]})
        keep = [k for k in m.params.index if not k.startswith(("C(", "Intercept"))]
        for k in keep:
            rows.append({"outcome": y, "model": name, "term": k, "coef": m.params[k], "se": m.bse[k],
                         "p": m.pvalues[k], "N": int(m.nobs), "R2": m.rsquared})
        print(f"\n=== {y} | {name} | N={int(m.nobs):,} | R2={m.rsquared:.3f} ===")
        print(pd.DataFrame({"coef": m.params[keep], "se": m.bse[keep], "p": m.pvalues[keep]}).round(4).to_string())
pd.DataFrame(rows).round(4).to_csv("results/table10_productivity_robustness.csv", index=False)
print("\nSaved results/table10_productivity_robustness.csv")
