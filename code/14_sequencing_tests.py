"""Step 14 - Directional tests of the capability-sequencing view:
(a) internal x external interaction terms in the survey-weighted fixed-effects model;
(b) external-integration coefficients estimated separately for firms with low, medium and high internal integration."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
warnings.filterwarnings("ignore")
df = pd.read_parquet("data/wbes_model.parquet")
df["ln_age"] = np.log1p(df["age"].clip(upper=df["age"].quantile(0.99)))
df["survey"] = df["country"].astype(str)
ext = ["SCI_supplier", "SCI_customer", "SCI_digital"]
ctrl = "ln_size + ln_age + b2b + C(stra_sector) + C(survey)"
rows = []

def wls(formula, d):
    return smf.wls(formula, data=d, weights=d["wt"]).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["survey"])[0]})

for y in ["sales_growth", "emp_growth"]:
    d = df[[y, "wt", "survey", "stra_sector", "ln_size", "ln_age", "b2b", "SCI_internal"] + ext].dropna().copy()
    # (a) interaction model
    m = wls(f"{y} ~ SCI_internal * SCI_supplier + SCI_internal * SCI_customer + SCI_internal * SCI_digital + {ctrl}", d)
    terms = ["SCI_internal"] + ext + [f"SCI_internal:{e}" for e in ext]
    for k in terms:
        rows.append({"outcome": y, "model": "Interaction model", "group": "All", "term": k, "coef": m.params[k],
                     "se": m.bse[k], "p": m.pvalues[k], "N": int(m.nobs)})
    print(f"\n=== {y} | interaction model | N={int(m.nobs):,} ===")
    print(pd.DataFrame({"coef": m.params[terms], "se": m.bse[terms], "p": m.pvalues[terms]}).round(4).to_string())
    # (b) split by tercile of internal integration
    d["int_tercile"] = pd.qcut(d["SCI_internal"].rank(method="first"), 3, labels=["Low", "Medium", "High"])
    est = {}
    for g in ["Low", "Medium", "High"]:
        dg = d[d["int_tercile"] == g]
        mg = wls(f"{y} ~ SCI_internal + {' + '.join(ext)} + {ctrl}", dg)
        est[g] = mg
        for k in ext:
            rows.append({"outcome": y, "model": "Split by internal-integration tercile", "group": g, "term": k,
                         "coef": mg.params[k], "se": mg.bse[k], "p": mg.pvalues[k], "N": int(mg.nobs)})
        print(f"{y:12s} | internal tercile = {g:6s} | N={int(mg.nobs):7,} | " +
              "  ".join(f"{k[4:]}={mg.params[k]:+.4f}{'*' if mg.pvalues[k] < 0.05 else ' '}" for k in ext), flush=True)
    for k in ext:
        bh, bl = est["High"].params[k], est["Low"].params[k]
        se = np.sqrt(est["High"].bse[k] ** 2 + est["Low"].bse[k] ** 2)
        z = (bh - bl) / se
        from scipy.stats import norm
        p = 2 * (1 - norm.cdf(abs(z)))
        rows.append({"outcome": y, "model": "High minus Low tercile", "group": "High-Low", "term": k,
                     "coef": bh - bl, "se": se, "p": p, "N": np.nan})
        print(f"{y:12s} | {k:13s} | High - Low = {bh - bl:+.4f} (se {se:.4f}, p = {p:.3f})")
pd.DataFrame(rows).round(5).to_csv("results/table24_sequencing_tests.csv", index=False)
print("\nSaved results/table24_sequencing_tests.csv")
