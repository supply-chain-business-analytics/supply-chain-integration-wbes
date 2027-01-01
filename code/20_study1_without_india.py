"""Study 1 re-estimated without the India surveys (the source of the Study 2 panel).
Same indices, controls, weights and clustering as scripts 05, 14 and 17. Aggregate output only."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
from scipy.stats import norm
warnings.filterwarnings("ignore")
df = pd.read_parquet("data/wbes_model.parquet")
df["ln_age"] = np.log1p(df["age"].clip(upper=df["age"].quantile(0.99)))
df["survey"] = df["country"].astype(str)
india = df["survey"].str.match(r"\s*india(?![a-z])", case=False)
print("India surveys found:", sorted(df.loc[india, "survey"].unique()), "| firms:", int(india.sum()), "of", len(df))
if not india.any(): raise SystemExit("No India rows found: check country names")
items = [c for c in ["b8","l10","h1","h5","h8","e6","k3f","foreign_inputs_share","exporter","c22b"] if c in df]
print("\nIndia item means by survey (unweighted)")
print(df[india].groupby("survey")[items].mean().round(3).T.to_string())
ext = ["SCI_supplier", "SCI_customer", "SCI_digital"]
ctrl = "ln_size + ln_age + b2b + C(stra_sector) + C(survey)"
main = "SCI_internal + " + " + ".join(ext)
inter = " + ".join(f"SCI_internal * {e}" for e in ext)
rows = []
for sample, S in [("All economies", df), ("Without India", df[~india])]:
    for y in ["sales_growth", "emp_growth"]:
        d = S[[y, "wt", "survey", "stra_sector", "ln_size", "ln_age", "b2b", "SCI_internal"] + ext].dropna()
        for model, rhs in [("Main (M2)", main), ("Interactions", inter)]:
            m = smf.wls(f"{y} ~ {rhs} + {ctrl}", data=d, weights=d["wt"]).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(d["survey"])[0]})
            for k in [t for t in m.params.index if t.startswith("SCI_")]:
                b, s = m.params[k], m.bse[k]
                r = dict(sample=sample, outcome=y, model=model, term=k, b=b, se=s, lo=b-1.96*s, hi=b+1.96*s, p=m.pvalues[k], N=int(m.nobs), surveys=d.survey.nunique())
                if ":" in k: r["p_ge_01"] = norm.cdf((b - .01) / s); r["p_ge_02"] = norm.cdf((b - .02) / s); r["upper95"] = b + 1.645 * s
                rows.append(r)
            print("done:", sample, y, model, "N =", int(m.nobs), flush=True)
R = pd.DataFrame(rows); R.to_csv("results/table28_study1_without_india.csv", index=False)
for model, cols in [("Main (M2)", ["b","lo","hi","p","N"]), ("Interactions", ["b","lo","hi","p","p_ge_01","p_ge_02","upper95"])]:
    t = R[(R.model == model) & ((model == "Main (M2)") | R.term.str.contains(":"))]
    print("\n==", model); print(t[["sample","outcome","term"] + cols].round(4).to_string(index=False))
print("\nSaved results/table28_study1_without_india.csv")
