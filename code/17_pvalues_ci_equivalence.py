"""
17_pvalues_ci_equivalence.py

Reformats the saved inferential results to JSCM-style reporting, without
re-estimating any model:
  * exact two-tailed p-values (p < 0.001 written as "< 0.001"; three decimals
    if p < 0.01, otherwise two decimals; no asterisks, no "n.s.")
  * 95% confidence intervals: coef +/- 1.96 * SE (standard errors are clustered
    by survey with ~470 clusters, so the normal critical value is used)
  * a flag for implausibly small standard errors (SE < 1e-4)
  * one-sided equivalence-type tests for the internal x external interaction
    terms: H0 "complementarity of at least delta" (beta >= delta) against
    H1 "beta < delta", for delta = 0.01 and 0.02

Inputs : results/*.csv written by scripts 03-14
Outputs: results/formatted/*_formatted.csv
         results/formatted/table27_complementarity_equivalence.csv
Run    : PYTHONPATH=pylibs /opt/homebrew/bin/python3.12 code/17_pvalues_ci_equivalence.py
"""
import math
from pathlib import Path

import pandas as pd

RES = Path("results")
OUT = RES / "formatted"
OUT.mkdir(parents=True, exist_ok=True)

Z = 1.959964
SE_FLOOR = 1e-4

TABLES = {
    "table3_regressions.csv": "coef",
    "table7_heterogeneity.csv": "coef",
    "table10_productivity_robustness.csv": "coef",
    "table17_quantile_regression.csv": "coef",
    "table19_alternative_measures.csv": "coef",
    "table22_weighted_quantile.csv": "coef_weighted",
    "table23_heterogeneity_multiple_testing.csv": "coef",
    "table24_sequencing_tests.csv": "coef",
}


def fmt_p(p):
    """JSCM rule: exact p; '< 0.001' below 0.001; 3 decimals below 0.01; else 2."""
    if pd.isna(p):
        return ""
    p = float(p)
    if p < 0.001:
        return "< 0.001"
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.2f}"


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def add_columns(df, coef_col):
    df = df.copy()
    df["ci_low"] = (df[coef_col] - Z * df["se"]).round(4)
    df["ci_high"] = (df[coef_col] + Z * df["se"]).round(4)
    df["p_fmt"] = df["p"].apply(fmt_p)
    df["ci_fmt"] = df.apply(lambda r: f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]", axis=1)
    df["se_suspect"] = df["se"] < SE_FLOOR
    for col in ["p_BH_all", "p_Holm_all", "p_BH_within_outcome"]:
        if col in df.columns:
            df[col + "_fmt"] = df[col].apply(fmt_p)
    return df


print("Step 1: format p-values and confidence intervals")
for name, coef_col in TABLES.items():
    path = RES / name
    if not path.exists():
        print(f"  MISSING  {name}")
        continue
    df = add_columns(pd.read_csv(path), coef_col)
    out = OUT / name.replace(".csv", "_formatted.csv")
    df.to_csv(out, index=False)
    n_bad = int(df["se_suspect"].sum())
    print(f"  {name:45s} rows={len(df):4d}  suspect_SE={n_bad:4d}  -> {out.name}")

print("\nStep 2: interaction terms found in table24 (for the equivalence test)")
seq = pd.read_csv(RES / "table24_sequencing_tests.csv")
is_inter = seq["term"].astype(str).str.contains(r":|_x_| x |\*|interaction", case=False, regex=True)
inter = seq[is_inter].copy()
print(inter[["outcome", "model", "group", "term", "coef", "se", "p"]].to_string(index=False))

rows = []
for _, r in inter.iterrows():
    for delta in (0.01, 0.02):
        z = (r["coef"] - delta) / r["se"]
        p_one = norm_cdf(z)  # small p => reject 'beta >= delta'
        rows.append({
            "outcome": r["outcome"], "term": r["term"], "coef": r["coef"], "se": r["se"],
            "delta": delta, "z": round(z, 3), "p_one_sided": p_one, "p_fmt": fmt_p(p_one),
            "upper_95_one_sided": round(r["coef"] + 1.644854 * r["se"], 4),
        })
eq = pd.DataFrame(rows)
eq.to_csv(OUT / "table27_complementarity_equivalence.csv", index=False)
print("\nStep 3: one-sided tests of H0 'complementarity >= delta'")
print(eq.to_string(index=False) if len(eq) else "  No interaction terms matched; send me the term names printed above.")
print("\nDone. Outputs in results/formatted/")
