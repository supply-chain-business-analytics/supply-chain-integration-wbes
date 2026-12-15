import pandas as pd, numpy as np, statsmodels.formula.api as smf, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
df = pd.read_parquet("data/wbes_model.parquet")
df["ln_age"] = np.log1p(df["age"].clip(upper=df["age"].quantile(0.99)))
sci = ["SCI_supplier","SCI_internal","SCI_customer","SCI_digital"]
rhs = " + ".join(sci) + " + ln_size + ln_age + b2b + C(stra_sector)"
Q = [0.10, 0.25, 0.50, 0.75, 0.90]
rows = []
for y in ["sales_growth", "emp_growth"]:
    d = df[[y, "country", "stra_sector", "ln_size", "ln_age", "b2b"] + sci].dropna().copy()
    d["yw"] = d[y] - d.groupby("country")[y].transform("mean")      # Canay (2011): remove country-year location effects
    d["stra_sector"] = d["stra_sector"].astype(str)
    ols = smf.ols(f"yw ~ {rhs}", data=d).fit(cov_type="HC1")
    for k in sci + ["ln_size","ln_age"]:
        rows.append({"outcome": y, "quantile": "OLS (mean)", "term": k, "coef": ols.params[k], "se": ols.bse[k], "p": ols.pvalues[k], "N": int(ols.nobs)})
    for q in Q:
        m = smf.quantreg(f"yw ~ {rhs}", d).fit(q=q, max_iter=5000)
        for k in sci + ["ln_size","ln_age"]:
            rows.append({"outcome": y, "quantile": q, "term": k, "coef": m.params[k], "se": m.bse[k], "p": m.pvalues[k], "N": int(m.nobs)})
        print(f"{y} | q={q:.2f} | N={int(m.nobs):,} | " + "  ".join(f"{k[4:]}={m.params[k]:+.4f}{'*' if m.pvalues[k]<0.05 else ' '}" for k in sci), flush=True)
    print(f"{y} | OLS mean | " + "  ".join(f"{k[4:]}={ols.params[k]:+.4f}{'*' if ols.pvalues[k]<0.05 else ' '}" for k in sci), flush=True)
out = pd.DataFrame(rows); out.round(5).to_csv("results/table17_quantile_regression.csv", index=False)
for y in ["sales_growth", "emp_growth"]:
    fig, ax = plt.subplots(1, 4, figsize=(12, 3), sharey=False)
    for i, k in enumerate(sci):
        g = out[(out.outcome == y) & (out.term == k) & (out["quantile"] != "OLS (mean)")]
        qq = g["quantile"].astype(float); c = g["coef"]; se = g["se"]
        ax[i].plot(qq, c, "o-"); ax[i].fill_between(qq, c - 1.96*se, c + 1.96*se, alpha=0.25)
        o = out[(out.outcome == y) & (out.term == k) & (out["quantile"] == "OLS (mean)")]["coef"].iloc[0]
        ax[i].axhline(o, ls="--", c="grey", label="OLS"); ax[i].axhline(0, c="k", lw=0.5)
        ax[i].set_title(k.replace("SCI_", "").capitalize() + " integration"); ax[i].set_xlabel("Quantile of growth")
    ax[0].set_ylabel("Coefficient"); ax[0].legend(); fig.suptitle(f"Quantile regression: {y}"); fig.tight_layout()
    fig.savefig(f"results/figures/fig_quantile_{y}.png", dpi=300); plt.close(fig)
print("\nSaved results/table17_quantile_regression.csv and results/figures/fig_quantile_*.png  (* = p<0.05)")
