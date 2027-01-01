import sys, pandas as pd
f = sys.argv[1]
with pd.io.stata.StataReader(f) as r:
    lab = r.variable_labels()
low = {k.lower(): k for k in lab}
want = ["b8","l10","h1","h5","_2014_h7","_2014_h8","_2022_2025_h8","d12b","k3f","e6","d3b","d3c","c22b","_2014_c22a","d2","n3","l1","l2"] + ["_2022_2025_r%d" % i for i in range(1,9)]
ids = [c for c in ["panelid","panel","year","a14y","a4a","a0"] if c in low]
use = ids + [c for c in want if c in low]
df = pd.read_stata(f, columns=[low[c] for c in use], convert_categoricals=False)
df.columns = use
print("rows", len(df), "| id columns", ids, "| not found", [c for c in want if c not in low])
if "year" not in df:
    print("year-like columns:", [k for k in lab if "year" in (k + lab[k]).lower()][:15]); sys.exit()
df["year"] = pd.to_numeric(df["year"], errors="coerce")
print("\nrows by year\n", df.year.value_counts().sort_index().to_string())
d = df[df.panelid.notna() & (df.panelid.astype(str).str.strip() != "")]
print("duplicate panelid-year rows:", int(d.duplicated(["panelid","year"]).sum()))
w = d.groupby("panelid").year.agg(lambda s: "+".join(str(int(y)) for y in sorted(set(s.dropna()))))
print("\nfirms by waves\n", w.value_counts().to_string())
print("\n% valid answers by year")
for c in use:
    if c in ids: continue
    x = pd.to_numeric(df[c], errors="coerce")
    g = (x >= 0).groupby(df.year).mean().mul(100).round(0)
    print(f"{c:16s}", "  ".join(f"{int(y)}:{int(v):3d}" for y, v in g.items()), " ", lab[low[c]][:60])
print("\nfirms with valid outcome in both waves")
ys = sorted(df.year.dropna().unique())
for a, b in [(a, b) for i, a in enumerate(ys) for b in ys[i+1:]]:
    out = []
    for c in ["d2","l1"]:
        if c in d:
            x = d[pd.to_numeric(d[c], errors="coerce") > 0]
            out.append(f"{c} {len(set(x[x.year==a].panelid) & set(x[x.year==b].panelid))}")
    print(int(a), int(b), " | ".join(out))
