"""Study 2 correction, added AFTER the planned analysis (script 19).
In the India 2014 questionnaire H.5 asks about organisational/management innovation; process innovation is
H.3 (methods), H.4a (logistics) and H.4b (supporting activities). From 2022, H.5 asks about all three at once.
Step 1 compares the 2014 items. Step 2 reruns script 19 unchanged except for the capability items.
Usage: python 21_process_innovation_correction.py <panel.dta> [outdir]. Aggregate output only."""
import sys, os, io, contextlib
import numpy as np, pandas as pd
F = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else "results/panel_corrected"
here = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(here, "19_panel_analysis.py"), encoding="utf-8").read()

with pd.io.stata.StataReader(F) as r: nm = {k.lower(): k for k in r.variable_labels()}
X = ["_2014_h3", "_2014_h4a", "_2014_h4b"]; need = ["year", "h5"] + X
lack = [c for c in need if c not in nm]
if lack: sys.exit("Missing variables: %s" % lack)
q = pd.read_stata(F, columns=[nm[c] for c in need], convert_categoricals=False); q.columns = need
q = q.apply(pd.to_numeric, errors="coerce"); q = q[q.year.round() == 2014]
b = q[["h5"] + X].apply(lambda s: s.map({1: 1., 2: 0.})); u = b[X].max(axis=1)
print("STEP 1: India 2014, share answering yes")
for n, s in [("h5 in panel file", b.h5), ("H.3 methods", b[X[0]]), ("H.4a logistics", b[X[1]]), ("H.4b supporting", b[X[2]]), ("any of H.3/H.4a/H.4b", u)]:
    print(f"  {n:24s} {s.mean():.3f}  (n={s.notna().sum()})")
k = b.h5.notna() & u.notna(); print(f"  h5 agrees with any-of-three in {(b.h5[k] == u[k]).mean():.1%} of firms")

def sub(s, a, c):
    assert s.count(a) == 1, "pattern not found once: " + a[:50]
    return s.replace(a, c)
base = sub(src, '"_2022_2025_r2"]\nmiss', '"_2022_2025_r2","_2014_h3","_2014_h4a","_2014_h4b"]\nmiss')
line = 'for c in ["b8","l10","h1","h5","e6","c22b"]: d[c] = yn(d[c])'
fix = line + '\nd["h5"] = d["h5"].where(d.year != 2014, pd.concat([yn(d[c]) for c in ("_2014_h3","_2014_h4a","_2014_h4b")], axis=1).max(axis=1))'
items = 'index(["b8","l10","h1","h5"], 3)'
V = {"planned (script 19)": base, "corrected process item": sub(base, line, fix),
     "without process item": sub(base, items, 'index(["b8","l10","h1"], 2)'),
     "certification and training only": sub(base, items, 'index(["b8","l10"], 2)')}
G, K, S = [], [], []
for i, (name, code) in enumerate(V.items()):
    o = os.path.join(OUT, f"v{i}"); argv = sys.argv; sys.argv = ["19", F, o]
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(code, name, "exec"), {"__name__": "v"})
    sys.argv = argv; print("done:", name, flush=True)
    for L, f in ((G, "p1_growth"), (K, "p2_confirmatory"), (S, "p3_sequencing")):
        t = pd.read_csv(f"{o}/{f}.csv"); t.insert(0, "version", name); L.append(t)
G, K, S = map(pd.concat, (G, K, S))
for t, f in ((G, "growth"), (K, "confirmatory"), (S, "sequencing")): t.to_csv(f"{OUT}/c_{f}.csv", index=False)
p = lambda h, t: print("\n== " + h + "\n" + t.round(4).to_string(index=False))
C = ["version", "outcome", "term", "b", "lo", "hi", "p", "n"]
p("STEP 2a Main model", G[G.model == "A main"][C])
p("STEP 2b Interaction model", G[G.model == "B interactions"][C])
p("STEP 2c Confirmatory tests", K[["version", "outcome", "term", "b", "se", "p", "p_holm", "p_equiv", "verdict"]])
p("STEP 2d Sequencing", S[["version", "path", "b", "lo", "hi", "p", "n"]])
print("\nSaved to", OUT)
