"""Study 2: India panel (2014, 2022, 2025). Analysis fixed before any result was seen.
Usage: python 19_panel_analysis.py <panel.dta> [outdir]
Prints and saves aggregate results only; no firm-level records are written."""
import sys, os
import numpy as np, pandas as pd
from math import erf, sqrt

F = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else "results/panel"
os.makedirs(OUT, exist_ok=True)
SESOI = 0.05                      # smallest effect of interest, in SD of growth
GAP = {(2014, 2022): 8.0, (2022, 2025): 3.0}
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
p2 = lambda t: 2 * (1 - Phi(abs(t)))

# ---------- load ----------
with pd.io.stata.StataReader(F) as r: names = {k.lower(): k for k in r.variable_labels()}
want = ["panelid","year","a0","b2b","b5","b8","l10","h1","h5","d12a","d12b","k3f","e6","d3b","d3c",
        "c22b","d2","n3","l1","l2","wmedian","_2014_a2","_2022_a2","_2014_a4a","_2022_a4a","_2022_2025_r2"]
miss = [c for c in want if c not in names]
if miss: sys.exit("Missing variables: %s" % miss)
d = pd.read_stata(F, columns=[names[c] for c in want], convert_categoricals=False); d.columns = want
for c in want:
    if c != "panelid": d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
d["year"] = d.year.round().astype(int)
for c in want:
    if c not in ("panelid","year","wmedian"): d.loc[d[c] < 0, c] = np.nan

# ---------- measures ----------
yn = lambda s: s.map({1.0: 1.0, 2.0: 0.0})
for c in ["b8","l10","h1","h5","e6","c22b"]: d[c] = yn(d[c])
d["mon"] = yn(d["_2022_2025_r2"])
d["fshare"] = d.d12b.where(d.d12b.notna(), 100 - d.d12a)          # foreign share of inputs
d["xshare"] = d[["d3b","d3c"]].sum(axis=1, min_count=2).clip(0, 100)
d["exporter"] = (d.xshare > 0).astype(float).where(d.xshare.notna())
def z(s):
    g = s.groupby(d.year); return (s - g.transform("mean")) / g.transform("std").replace(0, np.nan)
def index(items, k):
    Z = pd.concat([z(d[i]) for i in items], axis=1); m = Z.mean(axis=1).where(Z.notna().sum(axis=1) >= k)
    return z(m)
d["CAP"] = index(["b8","l10","h1","h5"], 3)
d["CAPnc"] = index(["l10","h1","h5"], 2)
d["UP"] = index(["fshare","k3f","e6"], 2)
d["EXP"] = index(["xshare","exporter"], 2)
d["WEB"] = z(d.c22b)
d["FIN"], d["CRE"], d["LIC"] = z(d.fshare), z(d.k3f), z(d.e6)
d["lemp"] = np.log(d.l1.where(d.l1 > 0)); d["lsal"] = np.log(d.d2.where(d.d2 > 0))
d["lage"] = np.log((d.year - d.b5).clip(lower=0) + 1); d["fown"] = d.b2b / 100
dhs = lambda b, a: (b - a) / ((b + a) / 2)
d["pg_emp"] = dhs(d.l1.where(d.l1 > 0), d.l2.where(d.l2 > 0)); d["pg_sal"] = dhs(d.d2.where(d.d2 > 0), d.n3.where(d.n3 > 0))
d["state"] = np.where(d.year == 2014, d["_2014_a2"], d["_2022_a2"])
d["sector"] = np.where(d.year == 2014, d["_2014_a4a"], d["_2022_a4a"])

# ---------- firm-periods ----------
P = []
for (a, b), gap in GAP.items():
    A = d[d.year == a].copy(); B = d[d.year == b].set_index("panelid")
    A["period"] = a; A["back"] = A.panelid.isin(B.index).astype(float)
    for c in ["l1","d2","CAP","UP","EXP","exporter","fshare","e6"]: A[c + "_n"] = A.panelid.map(B[c])
    A["g_emp"] = dhs(A.l1_n.where(A.l1_n > 0), A.l1.where(A.l1 > 0)) / gap
    A["g_sal"] = dhs(A.d2_n.where(A.d2_n > 0), A.d2.where(A.d2 > 0)) / gap
    for g in ("g_emp","g_sal"): A["s" + g] = (A[g] - A[g].mean()) / A[g].std()
    P.append(A)
P = pd.concat(P, ignore_index=True)

# ---------- estimator: (W)LS, FE dummies, SE clustered by firm ----------
def fit(df, y, X, fe=("state","sector"), w=None):
    use = df[[y, "panelid", "period", *X, *fe] + ([w] if w else [])].replace([np.inf, -np.inf], np.nan).dropna()
    D = [use[X].to_numpy(float), np.ones((len(use), 1))]
    for f in fe:
        key = use.period.astype(str) + "_" + use[f].astype(str)
        D.append(pd.get_dummies(key, drop_first=True).to_numpy(float))
    D.append(pd.get_dummies(use.period, drop_first=True).to_numpy(float))
    M = np.hstack(D); yv = use[y].to_numpy(float); W = use[w].to_numpy(float) if w else np.ones(len(use))
    XtX = np.linalg.pinv(M.T @ (M * W[:, None])); beta = XtX @ (M.T @ (W * yv)); e = yv - M @ beta
    S = pd.DataFrame((M * (W * e)[:, None]) @ XtX[:, :len(X)]).groupby(use.panelid.to_numpy()).sum()
    G = len(S); S = S * sqrt(G / (G - 1)); se = np.sqrt((S ** 2).sum().to_numpy())
    return dict(X=list(X), b=beta[:len(X)], se=se, n=len(use), firms=G, IF=S)
def rows(m, model, outcome, keep):
    o = []
    for i, x in enumerate(m["X"]):
        if x in keep:
            b, s = m["b"][i], m["se"][i]
            o.append(dict(model=model, outcome=outcome, term=x, b=b, se=s, lo=b-1.96*s, hi=b+1.96*s, p=p2(b/s), n=m["n"], firms=m["firms"]))
    return o
def holm(p):
    p = np.asarray(p); o = np.argsort(p); out = np.empty(len(p)); run = 0
    for r, i in enumerate(o): run = max(run, (len(p) - r) * p[i]); out[i] = min(run, 1)
    return out
def show(t, title, cols=None):
    print("\n== " + title); print((t[cols] if cols else t).round(4).to_string(index=False))

for a in ("UP","EXP","WEB","FIN","CRE","LIC","mon"): P["CAPx" + a] = P.CAP * P[a]
P["CAPncxUP"], P["CAPncxEXP"] = P.CAPnc * P.UP, P.CAPnc * P.EXP
MAIN = ["CAP","UP","EXP","WEB"]; IX = ["CAPxUP","CAPxEXP","CAPxWEB"]
CTL = {"emp": ["lemp","lage","fown"], "sal": ["lsal","lemp","lage","fown"]}
C = ["term","outcome","b","lo","hi","p","n","firms"]

# 0 description
desc = P.groupby("period").agg(firms=("panelid","size"), reinterviewed=("back","mean"), **{c: (c,"mean") for c in ["b8","l10","h1","h5","fshare","k3f","e6","exporter","c22b","g_emp","g_sal"]})
desc["sd_g_emp"] = P.groupby("period").g_emp.std(); desc["sd_g_sal"] = P.groupby("period").g_sal.std()
desc.to_csv(OUT + "/p0_descriptives.csv"); print("== 0 Baseline firms by period\n" + desc.round(3).T.to_string())
cor = P[P.back == 1][MAIN].corr(); cor.to_csv(OUT + "/p0_correlations.csv"); print("\ncorrelations\n" + cor.round(2).to_string())

# 1-2 growth and complementarity
R = []
for o in ("emp","sal"):
    R += rows(fit(P, "sg_"+o, MAIN + CTL[o]), "A main", o, MAIN)
    R += rows(fit(P, "sg_"+o, MAIN + IX + CTL[o]), "B interactions", o, MAIN + IX)
    R += rows(fit(P, "g_"+o, MAIN + IX + CTL[o]), "B raw annual growth", o, MAIN + IX)
R = pd.DataFrame(R); R.to_csv(OUT + "/p1_growth.csv", index=False)
show(R[R.model == "A main"], "1 Growth on baseline measures (SD units)", C)
show(R[R.model == "B interactions"], "2 With interactions (SD units)", C)
K = R[(R.model == "B interactions") & R.term.isin(["CAPxUP","CAPxEXP"])].copy(); K["p_holm"] = holm(K.p)
K["p_below_upper"] = [Phi((b - SESOI) / s) for b, s in zip(K.b, K.se)]
K["p_above_lower"] = [1 - Phi((b + SESOI) / s) for b, s in zip(K.b, K.se)]
K["p_equiv"] = K[["p_below_upper","p_above_lower"]].max(axis=1)
def verdict(r):
    if r.p_holm < .05 and r.p_equiv < .05: return "detectable but negligible"
    if r.p_holm < .05: return "complements" if r.b > 0 else "substitutes"
    if r.p_equiv < .05: return "independent (equivalent to zero)"
    if r.p_below_upper < .05: return "meaningful complementarity ruled out"
    return "inconclusive"
K["verdict"] = K.apply(verdict, axis=1); K.to_csv(OUT + "/p2_confirmatory.csv", index=False)
show(K, "2b CONFIRMATORY interactions, bounds +/-%.2f SD" % SESOI, ["term","outcome","b","se","p","p_holm","p_below_upper","p_equiv","verdict"])

# 3 sequencing: cross-lagged
S = []; ctl = CTL["emp"]
for L in ("UP","EXP"):
    oth = [x for x in MAIN if x not in ("CAP", L)]; Xs = ["CAP", L] + oth + ctl
    J = P.dropna(subset=["CAP_n", L + "_n"])
    f, r = fit(J, L + "_n", Xs), fit(J, "CAP_n", Xs)
    bf, br = f["b"][0], r["b"][1]; D = f["IF"][0].sub(r["IF"][1], fill_value=0); sd = sqrt((D ** 2).sum())
    for nm, b, s, n in [("CAP -> later "+L, bf, f["se"][0], f["n"]), (L+" -> later CAP", br, r["se"][1], r["n"]), ("difference", bf-br, sd, f["n"])]:
        S.append(dict(link=L, path=nm, b=b, se=s, lo=b-1.96*s, hi=b+1.96*s, p=p2(b/s), n=n))
for v, nm in [("exporter","start exporting"), ("fshare","start foreign inputs"), ("e6","start foreign licence")]:
    q = P.copy(); q["ad"] = (q[v + "_n"] > 0).astype(float).where(q[v + "_n"].notna())
    m = fit(q[q[v] == 0], "ad", ["CAP"] + ctl); u = q[(q[v] == 0) & q.ad.notna()].ad.mean()
    S.append(dict(link=v, path="CAP -> "+nm+" (base rate %.3f)" % u, b=m["b"][0], se=m["se"][0], lo=m["b"][0]-1.96*m["se"][0], hi=m["b"][0]+1.96*m["se"][0], p=p2(m["b"][0]/m["se"][0]), n=m["n"]))
S = pd.DataFrame(S); S.to_csv(OUT + "/p3_sequencing.csv", index=False); show(S, "3 Sequencing")

# 4 attrition
AX = MAIN + ctl; at = fit(P, "back", AX); A = pd.DataFrame(rows(at, "reinterviewed", "back", AX)); A.to_csv(OUT + "/p4_attrition.csv", index=False)
show(A, "4 Who was re-interviewed (linear probability)", C)
u = P.dropna(subset=AX + ["state","sector"]).copy()
M = np.hstack([np.ones((len(u),1)), u[AX].to_numpy(float), pd.get_dummies(u.period.astype(str)+"_"+u.state.astype(str), drop_first=True).to_numpy(float), pd.get_dummies(u.period.astype(str)+"_"+u.sector.astype(str), drop_first=True).to_numpy(float)])
t = np.zeros(M.shape[1]); y = u.back.to_numpy(float)
for _ in range(40):
    p = 1 / (1 + np.exp(-np.clip(M @ t, -30, 30))); H = (M * (p*(1-p))[:, None]).T @ M + 1e-3*np.eye(M.shape[1])
    st = np.linalg.solve(H, M.T @ (y - p) - 1e-3*t); t += st
    if np.abs(st).max() < 1e-7: break
P["ipw"] = np.nan; iw = 1 / np.clip(1 / (1 + np.exp(-np.clip(M @ t, -30, 30))), .05, 1); P.loc[u.index, "ipw"] = np.minimum(iw, np.quantile(iw, .99))

# 5 robustness of the interaction model
B = []
def rob(nm, df, X=None, keep=None, w=None):
    for o in ("emp","sal"):
        try:
            Xo = (X or MAIN + IX) + CTL[o] + (["pg_" + o] if nm.startswith("prior") else [])
            B.extend(rows(fit(df, "sg_"+o, Xo, w=w), nm, o, keep or ["CAP","CAPxUP","CAPxEXP"]))
        except Exception as e: print("skipped", nm, o, type(e).__name__, e)
rob("2014-2022", P[P.period == 2014]); rob("2022-2025", P[P.period == 2022]); rob("manufacturing", P[P.a0 == 1])
rob("prior growth", P); rob("drop-out weights", P, w="ipw"); rob("survey weights", P[P.wmedian > 0], w="wmedian")
rob("no certification", P, ["CAPnc","UP","EXP","WEB","CAPncxUP","CAPncxEXP"], ["CAPnc","CAPncxUP","CAPncxEXP"])
for x in ("FIN","CRE","LIC"): rob("upstream item "+x, P, ["CAP",x,"EXP","WEB","CAPx"+x,"CAPxEXP"], ["CAPx"+x])
rob("exploratory: monitoring", P[P.period == 2022], MAIN + ["mon"], ["mon"])
B = pd.DataFrame(B); B.to_csv(OUT + "/p5_robustness.csv", index=False); show(B, "5 Robustness", ["model"] + C)
print("\nSaved to", OUT)
