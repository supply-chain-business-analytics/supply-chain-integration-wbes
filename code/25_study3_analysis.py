"""Study 3: the gateway error across panel economies. Fixed before any result was seen.

  python code/25_study3_analysis.py check    data checks only, no associations
  python code/25_study3_analysis.py sim      error rates of three tests, simulated firms
  python code/25_study3_analysis.py run      planned analysis (STUDY3_PLAN.md)

Writes aggregate results only. Needs numpy and pandas."""
import json, re, sys, urllib.request, warnings
from math import erf, sqrt
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data" / "panels", ROOT / "results" / "study3"
D_PAY, D_ENT, D_ADOPT = 0.05, 0.01, 0.05     # smallest effects of interest
MIN_ECO, MIN_MAP, MIN_GAP, CUT = 50, 100, 2, 0.90
SKIP = {"Indonesia"}                         # no identifier linking firms
ITEMS = ["b8","l10","d3b","d3c","d12a","d12b","e6","k3f","l1","l2","d2","n3","b5","b2b","a4a"]
Phi = np.vectorize(lambda x: 0.5 * (1 + erf(x / sqrt(2))))
p2 = lambda t: float(2 * (1 - Phi(abs(t))))
num = lambda s: pd.to_numeric(s, errors="coerce").astype(float)
def tq(df):                                   # 97.5% t quantile (expansion about the normal)
    z = 1.959964; return z + (z**3 + z) / (4 * df) + (5*z**5 + 16*z**3 + 3*z) / (96 * df**2)
def show(t, title): print("\n== " + title); print(t.round(4).to_string(index=False))

# ------------------------------------------------------------------ data
def read(f):
    with pd.io.stata.StataReader(f) as r: names = list(r.variable_labels())
    low = {c.lower(): c for c in names}
    alias = {k: [low[c] for c in low if re.fullmatch(r"(_\d{4})*_?" + k, c)] for k in ITEMS}
    idc = [low[c] for c in low if re.search(r"panel_?id|id_?panel", c)]
    yr = next((low[c] for c in ("year", "a14y") if c in low), None)
    if yr is None or not idc: return None, []
    raw = pd.read_stata(f, columns=list(dict.fromkeys(idc + [yr] + sum(alias.values(), []))), convert_categoricals=False)
    y = num(raw[yr]); best, n = None, -1
    for c in idc:
        s = raw[c].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        s = s.where(raw[c].notna() & ~s.isin(["", "nan", ".", "0"]) & ~s.str.startswith("-"))
        k = int((pd.DataFrame({"i": s, "y": y}).dropna().groupby("i").y.nunique() > 1).sum())
        if k > n: best, n = s, k
    d = pd.DataFrame({"id": best, "year": y}); odd = []
    for k in ITEMS:
        v = pd.Series(np.nan, index=raw.index)
        for c in alias[k]:
            x = num(raw[c]); v = v.where(v.notna(), x.where(x >= 0))
        if k in ("b8", "l10", "e6"):
            bad = v[v.notna() & ~v.isin([1, 2])]
            if len(bad): odd.append(f"{f.parent.name} {k}: other codes {bad.value_counts().to_dict()}")
            v = v.map({1.0: 1.0, 2.0: 0.0})
        d[k] = v
    d.insert(0, "eco", f.parent.name)
    return d, odd

def files():
    by = {}
    for f in sorted(DATA.glob("*/*.dta")): by.setdefault(f.parent.name, []).append(f)
    out = []
    for e, fs in by.items():
        if e in SKIP or e.startswith("India"): continue
        # one file per economy: the one with most re-interviewed firms
        def score(f):
            d, _ = read(f)
            return -1 if d is None else int((d.dropna(subset=["id", "year"]).groupby("id").year.nunique() > 1).sum())
        out.append(fs[0] if len(fs) == 1 else max(fs, key=score))
    return out

def measures(d):
    """Indices standardised within economy and survey year."""
    g = [d.eco, d.year]
    def cover(c, lim):                        # an item asked of too few firms in a wave is not used
        ok = d[c].notna().groupby(g).transform("mean") >= lim
        return d[c].where(ok)
    def z(s):
        q = s.groupby(g); sd = q.transform("std"); return ((s - q.transform("mean")) / sd).where(sd > 1e-9)
    b8, l10 = cover("b8", .5), cover("l10", .5)
    d["CAP"] = z((z(b8) + z(l10)) / 2)
    d["fshare"] = cover("d12b", .1).where(lambda s: s.notna(), 100 - cover("d12a", .1)).clip(0, 100)
    d["xshare"] = (cover("d3b", .3) + cover("d3c", .3)).clip(0, 100)
    d["exporter"] = (d.xshare > 0).astype(float).where(d.xshare.notna())
    d["importer"] = (d.fshare > 0).astype(float).where(d.fshare.notna())
    d["licence"] = cover("e6", .1)
    U = pd.concat([z(d.fshare), z(cover("k3f", .1)), z(d.licence)], axis=1)
    d["UP"] = z(U.mean(axis=1).where(U.notna().sum(axis=1) >= 2))
    d["DOWN"] = z((z(d.xshare) + z(d.exporter)) / 2)
    d["lemp"] = np.log(d.l1.where(d.l1 > 0)); d["lsal"] = np.log(d.d2.where(d.d2 > 0))
    d["lage"] = np.log((d.year - d.b5.where(d.b5 > 1700)).clip(lower=0) + 1)
    d["fown"] = d.b2b.clip(0, 100) / 100
    d["lage"] = d.lage.fillna(d.lage.groupby(g).transform("median")); d["fown"] = d.fown.fillna(0)
    d["LP"] = z(d.lsal - d.lemp)
    e0, s0 = d.l2.where(d.l2 > 0), d.n3.where(d.n3 > 0)
    d["past_emp"] = (d.l1.where(d.l1 > 0) - e0) / ((d.l1 + e0) / 2)
    d["past_sal"] = d.lsal - np.log(s0)
    return d

def pairs(d):
    d = d.dropna(subset=["id", "year"]).copy()
    d = d[~d.duplicated(["eco", "id", "year"], keep=False)].sort_values(["eco", "id", "year"])
    nx = d.groupby(["eco", "id"]).shift(-1)
    for c in ["year","l1","lsal","CAP","UP","DOWN","exporter","importer","licence","LP"]: d[c + "_n"] = nx[c]
    d["gap"] = d.year_n - d.year
    d = d[d.gap >= MIN_GAP].copy(); d["per"] = d.eco + "|" + d.year.astype(int).astype(str) + "|" + d.year_n.astype(int).astype(str)
    a, b = d.l1.where(d.l1 > 0), d.l1_n.where(d.l1_n > 0)
    d["emp"] = (b - a) / ((a + b) / 2) / d.gap
    d["sal"] = (d.lsal_n - d.lsal) / d.gap    # log change: currency redenomination drops out with period effects
    def std(s, w=True):
        q = s.groupby(d.per)
        if w: s = s.clip(q.transform(lambda x: x.quantile(.01)), q.transform(lambda x: x.quantile(.99))); q = s.groupby(d.per)
        sd = q.transform("std"); return ((s - q.transform("mean")) / sd).where(sd > 1e-9)
    d["g_emp"], d["g_sal"] = std(d.emp, False), std(d.sal)
    for o in ("emp", "sal"): d["past_" + o] = std(d["past_" + o])
    for k in ("UP", "DOWN"): d["Cx" + k] = d.CAP * d[k]
    sec = d.per + "|" + d.a4a.fillna(-1).round().astype(int).astype(str)
    d["cell"] = np.where(sec.groupby(sec).transform("size") >= 5, sec, d.per + "|other")
    return d.reset_index(drop=True)

# ------------------------------------------------------------------ estimators
def prep(d, y, X):
    """Remove period-by-sector means. One fixed-effect dimension, so this is exact."""
    u = d[[y, "eco", "id", "per", "cell", *X]].replace([np.inf, -np.inf], np.nan).dropna()
    u["cell"] = np.where(u.groupby("cell")[y].transform("size") >= 2, u.cell, u.per + "|other")
    u = u[u.groupby("cell")[y].transform("size") >= 2]
    M = u[[y, *X]] - u.groupby("cell")[[y, *X]].transform("mean")
    return u, M[y].to_numpy(), M[X].to_numpy()

def ols(y, X, cl, k_fe):
    A = np.linalg.pinv(X.T @ X); b = A @ (X.T @ y); e = y - X @ b
    S = pd.DataFrame((X * e[:, None]) @ A).groupby(cl).sum().to_numpy(); G, n = len(S), len(y)
    c = G / max(G - 1, 1) * (n - 1) / max(n - X.shape[1] - k_fe, 1)
    return b, np.sqrt(c * (S ** 2).sum(0))

def by_economy(d, y, X, want, need=MIN_ECO):
    u, yy, XX = prep(d, y, X); R = []
    for eco, ix in u.groupby("eco").indices.items():
        k = u.cell.iloc[ix].nunique()
        if len(ix) < need or len(ix) - k - len(X) < 20: continue
        Xi = XX[ix]; keep = Xi.std(0) > 1e-9
        if not keep[[X.index(w) for w in want]].all() or yy[ix].std() < 1e-9: continue
        b, s = ols(yy[ix], Xi[:, keep], u.id.iloc[ix].to_numpy(), k); K = [x for x, f in zip(X, keep) if f]
        for w in want:
            j = K.index(w)
            if s[j] > 0: R.append((eco, w, b[j], s[j], len(ix)))
    T = pd.DataFrame(R, columns=["eco", "term", "b", "se", "n"])
    if set(np.unique(u[y])) <= {0.0, 1.0} and len(T):
        # Rare yes/no outcomes: an economy with few events gets a small error and an estimate
        # near zero, which would bias the average. Weight by sample size instead.
        v = (T.se ** 2 * T.n).groupby(T.term).transform("mean"); T["se"] = np.sqrt(v / T.n)
    return T

def pooled(d, y, X, want):
    u, yy, XX = prep(d, y, X); b, s = ols(yy, XX, u.eco.to_numpy(), 0)
    return {w: (b[X.index(w)], s[X.index(w)], len(u), u.eco.nunique()) for w in want}

def tau2(b, v):                               # Paule-Mandel
    def q(t): w = 1 / (v + t); m = (w * b).sum() / w.sum(); return (w * (b - m) ** 2).sum() - (len(b) - 1)
    if q(0) <= 0: return 0.0
    lo, hi = 0.0, 1.0
    while q(hi) > 0: hi *= 2
    for _ in range(60):
        m = (lo + hi) / 2; lo, hi = (m, hi) if q(m) > 0 else (lo, m)
    return (lo + hi) / 2

def remeta(b, se):
    """Random-effects mean with Hartung-Knapp standard error (never below the usual one)."""
    b, v = np.asarray(b, float), np.asarray(se, float) ** 2; t = tau2(b, v); w = 1 / (v + t)
    m = (w * b).sum() / w.sum(); k = len(b)
    s = sqrt(max((w * (b - m) ** 2).sum() / (k - 1), 1) / w.sum())
    return dict(b=m, se=s, lo=m - tq(k-1) * s, hi=m + tq(k-1) * s, p=p2(m / s), tau=sqrt(t), k=k)

def holm(p):
    p = np.asarray(p); out = np.empty(len(p)); run = 0
    for r, i in enumerate(np.argsort(p)): run = max(run, (len(p) - r) * p[i]); out[i] = min(run, 1)
    return out

def posterior(b, se):                         # empirical-Bayes estimate and uncertainty per economy
    m = remeta(b, se); t = m["tau"] ** 2; v = np.asarray(se) ** 2; w = t / (t + v) if t > 0 else 0 * v
    return m["b"] + w * (np.asarray(b) - m["b"]), np.sqrt(w * v + ((1 - w) * m["se"]) ** 2)

def gateway_error(A, P, seed=1, B=2000):
    """Of economies where the joint-adoption test is right that the two go together
    (true link > D_ADOPT), the share where capability does not raise the pay-off
    (true interaction <= D_PAY). Uses the estimated distribution of TRUE effects, so
    that sampling noise in small economies is not counted as an error."""
    J = A.merge(P, on="eco", suffixes=("_a", "_p")); rng = np.random.default_rng(seed); Z = rng.standard_normal((20000, 2))
    def one(q):
        a, p = q.b_a.to_numpy(), q.b_p.to_numpy(); ta, tp = tau2(a, q.se_a.to_numpy()**2), tau2(p, q.se_p.to_numpy()**2)
        ma, mp = remeta(a, q.se_a)["b"], remeta(p, q.se_p)["b"]
        w = 1 / np.sqrt((q.se_a**2 + ta) * (q.se_p**2 + tp)); c = float((w * (a - ma) * (p - mp)).sum() / w.sum())
        r = np.clip(c / sqrt(ta * tp), -.95, .95) if ta * tp > 0 else 0.0
        x = ma + sqrt(ta) * Z[:, 0]; y = mp + sqrt(tp) * (r * Z[:, 0] + sqrt(1 - r * r) * Z[:, 1]); up = x > D_ADOPT
        return up.mean(), (y[up] <= D_PAY).mean() if up.sum() > 50 else np.nan
    est = one(J); bs = np.array([one(J.iloc[rng.integers(0, len(J), len(J))]) for _ in range(B)])
    lo, hi = np.nanquantile(bs[:, 1], [.025, .975]); z = lambda s: J["b_" + s] / J["se_" + s]
    naive = float(((z("a") > 1.96) & (J.b_p - 1.645 * J.se_p <= 0)).sum() / max((z("a") > 1.96).sum(), 1))
    return dict(economies=len(J), share_joint_adoption=est[0], gateway_error=est[1], lo=lo, hi=hi, verdict_based=naive)

CTL = {"g_emp": ["lemp","lage","fown"], "g_sal": ["lsal","lemp","lage","fown"]}
CTL["past_emp"] = CTL["past_sal"] = ["lage","fown"]; BASE = ["lemp","lage","fown"]
ENTRY = {"exporter": "start exporting", "importer": "start foreign inputs", "licence": "start foreign licence"}

def income():
    f = DATA.parent / "wdi_gdp_ppp.json"
    if not f.exists():
        u = "https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.KD?format=json&per_page=20000&date=2000:2026"
        f.write_bytes(urllib.request.urlopen(u, timeout=120).read())
    fix = {"Russia":"russian federation","Venezuela":"venezuela rb","Czech Republic":"czechia","Vietnam":"viet nam","Côte d'Ivoire":"cote divoire"}
    k = lambda s: re.sub(r"[^a-z ]", "", s.lower()).strip()
    G = {}
    for r in json.loads(f.read_text(encoding="utf-8"))[1]:
        if r["value"]: G.setdefault(k(r["country"]["value"]), {})[int(r["date"])] = r["value"]
    def get(eco, y):
        g = G.get(fix.get(eco, k(eco))) or G.get(k(eco)) or {}
        c = [t for t in g if abs(t - y) <= 3]; return np.log(g[min(c, key=lambda t: abs(t - y))]) if c else np.nan
    return get

def metareg(T, x):
    T = T.assign(x=T.eco.map(x)).dropna(subset=["x"]); xx = T.x - T.x.mean(); X = np.column_stack([np.ones(len(T)), xx])
    b, v = T.b.to_numpy(), T.se.to_numpy() ** 2; t = tau2(b, v)
    for _ in range(50):                       # moment update of the residual heterogeneity
        W = 1 / (v + t); A = np.linalg.inv(X.T @ (X * W[:, None])); c = A @ (X.T @ (W * b)); r = b - X @ c
        t2 = max(t * (W * r * r).sum() / max(len(b) - 2, 1), 0)
        if abs(t2 - t) < 1e-10: break
        t = t2
    s = sqrt(A[1, 1] * max((W * r * r).sum() / (len(b) - 2), 1)); return dict(b=c[1], se=s, lo=c[1]-tq(len(b)-2)*s, hi=c[1]+tq(len(b)-2)*s, p=p2(c[1]/s), k=len(b))

# ------------------------------------------------------------------ modes
def load():
    L, odd = [], []
    for f in files():
        d, o = read(f); odd += o
        if d is not None: L.append(d)
    return measures(pd.concat(L, ignore_index=True)), odd

def check():
    d, odd = load(); P = pairs(d); OUT.mkdir(parents=True, exist_ok=True)
    print("economies", d.eco.nunique(), "| interviews", len(d), "| firm-periods with gap >= %d years:" % MIN_GAP, len(P))
    use = {"growth, downstream": ["g_emp","CAP","DOWN"], "growth, upstream": ["g_emp","CAP","UP"], "sales growth, downstream": ["g_sal","CAP","DOWN"], "sales growth, upstream": ["g_sal","CAP","UP"]}
    for n, c in use.items():
        q = P.dropna(subset=c + BASE); s = q.groupby("eco").size(); print(f"  {n}: {len(q)} firm-periods; economies >=50: {(s>=50).sum()}, >=100: {(s>=100).sum()}")
    for v, n in ENTRY.items():
        q = P[(P[v] == 0) & P[v + "_n"].notna() & P.CAP.notna()]; s = q.groupby("eco").size(); print(f"  could {n}: {len(q)} firm-periods; economies >=50: {(s>=50).sum()}")
    print("\nunexpected answer codes:", *(odd or ["none"]), sep="\n  ")
    m = d.groupby(["eco","year"])[["b8","l10","exporter","importer","licence"]].mean().mul(100).round(1); m["n"] = d.groupby(["eco","year"]).size()
    m.to_csv(OUT / "check_prevalence.csv"); print("\njumps of more than 30 points between surveys (possible change of question):")
    for c in ["b8","l10","exporter","importer","licence"]:
        j = m[c].groupby(level=0).diff()
        for (e, y), v in j[j.abs() > 30].items(): print(f"  {e} {int(y)} {c}: {v:+.0f} points to {m.loc[(e, y), c]:.0f}%")
    em = [f"{e} {int(y)}" for (e, y), r in m.iterrows() if np.isnan(r.b8) or np.isnan(r.l10)]; print("\nsurveys without certification or training:", "; ".join(em) or "none")
    try: g = income(); print("no income figure:", "; ".join(sorted({e for e, y in m.index if np.isnan(g(e, y))})) or "none")
    except Exception as e: print("income download failed:", e)
    print("\nNo associations were computed.")

def analyse(d, get=None):
    P = pairs(d); OUT.mkdir(parents=True, exist_ok=True); res, E = {}, []
    LK = ["UP", "DOWN"]
    # 1 confirmatory: entry
    R = []
    for v, n in ENTRY.items():
        q = P[P[v] == 0].copy(); T = by_economy(q, v + "_n", ["CAP"] + BASE, ["CAP"]); T["test"] = "entry: " + n; E.append(T)
        pl = pooled(q, v + "_n", ["CAP"] + BASE, ["CAP"])["CAP"]; R.append(dict(test=n, **remeta(T.b, T.se), base=q[v + "_n"].mean(), pooled=pl[0], pooled_se=pl[1], n=pl[2])); res[v] = T
    R = pd.DataFrame(R); R["p_holm"] = holm(R.p); show(R, "1 CONFIRMATORY entry: change in probability per SD of capability"); R.to_csv(OUT / "s1_entry.csv", index=False)
    # 2 confirmatory: pay-off
    K = []
    for o in ("g_emp", "g_sal"):
        for l in LK:
            X = ["CAP", l, "Cx" + l] + CTL[o]; T = by_economy(P, o, X, ["CAP", l, "Cx" + l]); T["test"] = f"growth {o} {l}"; E.append(T)
            t = T[T.term == "Cx" + l]; res[(o, l)] = T; pl = pooled(P, o, X, ["Cx" + l])["Cx" + l]
            K.append(dict(outcome=o, link=l, **remeta(t.b, t.se), pooled=pl[0], pooled_se=pl[1], n=pl[2]))
    K = pd.DataFrame(K); K["p_holm"] = holm(K.p); K["p_below"] = Phi((K.b - D_PAY) / K.se); K["p_above"] = 1 - Phi((K.b + D_PAY) / K.se); K["p_equiv"] = K[["p_below","p_above"]].max(axis=1)
    def verdict(r):
        if r.p_holm < .05 and r.p_equiv >= .05: return "pay-off gateway" if r.b > 0 else "substitution"
        if r.p_equiv < .05: return "equivalent to zero"
        return "meaningful pay-off gateway ruled out" if r.p_below < .05 else "inconclusive"
    K["verdict"] = K.apply(verdict, axis=1); show(K, "2 CONFIRMATORY pay-off: capability x linkage on later growth (SD)"); K.to_csv(OUT / "s2_payoff.csv", index=False)
    # 3 confirmatory: gateway error; benchmark of tests
    G, B = [], []
    for l in LK:
        A = by_economy(P, l, ["CAP"] + BASE, ["CAP"]); A["test"] = "joint adoption " + l; E.append(A); m = remeta(A.b, A.se); B.append(dict(test="joint adoption", link=l, outcome="", **m, share_positive=float((A.b / A.se > 1.96).mean())))
        for o in ("emp", "sal"):
            C = by_economy(P, "past_" + o, ["CAP", l, "Cx" + l] + CTL["past_" + o], ["Cx" + l]); B.append(dict(test="cross-section, past growth", link=l, outcome=o, **remeta(C.b, C.se), share_positive=float((C.b / C.se > 1.96).mean())))
            t = res[("g_" + o, l)]; t = t[t.term == "Cx" + l]; B.append(dict(test="panel, later growth", link=l, outcome=o, **remeta(t.b, t.se), share_positive=float((t.b / t.se > 1.96).mean())))
            G.append(dict(link=l, outcome=o, **gateway_error(A, t)))
    G, B = pd.DataFrame(G), pd.DataFrame(B); show(G, "3 CONFIRMATORY gateway error"); G.to_csv(OUT / "s3_gateway_error.csv", index=False); show(B, "4 BENCHMARK three tests on the same firm-periods"); B.to_csv(OUT / "s4_tests.csv", index=False)
    # 5 rival theories: lead and lag
    S = []
    for l in LK:
        for nm, y, x, own in [("capability -> later " + l, l + "_n", "CAP", l), (l + " -> later capability", "CAP_n", l, "CAP")]:
            T = by_economy(P, y, [x, own] + BASE, [x]); S.append(dict(path=nm, **remeta(T.b, T.se))); res[nm] = T
    for l in LK:
        for o in ("g_emp", "g_sal"):
            T = res[(o, l)]
            for w in ("CAP", l): t = T[T.term == w]; S.append(dict(path=f"{w} -> {o} (with {l})", **remeta(t.b, t.se)))
    S = pd.DataFrame(S); show(S, "5 RIVAL THEORIES lead-lag and main effects"); S.to_csv(OUT / "s5_rivals.csv", index=False)
    # 6 closest study: development gradient
    if get:
        y0 = P.groupby("eco").year.mean(); x = {e: get(e, round(v)) for e, v in y0.items()}; M = []
        q = P[P.exporter == 0]; T = by_economy(q, "exporter_n", ["LP"] + BASE, ["LP"]); M.append(dict(gradient="productivity -> start exporting", **metareg(T, x)))
        T = by_economy(P, "LP_n", ["exporter", "LP"] + BASE, ["exporter"]); M.append(dict(gradient="exporting -> later productivity", **metareg(T, x)))
        for v, n in ENTRY.items(): M.append(dict(gradient="capability -> " + n, **metareg(res[v], x)))
        for (o, l) in [(o, l) for o in ("g_emp", "g_sal") for l in LK]: t = res[(o, l)]; M.append(dict(gradient=f"capability x {l} -> {o}", **metareg(t[t.term == "Cx" + l], x)))
        M = pd.DataFrame(M); show(M, "6 BENCHMARK change in effect per unit of log GDP per person"); M.to_csv(OUT / "s6_development.csv", index=False)
    # 7 prediction in economies left out
    Q = []
    for y, sub, sets in [("g_emp", P, 1), ("g_sal", P, 1), ("exporter_n", P[P.exporter == 0], 0), ("importer_n", P[P.importer == 0], 0)]:
        c = CTL.get(y, BASE); N = {"controls": c, "+ capability": c + ["CAP"]}
        if sets: N.update({"+ linkages": c + ["CAP", *LK], "+ interactions": c + ["CAP", *LK, "CxUP", "CxDOWN"]})
        else: N.update({"+ productivity only": c + ["LP"], "+ both": c + ["CAP", "LP"]})
        full = list(dict.fromkeys(sum(N.values(), []))); u, yy, _ = prep(sub, y, full); D = u[full] - u.groupby("cell")[full].transform("mean"); eco = u.eco.to_numpy(); base = None
        for nm, X in N.items():
            XX = D[X].to_numpy(); sse = {}; A0, c0 = XX.T @ XX, XX.T @ yy
            for e in np.unique(eco):
                i = eco == e; b = np.linalg.pinv(A0 - XX[i].T @ XX[i]) @ (c0 - XX[i].T @ yy[i]); sse[e] = ((yy[i] - XX[i] @ b) ** 2).sum()
            sse = pd.Series(sse); base = sse if base is None else base; tot = pd.Series({e: (yy[eco == e] ** 2).sum() for e in sse.index}); rng = np.random.default_rng(1); bs = []
            for _ in range(1000): k = rng.integers(0, len(sse), len(sse)); bs.append((base.iloc[k].sum() - sse.iloc[k].sum()) / tot.iloc[k].sum())
            Q.append(dict(target=y, model=nm, r2_out=1 - sse.sum() / tot.sum(), gain=(base.sum() - sse.sum()) / tot.sum(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), n=len(u), k=len(sse)))
    Q = pd.DataFrame(Q); show(Q, "7 BENCHMARK prediction in left-out economies"); Q.to_csv(OUT / "s7_prediction.csv", index=False)
    # 8 gateway map
    def side(T, cut):
        T = T[T.n >= MIN_MAP]; m, s = posterior(T.b, T.se); pr = 1 - Phi((cut - m) / np.maximum(s, 1e-9)); return pd.DataFrame({"eco": T.eco.to_numpy(), "est": m, "pr": pr, "n": T.n.to_numpy()})
    t = res[("g_emp", "DOWN")]; W = side(res["exporter"], D_ENT).merge(side(t[t.term == "CxDOWN"], D_PAY), on="eco", suffixes=("_entry", "_pay"))
    f = lambda p: "yes" if p >= CUT else "no" if p <= 1 - CUT else "?"
    W["group"] = [{"yesno": "entry only", "noyes": "pay-off only", "yesyes": "both", "nono": "neither"}.get(f(a) + f(b), "can't tell") for a, b in zip(W.pr_entry, W.pr_pay)]
    W.to_csv(OUT / "s8_gateway_map.csv", index=False); print("\n== 8 GATEWAY MAP (exporting, employment growth)\n" + W.group.value_counts().to_string()); print(W.sort_values("group").round(3).to_string(index=False))
    # 9 robustness of 1 and 2
    F = []; x1 = d.groupby(["eco","year"])[["b8","l10"]].mean(); j = x1.groupby(level=0).diff().abs().max(axis=1); jump = {e for (e, _), v in j.items() if v > .30}
    x2 = d.groupby(["eco","year"])[["b8","l10","exporter","importer","licence"]].mean(); j2 = x2.groupby(level=0).diff().abs().max(axis=1); jump2 = {e for (e, _), v in j2.items() if v > .30}
    atr = d.dropna(subset=["id"]).copy(); last = atr.groupby("eco").year.transform("max"); atr = atr[atr.year < last]; kk = set(zip(P.eco, P.id, P.year)); atr["back"] = [float(t in kk) for t in zip(atr.eco, atr.id, atr.year)]; atr["per"] = atr.eco + "|" + atr.year.astype(str); atr["cell"] = atr.per
    AX = ["CAP"] + BASE; uu, yb, Xb = prep(atr, "back", AX); b, s = ols(yb, Xb, uu.eco.to_numpy(), 0); print("\nRe-interviewed, per SD of capability: %.4f (se %.4f, p = %.3f, n = %d)" % (b[0], s[0], p2(b[0] / s[0]), len(uu)))
    for nm, q in [("all", P), ("no suspected question change", P[~P.eco.isin(jump)]), ("no jump in any capability or linkage item", P[~P.eco.isin(jump2)]), ("without Egypt", P[~P.eco.str.startswith("Egypt")]), ("gap 3-8 years", P[P.gap.between(3, 8)]), ("before 2020 only", P[P.year_n < 2020]), ("firms with 20+ workers", P[P.l1 >= 20]), ("certification only", "b8"), ("training only", "l10")]:
        if isinstance(q, str):
            c, q = q, P.copy(); g = d.groupby(["eco","year"])[c].agg(["mean","std"]); ix = pd.MultiIndex.from_arrays([q.eco, q.year]); sd = g["std"].reindex(ix).to_numpy(); q["CAP"] = (q[c] - g["mean"].reindex(ix).to_numpy()) / np.where(sd > 1e-9, sd, np.nan)
            for l in LK: q["Cx" + l] = q.CAP * q[l]
        for v, n in ENTRY.items(): T = by_economy(q[q[v] == 0], v + "_n", ["CAP"] + BASE, ["CAP"]); F.append(dict(sample=nm, test=n, **remeta(T.b, T.se)))
        for o in ("g_emp", "g_sal"):
            for l in LK: T = by_economy(q, o, ["CAP", l, "Cx" + l] + CTL[o], ["Cx" + l]); F.append(dict(sample=nm, test=f"capability x {l} -> {o}", **remeta(T.b, T.se)))
    F = pd.DataFrame(F); show(F, "9 ROBUSTNESS"); F.to_csv(OUT / "s9_robustness.csv", index=False)
    pd.concat(E).to_csv(OUT / "s_by_economy.csv", index=False); print("\nSaved to", OUT); return R, K, G, B

def sim(reps=400, n=300):
    """False and true alarms of each test when the truth is known. a = unobserved quality that
    raises capability, linkage and growth; sel = entry gateway; pay = pay-off gateway."""
    rng = np.random.default_rng(7); O = []
    for nm, sel, pay, a in [("neither",0,0,0),("entry only",.3,0,0),("pay-off only",0,.2,0),("both",.3,.2,0),("neither, unobserved quality",0,0,.4),("entry only, unobserved quality",.3,0,.4)]:
        H = np.zeros(3)
        for _ in range(reps):
            q = rng.standard_normal(n); c = a*q + rng.standard_normal(n); c = (c > .5) + (c > 1.3); c = (c - c.mean()) / c.std()
            l = (sel*c + a*q + rng.standard_normal(n) > .7) * 1.0; l = (l - l.mean()) / l.std()
            mean = lambda: .05*c + .05*l + pay*c*l + a*.3*(q + q*q*.5)
            past, late = .5*mean() + rng.standard_normal(n), mean() + rng.standard_normal(n)
            X1, X2 = np.column_stack([np.ones(n), c]), np.column_stack([np.ones(n), c, l, c*l])
            for j, (y, X, k) in enumerate([(l, X1, 1), (past, X2, 3), (late, X2, 3)]): b, s = ols(y, X, np.arange(n), 0); H[j] += b[k] / s[k] > 1.96
        O.append(dict(truth=nm, pay_off_exists=pay > 0, joint_adoption=H[0]/reps, past_growth=H[1]/reps, later_growth=H[2]/reps))
    O = pd.DataFrame(O); OUT.mkdir(parents=True, exist_ok=True); O.to_csv(OUT / "s0_simulation.csv", index=False); show(O, "SIMULATION share of studies concluding 'complementarity' (%d firms, %d runs)" % (n, reps))

if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else "check"
    if m == "sim": sim()
    elif m == "run":
        try: g = income()
        except Exception as e: print("income download failed, section 6 skipped:", e); g = None
        analyse(load()[0], g)
    else: check()
