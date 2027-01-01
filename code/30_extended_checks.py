"""Exploratory checks added AFTER the Study 3 results were known (not in STUDY3_PLAN.md).
  U  Study 3 in original units: percentage points of annual growth, and predicted growth
  Q  equivalence tests at bounds of 0.01, 0.02, 0.03 and 0.05
  C  Study 3 with each linkage item on its own
  F  firm fixed effects, firms with at least three interviews (Studies 2 and 3)
  M  missing data: what is missing, who is excluded, inverse-probability weights (Studies 1-3)
Usage (from the repository root): python code/30_extended_checks.py [U] [Q] [C] [F] [M]      default: all
Writes aggregate results only."""
import contextlib, importlib.util, io, sys, tempfile, warnings
from math import sqrt
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "study3"; OUT.mkdir(parents=True, exist_ok=True)
sp = importlib.util.spec_from_file_location("s3", ROOT / "code" / "25_study3_analysis.py"); s3 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s3)
INDIA = ROOT / "data/assets-download/WBES-Panel_India2025_Data/India_2014_2022_2025.dta"
p2, Phi = s3.p2, s3.Phi
def show(t, title): print("\n== " + title); print(t.round(4).to_string(index=False), flush=True)
def save(t, f, title): t.to_csv(OUT / f, index=False); show(t, title)
def equiv(b, se, d): return float(max(Phi((b - d) / se), 1 - Phi((b + d) / se)))

# ------------------------------------------------------------------ data
CACHE = {}
def study3():
    if "P" not in CACHE:
        d = s3.load()[0]; g = [d.eco, d.year]
        def cover(c, lim): return d[c].where(d[c].notna().groupby(g).transform("mean") >= lim)
        def z(s): q = s.groupby(g); sd = q.transform("std"); return ((s - q.transform("mean")) / sd).where(sd > 1e-9)
        d["zFIN"], d["zCRE"], d["zLIC"], d["zEXD"], d["zEXS"] = z(d.fshare), z(cover("k3f", .1)), z(d.licence), z(d.exporter), z(d.xshare)
        P = s3.pairs(d)
        for k in ("FIN", "CRE", "LIC", "EXD", "EXS"): P["Cz" + k] = P.CAP * P["z" + k]
        q = P.sal.groupby(P.per); P["pp_emp"] = 100 * P.emp; P["pp_sal"] = 100 * P.sal.clip(q.transform(lambda x: x.quantile(.01)), q.transform(lambda x: x.quantile(.99)))
        CACHE["P"] = P
    return CACHE["P"].copy()

def india():
    """Study 2 firm-periods with the corrected capability measure, as used in the article."""
    if "I" not in CACHE:
        src = (ROOT / "code/19_panel_analysis.py").read_text(encoding="utf-8")
        def sub(s, a, c): assert s.count(a) == 1, a[:40]; return s.replace(a, c)
        src = sub(src, '"_2022_2025_r2"]\nmiss', '"_2022_2025_r2","_2014_h3","_2014_h4a","_2014_h4b"]\nmiss'); line = 'for c in ["b8","l10","h1","h5","e6","c22b"]: d[c] = yn(d[c])'
        src = sub(src, line, line + '\nd["h5"] = d["h5"].where(d.year != 2014, pd.concat([yn(d[c]) for c in ("_2014_h3","_2014_h4a","_2014_h4b")], axis=1).max(axis=1))')
        ns = {"__name__": "v"}; argv = sys.argv; sys.argv = ["19", str(INDIA), tempfile.mkdtemp()]
        with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, "19", "exec"), ns)
        sys.argv = argv; CACHE["I"] = ns
    return CACHE["I"]

def fit_eco(d, y, X, L, w=None):
    """Linear combinations L (rows) of the coefficients, economy by economy, then random-effects averages."""
    cols = [y, "eco", "id", "per", "cell", *X] + ([w] if w else []); u = d[cols].replace([np.inf, -np.inf], np.nan).dropna()
    u["cell"] = np.where(u.groupby("cell")[y].transform("size") >= 2, u.cell, u.per + "|other"); u = u[u.groupby("cell")[y].transform("size") >= 2]
    W = u[w].to_numpy() if w else np.ones(len(u)); V = u[[y, *X]]; tot = pd.Series(W, u.index).groupby(u.cell).transform("sum"); M = V - V.mul(W, axis=0).groupby(u.cell).transform("sum").div(tot, axis=0)
    yy, XX = M[y].to_numpy(), M[X].to_numpy(); L = np.atleast_2d(L); B, S, N = [], [], []
    for e, i in u.groupby("eco").indices.items():
        k = u.cell.iloc[i].nunique(); n = len(i)
        if n < s3.MIN_ECO or n - k - len(X) < 20: continue
        Xi, keep = XX[i], XX[i].std(0) > 1e-9
        if not keep[np.abs(L).sum(0) > 0].all() or yy[i].std() < 1e-9: continue
        Xi = Xi[:, keep]; wi = W[i]; A = np.linalg.pinv(Xi.T @ (Xi * wi[:, None])); b = A @ (Xi.T @ (wi * yy[i])); r = yy[i] - Xi @ b
        C = pd.DataFrame((Xi * (wi * r)[:, None]) @ A).groupby(u.id.iloc[i].to_numpy()).sum().to_numpy() @ L[:, keep].T; G = len(C)
        B.append(L[:, keep] @ b); S.append(np.sqrt((C**2).sum(0) * G / max(G-1, 1) * (n-1) / max(n - Xi.shape[1] - k, 1))); N.append(n)
    B, S = np.array(B), np.array(S); return [dict(**s3.remeta(B[:, j], S[:, j]), n=int(sum(N))) for j in range(len(L))]

# ------------------------------------------------------------------ U original units
def part_u():
    P = study3(); R, F, D = [], [], []
    for o in ("emp", "sal"):
        q = P.dropna(subset=["g_" + o, "CAP"]); g = q.groupby("per")["pp_" + o]; sd = g.std()[g.size() >= 50]
        D.append(dict(outcome=o, periods=len(sd), sd_q25=sd.quantile(.25), sd_median=sd.median(), sd_q75=sd.quantile(.75), **{f"points_for_{b}_sd": b * sd.median() for b in (.01, .02, .03, .05)}))
    save(pd.DataFrame(D), "s16_units.csv", "U1 standard deviation of annual growth within survey pairs, percentage points a year")
    for l in ("UP", "DOWN"):
        lv = P.dropna(subset=["DOWN", "exporter"]).groupby("exporter").DOWN.mean(); lo, hi = (lv[0.], lv[1.]) if l == "DOWN" else (-1., 1.)
        for o in ("emp", "sal"):
            X = ["CAP", l, "Cx" + l] + s3.CTL["g_" + o]; z = [0.] * (len(X) - 3); grid = np.arange(-1, 2.01, .25)
            C = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 2*lo], [2, 0, 2*hi], [0, 0, 2*(hi-lo)]]; r = fit_eco(P, "pp_" + o, X, [c + z for c in C])
            for nm, x in zip(["capability, per SD", "linkage, per SD", "interaction", "high minus low capability, low linkage", "high minus low capability, high linkage", "difference between the two"], r): R.append(dict(link=l, outcome=o, quantity=nm, **x))
            for side, v in (("low", lo), ("high", hi)):
                for c, x in zip(grid, fit_eco(P, "pp_" + o, X, [[c, v, c*v] + z for c in grid])): F.append(dict(link=l, outcome=o, linkage=side, linkage_sd=v, capability=c, b=x["b"], lo=x["lo"], hi=x["hi"], k=x["k"]))
    save(pd.DataFrame(R).drop(columns=["se"]), "s16_original_units.csv", "U2 annual growth in percentage points; low and high capability are 1 SD below and above the mean")
    pd.DataFrame(F).to_csv(OUT / "s16_predicted.csv", index=False); print("predicted growth saved:", len(F), "points")

# ------------------------------------------------------------------ Q equivalence at several bounds
def part_q():
    R = []; K = pd.read_csv(OUT / "s2_payoff.csv"); I = pd.read_csv(ROOT / "results/panel_corrected/v1/p2_confirmatory.csv")
    for s, T in (("Study 2", I.assign(name=I.term + " " + I.outcome)), ("Study 3", K.assign(name="CAPx" + K.link + " " + K.outcome))):
        for _, r in T.iterrows(): R.append(dict(study=s, test=r["name"], b=r.b, se=r.se, **{f"p_equiv_{d}": equiv(r.b, r.se, d) for d in (.01, .02, .03, .05)}, **{f"p_below_{d}": float(Phi((r.b - d) / r.se)) for d in (.01, .02, .03, .05)}, smallest_bound=abs(r.b) + 1.645 * r.se))
    save(pd.DataFrame(R), "s17_equivalence.csv", "Q p-values of equivalence tests at four bounds (p_below: complementarity of at least that size rejected)")

# ------------------------------------------------------------------ C single items
def part_c():
    P = study3(); R = []
    for k, nm, fam in (("FIN", "foreign inputs", 1), ("CRE", "supplier credit and customer advances", 1), ("LIC", "licensed technology", 1), ("EXD", "exporter", 2), ("EXS", "export share of sales", 2)):
        for o in ("g_emp", "g_sal"):
            X = ["CAP", "z" + k, "Cz" + k] + s3.CTL[o]; r = fit_eco(P, o, X, [[0, 0, 1] + [0] * (len(X) - 3)])[0]; R.append(dict(item=nm, outcome=o, family=fam, **r))
    R = pd.DataFrame(R); R["p_holm"] = R.groupby("family").p.transform(lambda s: s3.holm(s)); R["p_equiv_05"] = [equiv(b, s, .05) for b, s in zip(R.b, R.se)]; R["p_equiv_03"] = [equiv(b, s, .03) for b, s in zip(R.b, R.se)]
    save(R, "s18_items.csv", "C capability x single linkage items on later growth, Study 3 (SD)")

# ------------------------------------------------------------------ F firm fixed effects
def sweep(V, groups, it=3000):
    """Remove several sets of group means by alternating projections."""
    V = V.copy(); C = [(np.unique(g, return_inverse=True)[1]) for g in groups]; N = [np.bincount(c).astype(float) for c in C]
    for _ in range(it):
        m = 0.
        for c, n in zip(C, N):
            for j in range(V.shape[1]): a = np.bincount(c, V[:, j], len(n)) / n; V[:, j] -= a[c]; m = max(m, np.abs(a).max())
        if m < 1e-9: break
    return V
def reg(u, y, X, groups, firm):
    V = sweep(u[[y, *X]].to_numpy(float), groups); yy, XX = V[:, 0], V[:, 1:]; A = np.linalg.pinv(XX.T @ XX); b = A @ (XX.T @ yy); e = yy - XX @ b
    S = pd.DataFrame((XX * e[:, None]) @ A).groupby(u[firm].to_numpy()).sum().to_numpy(); G = len(S); return b, np.sqrt((S**2).sum(0) * G / (G - 1))
def part_f():
    R, W = [], []
    P = study3(); I = india()["P"].copy(); I["ps"], I["pt"] = I.period.astype(str) + "_" + I.sector.astype(str), I.period.astype(str) + "_" + I.state.astype(str); P["fid"] = P.eco + "|" + P.id.astype(str)
    for study, D, firm, fe, sets, ys, ctl in (("Study 2, India", I, "panelid", ["ps", "pt"], [(["CAP", "UP", "EXP", "WEB", "CAPxUP", "CAPxEXP", "CAPxWEB"], ["CAPxUP", "CAPxEXP"])], {"emp": "sg_emp", "sal": "sg_sal"}, ["lage", "fown"]),
                                     ("Study 3", P, "fid", ["cell"], [(["CAP", "UP", "CxUP"], ["CxUP"]), (["CAP", "DOWN", "CxDOWN"], ["CxDOWN"])], {"emp": "g_emp", "sal": "g_sal"}, ["lage", "fown"])):
        for X, ix in sets:
            for o, y in ys.items():
                size = ["lemp"] if o == "emp" else ["lsal", "lemp"]; u = D[[y, firm, *fe, *X, *ctl, *size]].replace([np.inf, -np.inf], np.nan).dropna()
                for _ in range(20):                              # keep firms seen twice, in cells with two or more firms
                    n = len(u); u = u[u.groupby(firm)[y].transform("size") >= 2]
                    for f in fe: u = u[u.groupby(f)[y].transform("size") >= 2]
                    if len(u) == n: break
                if u[firm].nunique() < 100: print("too few firms:", study, ix, o, u[firm].nunique()); continue
                G = [u[f].to_numpy() for f in fe]; F_ = G + [u[firm].to_numpy()]
                for nm, xx, gg in (("same firms, pooled", X + ctl + size, G), ("firm fixed effects", X, F_), ("firm fixed effects, starting size", X + size, F_)):
                    b, s = reg(u, y, xx, gg, firm)
                    for t in ["CAP"] + ix: j = xx.index(t); R.append(dict(study=study, outcome=o, model=nm, term=t, b=b[j], se=s[j], lo=b[j]-1.96*s[j], hi=b[j]+1.96*s[j], p=p2(b[j]/s[j]), p_equiv_05=equiv(b[j], s[j], .05), p_below_05=float(Phi((b[j]-.05)/s[j])), detectable=2.8*s[j], firms=u[firm].nunique(), n=len(u)))
                mu = u.groupby(firm)[X].transform("mean"); mu.columns = ["m_" + c for c in X]; q = pd.concat([u, mu], axis=1); xx = X + list(mu.columns) + ctl + size; b, s = reg(q, y, xx, G, firm)
                for t in ["CAP"] + ix:
                    for lab, c in (("within-between: within", t), ("within-between: between minus within", "m_" + t)): j = xx.index(c); R.append(dict(study=study, outcome=o, model=lab, term=t, b=b[j], se=s[j], lo=b[j]-1.96*s[j], hi=b[j]+1.96*s[j], p=p2(b[j]/s[j]), p_equiv_05=equiv(b[j], s[j], .05), p_below_05=float(Phi((b[j]-.05)/s[j])), detectable=2.8*s[j], firms=u[firm].nunique(), n=len(u)))
                a, c = sweep(u[X].to_numpy(float), G), sweep(u[X].to_numpy(float), F_)
                for t in ["CAP"] + [x for x in X if x in ("UP", "DOWN", "EXP")] + ix: j = X.index(t); W.append(dict(study=study, outcome=o, variable=t, within_share_of_variance=c[:, j].var() / a[:, j].var(), firms_changing=float((u.groupby(firm)[t].agg(lambda s: s.max() - s.min()) > .25).mean()), firms=u[firm].nunique(), n=len(u)))
    save(pd.DataFrame(R), "s19_firm_effects.csv", "F1 firm fixed effects, firms with at least three interviews (SD)"); save(pd.DataFrame(W), "s19_within_variation.csv", "F2 how much capability and linkage changed within firms")

# ------------------------------------------------------------------ M missing data
def smd(d, inc, V):
    R = []
    for v in V:
        a, b = d.loc[inc, v].dropna(), d.loc[~inc, v].dropna()
        if len(a) > 30 and len(b) > 30: R.append(dict(variable=v, included=a.mean(), excluded=b.mean(), smd=(a.mean() - b.mean()) / sqrt((a.var() + b.var()) / 2), n_included=len(a), n_excluded=len(b)))
    return R
def steps(d, need, cell, study, outcome):
    """Sequential exclusions. 'Not asked' means that no firm in the same survey and sector had a value."""
    R = [dict(study=study, outcome=outcome, step="available", remaining=len(d), dropped=0, not_asked=0, no_answer=0)]; ok = pd.Series(True, d.index)
    for nm, c in need:
        has = d[c].notna().all(axis=1); ask = d[c].notna().groupby(d[cell]).transform("any").all(axis=1); out = ok & ~has
        R.append(dict(study=study, outcome=outcome, step=nm, remaining=int((ok & has).sum()), dropped=int(out.sum()), not_asked=int((out & ~ask).sum()), no_answer=int((out & ask).sum()))); ok &= has
    return R, ok
def ipw(d, inc, levels, least=15):
    """One over the share of firms included among similar firms: finest cell with enough firms."""
    p = pd.Series(np.nan, d.index)
    for l in levels: k = d[l[0]].astype(str).str.cat([d[c].astype(str) for c in l[1:]], sep="|") if len(l) > 1 else d[l[0]].astype(str); g = inc.groupby(k); p = p.where(p.notna(), g.transform("mean").where((g.transform("size") >= least) & (g.transform("mean") > 0)))
    w = (1 / p).where(inc); return w.clip(upper=w.quantile(.99))
SIZE = lambda s: pd.cut(s, [0, 19, 99, np.inf], labels=["<20", "20-99", "100+"]).astype(str)
def part_m():
    T, B, G, E = [], [], [], []
    f = ROOT / "data/wbes_model.parquet"
    if not f.exists(): print("Study 1 skipped: data/wbes_model.parquet not found (run scripts 02-04 first)")
    else:
        d = pd.read_parquet(f); d["survey"] = d.country.astype(str); d["sec"] = d.stra_sector.astype(str); d["ln_age"] = np.log1p(d.age.clip(upper=d.age.quantile(.99))); d["szc"] = SIZE(d.l1); d["sc"] = d.survey + "|" + d.sec
        V = []
        for v in ["sales_growth", "emp_growth", "b8", "l10", "h1", "h5", "h8", "fi_share", "k3f_share", "e6", "export_share", "c22b", "c22a", "ln_size", "age", "b2b", "SCI_internal", "SCI_supplier", "SCI_customer", "SCI_digital"]:
            m = d[v].isna(); ask = d[v].notna().groupby(d.sc).transform("any"); V.append(dict(variable=v, missing=m.mean(), not_asked=(m & ~ask).mean(), no_answer=(m & ask).mean()))
        save(pd.DataFrame(V), "s20_missing_study1.csv", "M1 Study 1: share of establishments without a value")
        yr = d.groupby(["year", "region"]).agg(establishments=("survey", "size"), surveys=("survey", "nunique")).reset_index(); yr.to_csv(OUT / "s20_study1_by_year.csv", index=False)
        ext = ["SCI_supplier", "SCI_customer", "SCI_digital"]
        for e in ext: d["Ix" + e] = d.SCI_internal * d[e]
        for y in ("sales_growth", "emp_growth"):
            r, inc = steps(d, [("growth", [y]), ("internal capability", ["SCI_internal"]), ("upstream linkage", ["SCI_supplier"]), ("export linkage", ["SCI_customer"]), ("digital adoption", ["SCI_digital"]), ("controls and weight", ["ln_size", "ln_age", "b2b", "stra_sector", "wt"])], "sc", "Study 1", y); T += r
            B += [dict(study="Study 1", outcome=y, **x) for x in smd(d, inc, ["ln_size", "age", "b2b", "b8", "l10", "exporter", "fi_share", "emp_growth", "sales_growth"])]
            for k in ("region", "szc", "sec"): t = inc.groupby(d[k].astype(str)).agg(["mean", "size"]).reset_index(); t.columns = ["group", "included", "n"]; G += [dict(study="Study 1", outcome=y, by=k, **x) for x in t[t.n >= 500].to_dict("records")]
            t = inc.groupby(d.economy).mean(); G += [dict(study="Study 1", outcome=y, by="economy, quantile", group=f"{q:.2f}", included=t.quantile(q), n=len(t)) for q in (0, .1, .25, .5, .75, .9, 1)] + [dict(study="Study 1", outcome=y, by="economy", group="none included", included=float((t == 0).mean()), n=len(t))]
            d["iw"] = ipw(d, inc, [["survey", "sec", "szc"], ["survey", "szc"], ["survey"]]) * d.wt; X = ["SCI_internal", *ext, *["Ix" + e for e in ext], "ln_size", "ln_age", "b2b"]; u = d[inc & (d.wt > 0)]
            for nm, w in (("as reported", "wt"), ("weighted for inclusion", "iw")):
                W = u[w].to_numpy(float); Z = u[[y, *X]].to_numpy(float).copy(); C = [np.unique(u[k], return_inverse=True)[1] for k in ("survey", "sec")]; S_ = [np.bincount(c, W) for c in C]
                for _ in range(500):
                    m = 0.
                    for c, n in zip(C, S_):
                        for j in range(Z.shape[1]): a = np.bincount(c, W * Z[:, j], len(n)) / n; Z[:, j] -= a[c]; m = max(m, np.abs(a).max())
                    if m < 1e-9: break
                A = np.linalg.pinv(Z[:, 1:].T @ (Z[:, 1:] * W[:, None])); b = A @ (Z[:, 1:].T @ (W * Z[:, 0])); e = Z[:, 0] - Z[:, 1:] @ b; S = pd.DataFrame((Z[:, 1:] * (W * e)[:, None]) @ A).groupby(u.survey.to_numpy()).sum().to_numpy(); s = np.sqrt((S**2).sum(0) * len(S) / (len(S) - 1))
                for t in ["SCI_internal", "IxSCI_supplier", "IxSCI_customer"]: j = X.index(t); E.append(dict(study="Study 1", outcome=y, model=nm, term=t, b=b[j], se=s[j], lo=b[j]-1.96*s[j], hi=b[j]+1.96*s[j], n=len(u)))
    ns = india(); P, fit, MAIN, IX, CTL = (ns[k] for k in ("P", "fit", "MAIN", "IX", "CTL")); P = P[P.back == 1].copy(); P["szc"], P["sc"] = SIZE(P.l1), P.period.astype(str) + "|" + P.sector.astype(str); P["pd"] = P.period.astype(str)
    for o in ("emp", "sal"):
        y = "sg_" + o; r, inc = steps(P, [("growth", [y]), ("internal capability", ["CAP"]), ("upstream linkage", ["UP"]), ("export linkage", ["EXP"]), ("website", ["WEB"]), ("controls", CTL[o] + ["state", "sector"])], "sc", "Study 2", o); T += r
        B += [dict(study="Study 2", outcome=o, **x) for x in smd(P, inc, ["lemp", "lage", "fown", "b8", "l10", "exporter", "g_emp", "g_sal"])]
        P["iw"] = ipw(P, inc, [["pd", "sector", "szc"], ["pd", "szc"], ["pd"]]); X = MAIN + IX + CTL[o]
        for nm, w in (("as reported", None), ("weighted for inclusion", "iw")):
            m = fit(P, y, X, w=w)
            for t in ("CAP", "CAPxUP", "CAPxEXP"): j = X.index(t); E.append(dict(study="Study 2", outcome=o, model=nm, term=t, b=m["b"][j], se=m["se"][j], lo=m["b"][j]-1.96*m["se"][j], hi=m["b"][j]+1.96*m["se"][j], n=m["n"]))
    P = study3(); P["szc"] = SIZE(P.l1); P["cell0"] = P.per + "|" + P.a4a.fillna(-1).round().astype(int).astype(str); P["sec0"] = P.a4a.fillna(-1).round().astype(int).astype(str)
    for l in ("UP", "DOWN"):
        for o in ("g_emp", "g_sal"):
            r, inc = steps(P, [("growth", [o]), ("internal capability", ["CAP"]), ("linkage", [l]), ("controls", s3.CTL[o])], "cell0", "Study 3", o + " " + l); T += r
            B += [dict(study="Study 3", outcome=o + " " + l, **x) for x in smd(P, inc, ["lemp", "lage", "fown", "b8", "l10", "exporter", "emp", "gap"])]
            P["iw"] = ipw(P, inc, [["per", "sec0", "szc"], ["per", "szc"], ["per"]]); X = ["CAP", l, "Cx" + l] + s3.CTL[o]; z = [0] * (len(X) - 3)
            for nm, w in (("as reported", None), ("weighted for inclusion", "iw")):
                for t, x in zip(("CAP", "Cx" + l), fit_eco(P, o, X, [[1, 0, 0] + z, [0, 0, 1] + z], w=w)): E.append(dict(study="Study 3", outcome=o, model=nm, term=t + ("" if t != "CAP" else f" (with {l})"), b=x["b"], se=x["se"], lo=x["lo"], hi=x["hi"], n=x["n"]))
    for (v, nm) in s3.ENTRY.items():
        q = P[P[v] == 0]; T += steps(q, [("linkage at next interview", [v + "_n"]), ("internal capability", ["CAP"]), ("controls", s3.BASE)], "cell0", "Study 3", nm)[0]
    save(pd.DataFrame(T), "s20_exclusions.csv", "M2 sequential exclusions"); save(pd.DataFrame(B), "s20_included_excluded.csv", "M3 included and excluded firms (SMD: standardised mean difference)")
    G = pd.DataFrame(G); G.to_csv(OUT / "s20_inclusion_by_group.csv", index=False)
    if len(G): show(G, "M4 Study 1: share of establishments included, by group")
    save(pd.DataFrame(E), "s20_weighted_estimates.csv", "M5 estimates weighted for inclusion in the analysis")

if __name__ == "__main__":
    k = [a.upper() for a in sys.argv[1:]] or list("UQCFM")
    for a, f in (("U", part_u), ("Q", part_q), ("C", part_c), ("F", part_f), ("M", part_m)):
        if a in k:
            try: f()
            except Exception as e:
                import traceback; print(f"\n!! part {a} stopped: {e}"); traceback.print_exc(file=sys.stdout)
    print("\nSaved to", OUT)
