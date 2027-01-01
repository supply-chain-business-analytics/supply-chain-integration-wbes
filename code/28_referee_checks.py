"""Exploratory checks added AFTER the Study 3 results were known (not in STUDY3_PLAN.md).
  A  gateway error rate under other thresholds        (aggregate results only)
  B  entry and pay-off estimated jointly, Study 3     (panel files)
  C  why survey weights change one Study 2 estimate   (India panel file)
Usage (from the repository root): python code/28_referee_checks.py [A] [B] [C]      default: all
Writes aggregate results only."""
import contextlib, importlib.util, io, os, sys, tempfile, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "study3"; OUT.mkdir(parents=True, exist_ok=True)
sp = importlib.util.spec_from_file_location("s3", ROOT / "code" / "25_study3_analysis.py"); s3 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s3)
INDIA = ROOT / "data/assets-download/WBES-Panel_India2025_Data/India_2014_2022_2025.dta"
show, p2 = s3.show, s3.p2

def part_a():
    E = pd.read_csv(OUT / "s_by_economy.csv"); g = lambda t, k: E[(E.test == t) & (E.term == k)][["eco","b","se","n"]]; R = []
    for l in ("DOWN", "UP"):
        for o in ("emp", "sal"):
            A, P = g("joint adoption " + l, "CAP"), g(f"growth g_{o} {l}", "Cx" + l)
            for da in (.03, .05, .08):
                for dp in (.03, .05, .08): s3.D_ADOPT, s3.D_PAY = da, dp; R.append(dict(link=l, outcome=o, d_adopt=da, d_pay=dp, **s3.gateway_error(A, P)))
    s3.D_ADOPT = s3.D_PAY = .05; R = pd.DataFrame(R); R.to_csv(OUT / "s10_thresholds.csv", index=False); show(R[R.d_adopt == .05], "A GATEWAY ERROR by pay-off threshold (joint adoption > 0.05)")

# ------------------------------------------------------------------ B joint model
def influence(d, y, X, w, eco):
    """Estimate of one coefficient in one economy, with each firm's influence on it."""
    u, yy, XX = s3.prep(d[d.eco == eco], y, X)
    if len(u) < s3.MIN_ECO or len(u) - u.cell.nunique() - len(X) < 20 or yy.std() < 1e-9: return None
    keep = XX.std(0) > 1e-9
    if not keep[X.index(w)]: return None
    XX = XX[:, keep]; j = [x for x, k in zip(X, keep) if k].index(w); A = np.linalg.pinv(XX.T @ XX); b = A @ (XX.T @ yy); e = yy - XX @ b
    S = pd.Series(e * (XX @ A[:, j]), index=u.id.to_numpy()).groupby(level=0).sum(); G, n = len(S), len(u)
    return b[j], S * np.sqrt(G / (G - 1) * (n - 1) / (n - XX.shape[1] - u.cell.nunique())), n

def em(Y, V, it=1500):
    """ML for Y_e ~ N(mu, T + V_e)."""
    mu = Y.mean(0); T = np.cov(Y.T) * .5 + 1e-6 * np.eye(Y.shape[1])
    for _ in range(it):
        W = np.linalg.inv(T + V); mu = np.linalg.solve(W.sum(0), np.einsum("eij,ej->i", W, Y)); r = Y - mu
        M = np.einsum("ij,ejk,ek->ei", T, W, r); C = T - T @ W @ T; T2 = (M[:, :, None] * M[:, None, :] + C).mean(0)
        if np.abs(T2 - T).max() < 1e-9: T = T2; break
        T = T2
    return mu, T, np.linalg.inv(np.linalg.inv(T + V).sum(0))

def part_b():
    P = s3.pairs(s3.load()[0]); R, Q = [], []
    for l, v, nm in (("DOWN", "exporter", "exporting"), ("UP", "licence", "foreign licence")):
        for o in ("g_emp", "g_sal"):
            X = ["CAP", l, "Cx" + l] + s3.CTL[o]; eqs = [(P, l, ["CAP"] + s3.BASE, "CAP"), (P[P[v] == 0], v + "_n", ["CAP"] + s3.BASE, "CAP"), (P, o, X, "Cx" + l)]
            Y, V, N = [], [], []
            for e in P.eco.unique():
                f = [influence(d, y, x, w, e) for d, y, x, w in eqs]
                if any(x is None for x in f): continue
                S = pd.concat([x[1] for x in f], axis=1).fillna(0).to_numpy(); Y.append([x[0] for x in f]); V.append(S.T @ S); N.append(f[1][2])
            Y, V, N = np.array(Y), np.array(V), np.array(N, float)
            sm = np.sqrt((V[:, 1, 1] * N).mean() / N); k = sm / np.sqrt(V[:, 1, 1]); V[:, 1, :] *= k[:, None]; V[:, :, 1] *= k[:, None]     # rare events: as in script 25
            sc = V / np.sqrt(np.einsum("eii->ei", V)[:, :, None] * np.einsum("eii->ei", V)[:, None, :]); mu, T, C = em(Y, V); rng = np.random.default_rng(1); B = []
            def stats(mu, T):
                c = T / np.sqrt(np.outer(np.diag(T), np.diag(T))); z = np.linalg.pinv(T[1:, 1:]) @ T[1:, 0]; return [*mu, c[1, 2], c[0, 1], c[0, 2], *(z * np.sqrt(np.diag(T)[1:] / T[0, 0]))]
            for _ in range(400): i = rng.integers(0, len(Y), len(Y)); m, t, _c = em(Y[i], V[i], 400); B.append(stats(m, t))
            lo, hi = np.nanquantile(B, [.025, .975], axis=0); se = np.sqrt(np.diag(C)); pe, pp = float(1 - s3.Phi(mu[1] / se[1])), float(s3.Phi((mu[2] - s3.D_PAY) / se[2]))
            for n_, a, b, c in zip(["joint adoption, mean", "entry, mean", "pay-off interaction, mean", "correlation across economies: entry and pay-off", "correlation: joint adoption and entry", "correlation: joint adoption and pay-off", "standardised weight of entry in joint adoption", "standardised weight of pay-off in joint adoption"], stats(mu, T), lo, hi):
                R.append(dict(link=nm, outcome=o, quantity=n_, est=a, lo=b, hi=c))
            Q.append(dict(link=nm, outcome=o, economies=len(Y), corr_of_means=C[1, 2] / (se[1] * se[2]), sampling_corr_entry_payoff=sc[:, 1, 2].mean(), p_entry_positive=pe, p_payoff_below_005=pp, p_both=max(pe, pp), sd_adopt=T[0, 0]**.5, sd_entry=T[1, 1]**.5, sd_payoff=T[2, 2]**.5))
    R, Q = pd.DataFrame(R), pd.DataFrame(Q); R.to_csv(OUT / "s11_joint.csv", index=False); Q.to_csv(OUT / "s11_joint_tests.csv", index=False)
    show(R, "B JOINT MODEL three equations, one covariance matrix"); show(Q, "B joint test: entry > 0 AND pay-off < 0.05")
    # firms without the linkage at the start: forming it and growing, as one system
    F = []
    for v, nm in s3.ENTRY.items():
        for o in ("g_emp", "g_sal"):
            d = P[(P[v] == 0) & P[v + "_n"].notna()].copy(); d["new"] = d[v + "_n"] - d.groupby("per")[v + "_n"].transform("mean"); d["Cxnew"] = d.CAP * d.new; ctl = s3.CTL[o]
            d = d.dropna(subset=["CAP", o, *ctl]); u, yy, XX = s3.prep(d.assign(y1=d[v + "_n"]), o, ["CAP", "new", "Cxnew", *ctl, "y1"]); X1, X2, y1 = XX[:, [0, *range(3, 3 + len(ctl))]], XX[:, :-1], XX[:, -1]
            def one(y, X): A = np.linalg.pinv(X.T @ X); b = A @ (X.T @ y); e = y - X @ b; S = pd.DataFrame((X * e[:, None]) @ A).groupby(u.eco.to_numpy()).sum().to_numpy(); return b, e, S * np.sqrt(len(S) / (len(S) - 1))
            b1, e1, S1 = one(y1, X1); b2, e2, S2 = one(yy, X2); e0 = one(yy, X1)[1]; s1, sn, sx = (S1[:, 0]**2).sum()**.5, (S2[:, 1]**2).sum()**.5, (S2[:, 2]**2).sum()**.5
            F.append(dict(link=nm, outcome=o, n=len(u), entry=b1[0], se_entry=s1, growth_of_new=b2[1], se_new=sn, cap_x_new=b2[2], se_cap_x_new=sx, p_cap_x_new=p2(b2[2] / sx), corr_estimates=(S1[:, 0] * S2[:, 2]).sum() / (s1 * sx), corr_errors=np.corrcoef(e1, e0)[0, 1]))
    F = pd.DataFrame(F); F.to_csv(OUT / "s12_formation_growth.csv", index=False); show(F, "B2 FORMATION AND GROWTH as one system (firms without the linkage at the start)")

# ------------------------------------------------------------------ C weights
def part_c():
    src = (ROOT / "code/19_panel_analysis.py").read_text(encoding="utf-8")
    def sub(s, a, c): assert s.count(a) == 1, a[:40]; return s.replace(a, c)
    src = sub(src, '"_2022_2025_r2"]\nmiss', '"_2022_2025_r2","_2014_h3","_2014_h4a","_2014_h4b"]\nmiss'); line = 'for c in ["b8","l10","h1","h5","e6","c22b"]: d[c] = yn(d[c])'
    src = sub(src, line, line + '\nd["h5"] = d["h5"].where(d.year != 2014, pd.concat([yn(d[c]) for c in ("_2014_h3","_2014_h4a","_2014_h4b")], axis=1).max(axis=1))')
    ns = {"__name__": "v"}; argv = sys.argv; sys.argv = ["19", str(INDIA), tempfile.mkdtemp()]
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, "19", "exec"), ns)
    sys.argv = argv; P, fit, MAIN, IX, CTL = (ns[k] for k in ("P", "fit", "MAIN", "IX", "CTL")); P = P[P.wmedian > 0].copy(); X0 = MAIN + IX; W = []
    P["size"] = pd.cut(P.l1, [0, 19, 99, np.inf], labels=["under 20 workers", "20-99", "100 or more"]); P["wq"] = P.groupby("period").wmedian.transform(lambda s: pd.qcut(s.rank(method="first"), 4, labels=False) + 1)
    u = P.dropna(subset=X0 + ["lemp", "lage", "fown", "sg_emp"]); D = []
    for a, q in [("all", u), *[(f"period {k}", q) for k, q in u.groupby("period")]]:
        w = q.wmedian.sort_values(ascending=False); D.append(dict(group=a, firms=len(q), effective_n=w.sum()**2 / (w**2).sum(), top1pct_share=w.iloc[:max(len(w)//100, 1)].sum() / w.sum(), top5pct_share=w.iloc[:len(w)//20].sum() / w.sum(), weight_cv=w.std() / w.mean()))
    D = pd.DataFrame(D); show(D, "C1 STUDY 2 how concentrated the survey weights are"); D.to_csv(OUT / "s13_weight_concentration.csv", index=False)
    S = u.groupby("size", observed=True).agg(firms=("wmedian", "size"), weight=("wmedian", "sum"), certified=("b8", "mean"), exporter=("exporter", "mean")); S["share_firms"] = S.firms / S.firms.sum(); S["share_weight"] = S.weight / S.weight.sum(); show(S.drop(columns="weight").reset_index(), "C2 who the weights represent")
    for o in ("emp", "sal"):
        X = X0 + CTL[o]; y = "sg_" + o; m0, m1 = fit(P, y, X), fit(P, y, X, w="wmedian")
        def add(nm, m, df=P):
            for t in ("CAP", "CAPxUP", "CAPxEXP"): j = X.index(t); W.append(dict(outcome=o, model=nm, term=t, b=m["b"][j], se=m["se"][j], lo=m["b"][j] - 1.96 * m["se"][j], hi=m["b"][j] + 1.96 * m["se"][j], p=p2(m["b"][j] / m["se"][j]), n=m["n"]))
        add("unweighted", m0); add("weighted", m1)
        for t in ("CAP", "CAPxUP", "CAPxEXP"):
            j = X.index(t); d = m1["IF"][j].sub(m0["IF"][j], fill_value=0); s = float((d**2).sum()**.5); b = m1["b"][j] - m0["b"][j]; W.append(dict(outcome=o, model="weighted minus unweighted", term=t, b=b, se=s, lo=b - 1.96 * s, hi=b + 1.96 * s, p=p2(b / s), n=m0["n"]))
        for c in (.99, .95, .90): P["wt"] = P.groupby("period").wmedian.transform(lambda s: s.clip(upper=s.quantile(c))); add(f"weights capped at {int(c*100)}th percentile", fit(P, y, X, w="wt"))
        for g, q in P.groupby("size", observed=True): add(f"unweighted, {g}", fit(q, y, X))
        for g, q in P.groupby("wq"): add(f"unweighted, weight quarter {int(g)}", fit(q, y, X))
        for g, q in P.groupby("period"): add(f"weighted, from {g}", fit(q, y, X, w="wmedian"))
    W = pd.DataFrame(W); W.to_csv(OUT / "s13_weights.csv", index=False); show(W[W.term != "CAPxEXP"], "C3 STUDY 2 estimates with and without weights")

if __name__ == "__main__":
    k = [a.upper() for a in sys.argv[1:]] or ["A", "B", "C"]
    for a, f in (("A", part_a), ("B", part_b), ("C", part_c)):
        if a in k: f()
    print("\nSaved to", OUT)
