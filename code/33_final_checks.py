"""Exploratory checks added AFTER the Study 3 results were known (not in STUDY3_PLAN.md).
  S  simulation in which firms choose linkages by their own return (no survey data needed)
  W  Study 3 with the survey design weights
  N  Study 3 with nonlinear moderation: number of practices, and curvature
Usage (from the repository root): python code/33_final_checks.py [S] [W] [N]      default: all
Writes aggregate results only."""
import importlib.util, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "study3"; OUT.mkdir(parents=True, exist_ok=True)
sp = importlib.util.spec_from_file_location("s3", ROOT / "code" / "25_study3_analysis.py"); s3 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s3)
s3.ITEMS = s3.ITEMS + ["wmedian"]; CACHE = {}
def save(t, f, title): t.to_csv(OUT / f, index=False); print("\n== " + title); print(t.round(4).to_string(index=False), flush=True)
def data():
    if "P" not in CACHE:
        d = s3.load()[0]; d["wmedian"] = d.wmedian.where(d.wmedian > 0); d["np"] = (d.b8 + d.l10)
        P = s3.pairs(d); P["w"] = P.wmedian / P.groupby("per").wmedian.transform("mean"); P["one"], P["two"] = (P.np >= 1).astype(float).where(P.np.notna()), (P.np == 2).astype(float).where(P.np.notna()); CACHE["P"] = P
    return CACHE["P"].copy()

# ------------------------------------------------------------------ S firms that choose by their own return
def part_s(reps=1000, n=300):
    """l = 1 if theta*(own gain from the linkage) + sel*c + noise exceeds a cut that 30% of firms pass."""
    rng = np.random.default_rng(11); R = []; b0, hs = .10, .30; z = lambda x: (x - x.mean()) / x.std()
    for th, tn in ((0, "none"), (1, "moderate"), (4, "strong")):
        for nm, sel, pay in (("neither", 0, 0), ("entry only", .3, 0), ("pay-off only", 0, .44), ("both", .3, .44)):
            H = []
            for _ in range(reps):
                c = rng.standard_normal(n); c = z((c > .5) * 1. + (c > 1.3)); h = hs * rng.standard_normal(n); gain = b0 + pay * c + h
                v = th * gain + sel * c + rng.standard_normal(n); l = (v > np.quantile(v, .7)) * 1.; y = .05 * c + l * gain + rng.standard_normal(n); s = z(l)
                bj, sj = s3.ols(s, np.column_stack([np.ones(n), c]), np.arange(n), 0); bg, sg = s3.ols(y, np.column_stack([np.ones(n), c, s, c * s]), np.arange(n), 0)
                H.append([bj[1] / sj[1] > 1.96, bg[3] / sg[3] > 1.96, bg[3], np.corrcoef(v, gain)[0, 1]])
            H = np.array(H); R.append(dict(choice_by_return=tn, capability=nm, pay_off=pay > 0, joint_adoption=H[:, 0].mean(), later_growth=H[:, 1].mean(), interaction=H[:, 2].mean(), corr_choice_return=H[:, 3].mean(), runs=reps))
    save(pd.DataFrame(R), "s22_selection_simulation.csv", "S share of runs reporting complementarity when firms choose by their own return")

# ------------------------------------------------------------------ estimates by economy, with and without weights
def eco_fit(d, y, X, L, weights):
    """For each set of weights: combinations L of the coefficients by economy; last set of columns is set 2 minus set 1."""
    cols = list(dict.fromkeys([y, "eco", "id", "per", "cell", *X, *[w for w in weights if w]])); u = d[cols].replace([np.inf, -np.inf], np.nan).dropna()
    u["cell"] = np.where(u.groupby("cell")[y].transform("size") >= 2, u.cell, u.per + "|other"); u = u[u.groupby("cell")[y].transform("size") >= 2]; L = np.atleast_2d(np.array(L, float)); O = []
    M = []
    for w in weights:
        W = u[w].to_numpy() if w else np.ones(len(u)); V = u[[y, *X]]; tot = pd.Series(W, u.index).groupby(u.cell).transform("sum"); D = V - V.mul(W, axis=0).groupby(u.cell).transform("sum").div(tot, axis=0); M.append((W, D[y].to_numpy(), D[X].to_numpy()))
    for e, i in u.groupby("eco").indices.items():
        k = u.cell.iloc[i].nunique(); n = len(i); B, F = [], []
        if n < s3.MIN_ECO or n - k - len(X) < 20: continue
        ok = True
        for W, yy, XX in M:
            Xi, wi = XX[i], W[i]; keep = Xi.std(0) > 1e-9
            if not keep[np.abs(L).sum(0) > 0].all() or yy[i].std() < 1e-9: ok = False; break
            Xk = Xi[:, keep]; A = np.linalg.pinv(Xk.T @ (Xk * wi[:, None])); b = A @ (Xk.T @ (wi * yy[i])); r = yy[i] - Xk @ b; B.append(L[:, keep] @ b); F.append(((Xk * (wi * r)[:, None]) @ A) @ L[:, keep].T)
        if not ok: continue
        if len(B) == 2: B.append(B[1] - B[0]); F.append(F[1] - F[0])
        for j, (b, f) in enumerate(zip(B, F)):
            S = pd.DataFrame(f).groupby(u.id.iloc[i].to_numpy()).sum().to_numpy(); G = len(S); se = np.sqrt((S**2).sum(0) * G / max(G - 1, 1) * (n - 1) / max(n - len(X) - k, 1)); w = M[min(j, len(M) - 1)][0][i]
            for q in range(len(L)):
                if se[q] > 0: O.append((e, j, q, b[q], se[q], n, w.sum()**2 / (w**2).sum()))
    return pd.DataFrame(O, columns=["eco", "set", "q", "b", "se", "n", "neff"])
def rare(T):
    """Yes/no outcomes: errors by (effective) sample size, as in script 25."""
    T = T.copy(); N = T.neff.where(T.set > 0, T.n); v = (T.se**2 * N).groupby([T.set, T.q]).transform("mean"); T["se"] = np.sqrt(v / N); return T

# ------------------------------------------------------------------ W survey design weights
def part_w():
    P = data(); has = P.w.notna(); u = P[has]; sz = pd.cut(u.l1, [0, 19, 99, np.inf], labels=["<20", "20-99", "100+"]); neff = lambda w: w.sum()**2 / (w**2).sum()
    save(pd.DataFrame([dict(firm_periods=len(P), with_weight=int(has.sum()), economies=P.eco.nunique(), economies_with_weight=u.eco.nunique(), effective_n=u.groupby("per").w.apply(neff).sum(), **{f"share_firms_{k}": (sz == k).mean() for k in ("<20", "20-99", "100+")}, **{f"share_weight_{k}": u.w[sz == k].sum() / u.w.sum() for k in ("<20", "20-99", "100+")})]), "s23_weights.csv", "W1 Study 3 survey weights")
    R, KEEP = [], {}; names = ("unweighted", "survey weights", "difference")
    def add(nm, T):
        for j in (0, 1, 2):
            t = T[T.set == j]; R.append(dict(test=nm, model=names[j], **s3.remeta(t.b, t.se), n=int(t.n.sum())))
    for l in ("UP", "DOWN"):
        for o in ("g_emp", "g_sal"): X = ["CAP", l, "Cx" + l] + s3.CTL[o]; T = eco_fit(u, o, X, [[0, 0, 1] + [0] * (len(X) - 3)], (None, "w")); KEEP[l, o] = T; add(f"pay-off {l} {o}", T)
    for v, nm in s3.ENTRY.items(): X = ["CAP"] + s3.BASE; add(nm, rare(eco_fit(u[u[v] == 0], v + "_n", X, [[1] + [0] * (len(X) - 1)], (None, "w"))))
    for l in ("UP", "DOWN"): X = ["CAP"] + s3.BASE; KEEP[l, "joint"] = eco_fit(u, l, X, [[1] + [0] * (len(X) - 1)], (None, "w")); add("joint adoption " + l, KEEP[l, "joint"])
    R = pd.DataFrame(R); R["p_equiv_05"] = [float(max(s3.Phi((b - .05) / s), 1 - s3.Phi((b + .05) / s))) for b, s in zip(R.b, R.se)]; save(R, "s23_weighted.csv", "W2 Study 3 with survey weights, same firms")
    G = []
    for l in ("DOWN", "UP"):
        for o in ("g_emp", "g_sal"):
            for j in (0, 1): f = lambda T: T[T.set == j][["eco", "b", "se", "n"]]; G.append(dict(link=l, outcome=o, model=names[j], **s3.gateway_error(f(KEEP[l, "joint"]), f(KEEP[l, o]))))
    save(pd.DataFrame(G), "s23_weighted_error.csv", "W3 gateway error rate with survey weights")

# ------------------------------------------------------------------ N nonlinear moderation
def part_n():
    P = data(); R = []
    for l in ("UP", "DOWN"):
        P["o1"], P["o2"] = P.one * P[l], P.two * P[l]; P["C2"], P["L2"], P["C2L"] = P.CAP**2, P[l]**2, P.CAP**2 * P[l]
        for o in ("g_emp", "g_sal"):
            X = [l, "one", "two", "o1", "o2"] + s3.CTL[o]; z = [0] * (len(X) - 5)          # one = at least one practice, two = both
            T = eco_fit(P, o, X, [[1,0,0,0,0]+z, [1,0,0,1,0]+z, [1,0,0,1,1]+z, [0,0,0,1,0]+z, [0,0,0,0,1]+z, [0,0,0,-1,1]+z], (None,))
            for q, nm in enumerate(["linkage slope, no practice", "linkage slope, one practice", "linkage slope, both practices", "first practice adds", "second practice adds", "second minus first"]): t = T[T.q == q]; R.append(dict(link=l, outcome=o, quantity=nm, **s3.remeta(t.b, t.se), n=int(t.n.sum())))
            sq = ["C2"] + (["L2"] if l == "UP" else []); X = ["CAP", l, "Cx" + l, *sq] + s3.CTL[o]; T = eco_fit(P, o, X, [[0, 0, 1] + [0] * (len(X) - 3)], (None,)); R.append(dict(link=l, outcome=o, quantity="interaction, with squared terms", **s3.remeta(T.b, T.se), n=int(T.n.sum())))
            X = ["CAP", l, "Cx" + l, "C2", "C2L"] + s3.CTL[o]; T = eco_fit(P, o, X, [[0, 0, 0, 0, 1] + [0] * (len(X) - 5)], (None,)); R.append(dict(link=l, outcome=o, quantity="capability squared x linkage", **s3.remeta(T.b, T.se), n=int(T.n.sum())))
    save(pd.DataFrame(R), "s24_nonlinear.csv", "N Study 3: is the moderation nonlinear? (SD of growth)")

if __name__ == "__main__":
    k = [a.upper() for a in sys.argv[1:]] or list("SWN")
    for a, f in (("S", part_s), ("W", part_w), ("N", part_n)):
        if a in k:
            try: f()
            except Exception as e: import traceback; print(f"\n!! part {a} stopped: {e}"); traceback.print_exc(file=sys.stdout)
    print("\nSaved to", OUT)
