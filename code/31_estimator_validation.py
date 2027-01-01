"""Does the gateway error estimator recover a known rate? (exploratory; added after the Study 3 results were known)
Simulates economies with known true effects, the sampling errors observed in Study 3, and the estimator of script 25.
Reports bias, root mean squared error and coverage of the 95% bootstrap interval. Reads aggregate results only.
Usage (from the repository root): python code/31_estimator_validation.py [runs] [bootstraps]"""
import importlib.util, sys
from math import sqrt
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "study3"
sp = importlib.util.spec_from_file_location("s3", ROOT / "code" / "25_study3_analysis.py"); s3 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s3)
RUNS, BOOT = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((1, 400), (2, 300)))
E = pd.read_csv(OUT / "s_by_economy.csv"); pick = lambda t, k: E[(E.test == t) & (E.term == k)][["eco", "b", "se"]]
J = pick("joint adoption DOWN", "CAP").merge(pick("growth g_emp DOWN", "CxDOWN"), on="eco", suffixes=("_a", "_p"))
SA, SP = J.se_a.to_numpy(), J.se_p.to_numpy(); U = np.linspace(1e-4, 1 - 1e-4, 801); GZ = np.sort(np.random.default_rng(0).standard_normal(200001))[(U * 200000).astype(int)]
def rate(ma, ta, mp, tp, r, d=.05):
    """P(pay-off <= d | joint adoption > d) for bivariate normal true effects."""
    x = ma + ta * GZ; up = x > d
    if up.mean() < .0025: return np.nan
    s = max(tp * sqrt(1 - r * r), 1e-9); return float(s3.Phi((d - mp - r * tp * GZ[up]) / s).mean())
def est(a, p, sa, sp_):
    va, vp = sa**2, sp_**2; ta, tp = s3.tau2(a, va), s3.tau2(p, vp); wa, wp = 1/(va+ta), 1/(vp+tp); ma, mp = (wa*a).sum()/wa.sum(), (wp*p).sum()/wp.sum()
    w = np.sqrt(wa*wp); c = (w*(a-ma)*(p-mp)).sum()/w.sum(); r = float(np.clip(c/sqrt(ta*tp), -.95, .95)) if ta*tp > 0 else 0.
    return rate(ma, sqrt(ta), mp, sqrt(tp), r)
BASE = dict(k=115, scale=1., ma=.097, ta=.075, mp=.014, tp=.035, r=0., tail="normal")
def one(a):
    seed, s = a; g = np.random.default_rng(seed); i = g.integers(0, len(SA), s["k"]); sa, sp_ = SA[i]*s["scale"], SP[i]*s["scale"]
    z1, z2 = g.standard_normal((2, s["k"]))
    if s["tail"] == "skewed": z2 = (g.exponential(size=s["k"]) - 1)                          # a few economies with large pay-offs
    if s["tail"] == "heavy": z2 = g.standard_t(4, s["k"]) / sqrt(2)
    x = s["ma"] + s["ta"]*z1; y = s["mp"] + s["tp"]*(s["r"]*z1 + sqrt(1 - s["r"]**2)*z2)
    b, p = x + sa*g.standard_normal(s["k"]), y + sp_*g.standard_normal(s["k"]); e = est(b, p, sa, sp_); B = []
    for _ in range(BOOT): q = g.integers(0, s["k"], s["k"]); B.append(est(b[q], p[q], sa[q], sp_[q]))
    return e, *np.nanquantile(B, [.025, .975])
def truth(s):
    if s["tail"] == "normal": return rate(s["ma"], s["ta"], s["mp"], s["tp"], s["r"])
    g = np.random.default_rng(5); z = g.exponential(size=2_000_000) - 1 if s["tail"] == "skewed" else g.standard_t(4, 2_000_000)/sqrt(2); return float((s["mp"] + s["tp"]*z <= .05).mean())
S = [("heterogeneity", dict(tp=t)) for t in (.015, .025, .035, .05, .07, .10)] + [("mean pay-off", dict(mp=m)) for m in (-.02, .03, .05, .07)] + \
    [("economies", dict(k=k)) for k in (40, 80, 160, 300)] + [("sample size", dict(scale=c)) for c in (2**.5, .5**.5, .5, .25)] + \
    [("correlation", dict(r=r)) for r in (-.6, .6)] + [("shape", dict(tail=t)) for t in ("skewed", "heavy")]
if __name__ == "__main__":
    F = OUT / "s15_validation.csv"; R = pd.read_csv(F).to_dict("records") if F.exists() else []      # continues if it was interrupted
    with Pool() as pool:
        for n, (v, c) in enumerate(S):
            if n < len(R): continue
            s = {**BASE, **c}; t = truth(s); X = np.array(pool.map(one, [(1000*n + i, s) for i in range(RUNS)], chunksize=10)); e = X[:, 0]
            R.append(dict(varied=v, **s, true=t, mean=np.nanmean(e), bias=np.nanmean(e) - t, rmse=sqrt(np.nanmean((e-t)**2)), q25=np.nanquantile(e, .25), q75=np.nanquantile(e, .75), coverage=((X[:, 1] <= t + 1e-9) & (t - 1e-9 <= X[:, 2])).mean(), width=np.nanmean(X[:, 2] - X[:, 1]), runs=RUNS)); pd.DataFrame(R).to_csv(F, index=False); print(n + 1, "of", len(S), flush=True)
    R = pd.DataFrame(R); print(R.round(3).to_string(index=False))
