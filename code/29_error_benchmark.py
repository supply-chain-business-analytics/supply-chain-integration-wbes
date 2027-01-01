"""Benchmark for the gateway error rate (exploratory; added after the Study 3 results were known, not in STUDY3_PLAN.md).
The rate is P(no sizeable pay-off | joint adoption). Its benchmark is P(no sizeable pay-off) over ALL economies:
if the two are equal, observing joint adoption says nothing about the pay-off. Same model and draws as script 25.
Reads aggregate results only. Usage (from the repository root): python code/29_error_benchmark.py"""
from math import sqrt
from pathlib import Path
import importlib.util
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "study3"
sp = importlib.util.spec_from_file_location("s3", ROOT / "code" / "25_study3_analysis.py"); s3 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s3)
E = pd.read_csv(OUT / "s_by_economy.csv"); pick = lambda t, k: E[(E.test == t) & (E.term == k)][["eco", "b", "se", "n"]]
CUTS = (.03, .05, .08); R = []
for l in ("DOWN", "UP"):
    for o in ("emp", "sal"):
        J = pick("joint adoption " + l, "CAP").merge(pick(f"growth g_{o} {l}", "Cx" + l), on="eco", suffixes=("_a", "_p"))
        rng = np.random.default_rng(1); Z = rng.standard_normal((20000, 2))
        def one(q):
            a, p = q.b_a.to_numpy(), q.b_p.to_numpy(); va, vp = q.se_a.to_numpy()**2, q.se_p.to_numpy()**2; ta, tp = s3.tau2(a, va), s3.tau2(p, vp)
            ma, mp = s3.remeta(a, q.se_a)["b"], s3.remeta(p, q.se_p)["b"]; w = 1 / np.sqrt((va + ta) * (vp + tp)); c = float((w * (a - ma) * (p - mp)).sum() / w.sum())
            r = np.clip(c / sqrt(ta * tp), -.95, .95) if ta * tp > 0 else 0.0
            x = ma + sqrt(ta) * Z[:, 0]; y = mp + sqrt(tp) * (r * Z[:, 0] + sqrt(1 - r * r) * Z[:, 1]); up = x > .05; out = [r]
            for d in CUTS: no = y <= d; out += [no[up].mean() if up.sum() > 50 else np.nan, no.mean(), no[~up].mean() if (~up).sum() > 50 else np.nan]
            return out
        est = one(J); B = np.array([one(J.iloc[rng.integers(0, len(J), len(J))]) for _ in range(2000)])
        for i, d in enumerate(CUTS):
            k = 1 + 3 * i; row = dict(link=l, outcome=o, economies=len(J), cut=d, corr=est[0])
            for nm, e, b in (("with_joint_adoption", est[k], B[:, k]), ("all_economies", est[k+1], B[:, k+1]), ("difference", est[k] - est[k+1], B[:, k] - B[:, k+1]), ("without_joint_adoption", est[k+2], B[:, k+2])):
                row[nm] = e; row[nm + "_lo"], row[nm + "_hi"] = np.nanquantile(b, [.025, .975])
            R.append(row)
R = pd.DataFrame(R); R.to_csv(OUT / "s14_error_benchmark.csv", index=False); print(R.round(3).T.to_string())
S = pd.read_csv(OUT / "s3_gateway_error.csv"); print(S.round(3).to_string())
