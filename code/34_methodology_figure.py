"""Overview of the whole methodology, drawn from survey dates and estimated results. Reads aggregate results only.
Usage (from the repository root): python code/34_methodology_figure.py [outdir]"""
import importlib.util, os, sys
from math import sqrt
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch, Polygon, Ellipse, PathPatch
from matplotlib.path import Path as MP
sp = importlib.util.spec_from_file_location("s3", "code/25_study3_analysis.py"); s3 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s3)
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/figures"; os.makedirs(OUT, exist_ok=True); R = "results/study3/"
have = {x.name for x in fm.fontManager.ttflist}; FONT = next((x for x in ("Liberation Sans", "Arial", "Helvetica") if x in have), "DejaVu Sans")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [FONT, "DejaVu Sans"], "mathtext.fontset": "stixsans", "font.size": 7.5, "axes.linewidth": .5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "xtick.major.width": .5, "ytick.major.width": .5,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
B, O, T, G, K, P = "#0B4F8A", "#D1610A", "#16856F", "#7A7A7A", "#222222", "#6A3D8F"   # B, O, T: Studies 1-3
A_, N_, X_, S_ = "#5F6B76", "#9A7200", "#B3262E", "#4A5A6A"   # joint adoption, entry, gateway error, distribution
W, H = 7.16, 5.25
f = plt.figure(figsize=(W, H)); bg = f.add_axes([0, 0, 1, 1]); bg.set(xlim=(0, W), ylim=(0, H)); bg.axis("off")
def ax(x, y, w, h, **k): a = f.add_axes([x/W, y/H, w/W, h/H], **k); a.patch.set_alpha(0); return a
def t(x, y, s, **k): k.setdefault("va", "center"); return bg.text(x, y, s, **k)
def block(x, y, w, h, c): bg.add_patch(FancyBboxPatch((x+.05, y+.05), w-.1, h-.1, boxstyle="round,pad=.05,rounding_size=.07", fc=c, ec="none", zorder=0))
def ribbon(x0, y0, x1, y1, h0, h1, c, al=.28):
    m = (x0 + x1) / 2; v = [(x0, y0+h0), (m, y0+h0), (m, y1+h1), (x1, y1+h1), (x1, y1-h1), (m, y1-h1), (m, y0-h0), (x0, y0-h0), (x0, y0+h0)]
    bg.add_patch(PathPatch(MP(v, [1, 4, 4, 4, 2, 4, 4, 4, 79]), fc=c, ec="none", alpha=al, zorder=1))
def head(x, y, n, s): t(x, y, n, weight="bold", fontsize=9.5); t(x + .17, y, s, fontsize=8.5, weight="bold")
def off(a): a.set(xticks=[], yticks=[]); [s.set_visible(False) for s in a.spines.values()]
TOP, BOT = 4.98, 1.62; X = dict(A=(0, 1.52), B=(1.86, 1.34), C=(3.52, 1.56), D=(5.42, 1.74))
for k, (x, w) in X.items(): block(x, BOT, w, TOP - BOT, "#F1F4F7")
for k, s in zip("ABCD", ("Data", "Measures", "Models", "Gateway error")): head(X[k][0] + .03, 5.13, k, s)

# ------------------------------------------------ A  data: real survey dates
V = pd.read_csv(R + "inventory.csv"); V = V[(V.economy != "Indonesia") & (V.repeat_firms > 0)].sort_values("repeat_firms", ascending=False).drop_duplicates("economy"); WV = sorted([sorted(int(y) for y in str(w).split("+")) for w in V.waves], key=lambda w: (w[0], w[-1], len(w))); assert len(WV) == 130
Y = pd.read_csv(R + "s20_study1_by_year.csv").groupby("year").establishments.sum(); YA = (4.10, 3.33, 2.02); xl = (2002, 2027)
a = ax(.08, 3.98, 1.36, .30, xlim=xl, ylim=(-1, 1)); off(a); a.scatter(Y.index, 0*Y, s=75*Y/Y.max(), color=B, alpha=.35, lw=0); a.scatter(Y.index, 0*Y, s=75*Y/Y.max(), fc="none", ec=B, lw=.5)
a = ax(.08, 3.17, 1.36, .26, xlim=xl, ylim=(-1, 1)); off(a); a.fill_between([2014, 2025], -.55, .55, color=O, alpha=.25, lw=0); [a.plot([y]*2, [-.85, .85], color=O, lw=1.8, solid_capstyle="round") for y in (2014, 2022, 2025)]
a = ax(.08, 1.88, 1.36, .78, xlim=xl, ylim=(131, -2)); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xticks([2005, 2015, 2025]); a.add_collection(LineCollection([[(w[0], i), (w[-1], i)] for i, w in enumerate(WV)], colors=T, linewidths=.3, alpha=.6)); a.scatter([y for w in WV for y in w], [i for i, w in enumerate(WV) for _ in w], s=.9, color=T, lw=0)
for y, c, s, d in ((4.77, B, "Study 1", "292,314 establishments\n181 economies, one interview"), (3.84, O, "Study 2", "6,428 firms in India\nfollowed 2014–2022–2025"), (3.03, T, "Study 3", "40,637 firm-periods\n130 other economies")):
    t(.08, y, s, color=c, weight="bold", fontsize=8); t(.08, y - .095, d, color=K, fontsize=6.8, va="top", linespacing=1.15)

# ------------------------------------------------ B  measures
x0 = X["B"][0] + .09
def tiles(y, title, sym, items, c):
    t(x0, y, title, weight="bold", fontsize=7.8, color=c); t(X["B"][0] + X["B"][1] - .1, y, sym, fontsize=9.5, ha="right", color=c)
    for i, (s, studies) in enumerate(items):
        yy = y - .16 - .135*i; t(x0, yy, s, fontsize=6.9)
        for j, cc in enumerate((B, O, T)): bg.add_patch(plt.Circle((X["B"][0] + X["B"][1] - .36 + .11*j, yy), .032, fc=cc if j + 1 in studies else "white", ec=cc if j + 1 in studies else "#B5B5B5", lw=.5, zorder=3))
tiles(4.80, "Internal capability", "$I$", [("Certification", (1,2,3)), ("Training", (1,2,3)), ("Innovation", (1,2))], K)
tiles(4.14, "Upstream linkage", "$E$", [("Foreign inputs", (1,2,3)), ("Credit, advances", (1,2,3)), ("Foreign licence", (1,2,3))], K); tiles(3.48, "Export linkage", "$E$", [("Exporting", (1,2,3))], K); tiles(3.12, "Digital adoption", "$E$", [("Website", (1,2))], K); tiles(2.76, "Growth", "$g$", [("Employment", (1,2,3)), ("Sales", (1,2,3))], K)
yy = 2.10; bg.plot([x0 + .05, x0 + 1.06], [yy, yy], color=G, lw=.8, zorder=2); [bg.plot(x0 + d, yy, "o", color=K, ms=3.6, zorder=3) for d in (.05, 1.06)]; t(x0 + .05, yy - .13, "$t$", ha="center", fontsize=8); t(x0 + 1.06, yy - .13, "$t+1$", ha="center", fontsize=8); t(x0 + .05, yy + .12, "$I, E$", ha="center", fontsize=8); t(x0 + .555, yy + .12, "$g$", ha="center", fontsize=8); t(x0 + 1.06, yy + .12, "$E$", ha="center", fontsize=8); t(x0 + .555, yy - .29, "Studies 2 and 3: timing", ha="center", fontsize=6.6, color=G)

# ------------------------------------------------ C  models, with the real estimates by economy
E = pd.read_csv(R + "s_by_economy.csv"); xc, wc = X["C"]
def model(y, title, eq, test, term, c, sym, studies, lim):
    t(xc + .09, y, title, weight="bold", fontsize=7.8, color=c); t(xc + .09, y - .19, eq, fontsize=7.6)
    for j, cc in enumerate((B, O, T)): bg.add_patch(plt.Circle((xc + wc - .31 + .11*j, y), .032, fc=cc if j + 1 in studies else "white", ec=cc if j + 1 in studies else "#B5B5B5", lw=.5, zorder=3))
    q = E[(E.test == test) & (E.term == term)].sort_values("b"); m = s3.remeta(q.b, q.se); a = ax(xc + .10, y - .80, wc - .20, .46, xlim=(-1, len(q)), ylim=lim); off(a); a.axhline(0, color=G, lw=.5); i = np.arange(len(q)); a.add_collection(LineCollection([[(j, b - s), (j, b + s)] for j, b, s in zip(i, q.b, q.se)], colors=c, linewidths=.55, alpha=.45)); a.scatter(i, q.b, s=1.8, color=c, lw=0, zorder=3)
    t(xc + .12, y - .40, sym, fontsize=8.5, color=c); return q
JA = model(4.77, "Joint adoption", "$E_t = a_c\\,I_t + \\ldots$", "joint adoption DOWN", "CAP", A_, "$\\hat{a}_c$", (3,), (-.35, .55))
model(3.72, "Entry gateway", "$\\Pr(E_{t+1}\\,|\\,E_t{=}0) = e_c\\,I_t + \\ldots$", "entry: start exporting", "CAP", N_, "$\\hat{e}_c$", (2, 3), (-.16, .20))
PY = model(2.67, "Pay-off gateway", "$g = \\beta I_t + \\theta E_t + p_c\\,I_t E_t + \\ldots$", "growth g_emp DOWN", "CxDOWN", P, "$\\hat{p}_c$", (1, 2, 3), (-.45, .45))

# ------------------------------------------------ D  distribution of true effects, and the error rate
J = JA.merge(PY, on="eco", suffixes=("_a", "_p")); ma, mp = s3.remeta(J.b_a, J.se_a), s3.remeta(J.b_p, J.se_p); w = 1/np.sqrt((J.se_a**2 + ma["tau"]**2)*(J.se_p**2 + mp["tau"]**2)); r = float((w*(J.b_a - ma["b"])*(J.b_p - mp["b"])).sum()/w.sum()/(ma["tau"]*mp["tau"]))
xd, wd = X["D"]; t(xd + .09, 4.77, "True effects by economy", weight="bold", fontsize=7.8); t(xd + .09, 4.585, "$(a_c,\\, p_c) \\sim N(\\mu, \\Sigma)$", fontsize=8)
a = ax(xd + .37, 3.28, wd - .47, 1.15, xlim=(-.14, .33), ylim=(-.13, .13)); a.fill_between([.05, .33], -.13, .05, color=X_, alpha=.17, lw=0); a.axvline(.05, color=X_, lw=.8); a.axhline(.05, color=X_, lw=.8)
val, vec = np.linalg.eigh([[ma["tau"]**2, r*ma["tau"]*mp["tau"]], [r*ma["tau"]*mp["tau"], mp["tau"]**2]])
for q_, al in ((5.991, .18), (1.386, .32)): a.add_patch(Ellipse((ma["b"], mp["b"]), 2*sqrt(val[1]*q_), 2*sqrt(val[0]*q_), angle=np.degrees(np.arctan2(vec[1, 1], vec[0, 1])), fc=S_, alpha=al, lw=0))
a.plot(ma["b"], mp["b"], "+", color="white", ms=5, mew=1.1); a.set(xticks=[.05, .2], yticks=[-.1, 0, .05], xticklabels=["0.05", "0.2"], yticklabels=["−0.1", "0", "0.05"]); a.set_xlabel("Joint adoption $a_c$", fontsize=7, labelpad=1); a.text(-.132, .126, "Pay-off $p_c$", ha="left", va="top", fontsize=7); a.text(.325, -.118, "Gateway error", ha="right", fontsize=7, color=X_, weight="bold")
t(xd + .09, 2.87, "$\\mathrm{GER} = \\Pr(p_c \\leq 0.05 \\mid a_c > 0.05)$", fontsize=7.6, color=X_)
S = pd.read_csv(R + "s14_error_benchmark.csv"); q = S[(S.link == "DOWN") & (S.outcome == "emp") & (S.cut == .05)].iloc[0]; a = ax(xd + .12, 1.90, wd - .30, .80, xlim=(48, 101), ylim=(-.55, 1.75)); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xticks([50, 75, 100]); a.set_xlabel("No sizeable pay-off (% of economies)", fontsize=6.6, labelpad=1)
for y, k, c, mk, fc, s in ((1, "with_joint_adoption", X_, "o", X_, "Error rate"), (0, "all_economies", K, "D", "white", "All economies")): a.plot([100*q[k+"_lo"], 100*q[k+"_hi"]], [y]*2, color=c, lw=1.2, solid_capstyle="round"); a.plot(100*q[k], y, mk, mfc=fc, mec=c, ms=4.3, mew=.9); a.text(48, y + .24, f"{s} {100*q[k]:.0f}%", fontsize=6.8, color=c, va="bottom")

# ------------------------------------------------ flows between modules
for y0, y1, c in ((4.13, 4.10, B), (3.30, 3.30, O), (2.27, 2.50, T)): ribbon(X["A"][0] + X["A"][1], y0, X["B"][0], y1, .13, .13, c)
xb = X["B"][0] + X["B"][1]
for y0, y1, c in ((4.10, 4.35, A_), (3.30, 3.30, N_), (2.50, 2.25, P)): ribbon(xb, y0, xc, y1, .13, .13, c)
ribbon(xc + wc, 4.20, xd, 4.05, .13, .13, A_); ribbon(xc + wc, 2.10, xd, 3.45, .19, .19, P); t((xc + wc + xd)/2, 4.125, "$\\hat{a}_c$", ha="center", fontsize=8.5, color=A_); t((xc + wc + xd)/2, 2.775, "$\\hat{p}_c$", ha="center", fontsize=8.5, color=P)

# ------------------------------------------------ E  validation
block(0, 0, W, 1.28, "#F7F3EE"); head(.03, 1.42, "E", "Validation"); Z = pd.read_csv(R + "s0_simulation.csv").set_index("truth"); xs = (.08, 1.98, 3.66, 5.42)
for x, s in zip(xs, ("Which test detects which gateway?", "Is a known rate recovered?", "How large is the pay-off?", "Does the rate depend on choices?")): t(x, 1.15, s, fontsize=7.4, weight="bold")
a = ax(.92, .16, .78, .68, xlim=(-.5, 1.5), ylim=(-.5, 1.5)); off(a)
for i, tr in enumerate(("entry only", "pay-off only")):
    for j, (te, c) in enumerate((("later_growth", P), ("joint_adoption", A_))): v = Z.loc[tr, te]; a.scatter(i, j, s=235, fc="white", ec="#C9C9C9", lw=.5); v > .5 and a.scatter(i, j, s=235*v, color=c, alpha=.85, lw=0); a.text(i, j, f"{100*v:.0f}%", ha="center", va="center", fontsize=6.6, color="white" if v > .5 else K)
t(.08, .67, "Joint adoption", fontsize=6.9, color=A_); t(.08, .33, "Growth\ninteraction", fontsize=6.9, color=P, linespacing=1.05); t(1.115, .93, "Entry", ha="center", fontsize=6.8); t(1.505, .93, "Pay-off", ha="center", fontsize=6.8); 
Q = pd.read_csv(R + "s15_validation.csv"); a = ax(2.30, .30, .96, .70, xlim=(20, 103), ylim=(20, 103)); a.plot([20, 100], [20, 100], color=G, lw=.6, ls=(0, (3, 2))); [a.plot([100*z.true]*2, [100*z.q25, 100*z.q75], color=X_, lw=.6, alpha=.6) for z in Q.itertuples()]; a.plot(100*Q.true, 100*Q["mean"], "o", color=X_, ms=2.6, mew=0); a.set(xticks=[20, 60, 100], yticks=[20, 60, 100]); a.set_xlabel("True rate (%)", fontsize=6.8, labelpad=1); a.set_ylabel("Estimate", fontsize=6.8, labelpad=1)
D = pd.read_csv(R + "s2_payoff.csv"); a = ax(4.30, .30, .84, .70, xlim=(-.062, .062), ylim=(-.6, 3.6)); a.axvspan(-.05, .05, color=G, alpha=.16, lw=0); a.axvspan(-.03, .03, color=G, alpha=.16, lw=0); a.axvline(0, color=G, lw=.5); a.set_yticks([]); a.spines["left"].set_visible(False); a.set(xticks=[-.05, 0, .05], xticklabels=["−0.05", "0", "0.05"]); a.set_xlabel("Interaction (SD)", fontsize=6.8, labelpad=1)
for y, (l, o, s) in zip((3, 2, 1, 0), (("UP", "g_emp", "Upstream, empl."), ("UP", "g_sal", "Upstream, sales"), ("DOWN", "g_emp", "Export, empl."), ("DOWN", "g_sal", "Export, sales"))): z = D[(D.link == l) & (D.outcome == o)].iloc[0]; a.plot([z.lo, z.hi], [y]*2, color=P, lw=1.1, solid_capstyle="round"); a.plot(z.b, y, "o", color=P, ms=3.2); t(3.66, .30 + .70*(y + .6)/4.2, s, fontsize=6.6)
U = pd.read_csv(R + "s23_weighted_error.csv"); U = U[(U.link == "DOWN") & (U.outcome == "g_emp")].set_index("model"); rows = [(f"Threshold {c:.2f}", *S[(S.link == "DOWN") & (S.outcome == "emp") & (S.cut == c)].iloc[0][["with_joint_adoption", "with_joint_adoption_lo", "with_joint_adoption_hi"]]) for c in (.03, .05, .08)] + [("Survey weights", *U.loc["survey weights", ["gateway_error", "lo", "hi"]])]
a = ax(6.22, .30, .84, .70, xlim=(40, 102), ylim=(-.6, 3.6)); a.axvline(50, color=G, lw=.6, ls=(0, (3, 2))); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xticks([50, 75, 100]); a.set_xlabel("Gateway error (%)", fontsize=6.8, labelpad=1)
for y, (s, e, lo, hi) in zip((3, 2, 1, 0), rows): m = s == "Threshold 0.05"; a.plot([100*lo, 100*hi], [y]*2, color=X_, lw=1.1, solid_capstyle="round", alpha=1 if m else .65); a.plot(100*e, y, "o", mfc=X_ if m else "white", mec=X_, ms=3.6, mew=.9); t(5.42, .30 + .70*(y + .6)/4.2, s, fontsize=6.6)
for e in ("pdf", "svg", "png"): f.savefig(f"{OUT}/fig_methodology.{e}", dpi=400, bbox_inches="tight", pad_inches=.03)
print("saved fig_methodology; r =", round(r, 3), "means", round(ma["b"], 3), round(mp["b"], 4))
