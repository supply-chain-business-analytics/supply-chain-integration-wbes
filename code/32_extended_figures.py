"""Research design figure (Figure 2), gateway error benchmark (Figure 7) and supplement figures S2-S4. Reads aggregate results only.
Usage (from the repository root): python code/32_extended_figures.py [outdir]"""
import importlib.util, os, sys
from math import sqrt
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
sp = importlib.util.spec_from_file_location("s3", "code/25_study3_analysis.py"); s3 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s3)
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/figures"; os.makedirs(OUT, exist_ok=True); R = "results/study3/"
have = {x.name for x in fm.fontManager.ttflist}; FONT = next((x for x in ("Liberation Sans", "Arial", "Helvetica") if x in have), "DejaVu Sans")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [FONT, "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": .6,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False})
B, O, G, T, K = "#0B4F8A", "#D1610A", "#7A7A7A", "#16856F", "#222222"
def lab(a, s, t, x=0, y=1.03): a.text(x, y, f"({s})", transform=a.transAxes, weight="bold", fontsize=9, va="bottom"); a.annotate(t, (x, y), (17, 0), xycoords="axes fraction", textcoords="offset points", va="bottom")
def out(f, n): [f.savefig(f"{OUT}/{n}.{e}", bbox_inches="tight", pad_inches=.03, dpi=300) for e in ("pdf", "svg", "png")]; plt.close(f); print("saved", n)
LK = [("DOWN", "emp", "Export, employment", O), ("DOWN", "sal", "Export, sales", O), ("UP", "emp", "Upstream, employment", B), ("UP", "sal", "Upstream, sales", B)]

# ---------------------------------------------------------------- gateway error against its benchmark
S = pd.read_csv(R + "s14_error_benchmark.csv"); q = lambda l, o, c=.05: S[(S.link == l) & (S.outcome == o) & (S.cut == c)].iloc[0]
f = plt.figure(figsize=(7.16, 2.75)); a = f.add_axes([.175, .17, .30, .68])
for i, (l, o, nm, c) in enumerate(LK):
    r = q(l, o); y = 3 - i
    for k, dy, mk, fc, col in (("with_joint_adoption", .22, "o", c, c), ("all_economies", 0, "D", "white", K), ("without_joint_adoption", -.22, "o", "white", G)):
        a.plot([100*r[k+"_lo"], 100*r[k+"_hi"]], [y+dy]*2, color=col, lw=1.3 if dy > 0 else .9, solid_capstyle="round"); a.plot(100*r[k], y+dy, mk, mfc=fc, mec=col, ms=5 if mk == "o" else 4, mew=1)
a.set(xlim=(48, 101.5), ylim=(-.5, 3.5), yticks=range(4), yticklabels=[x[2] for x in LK][::-1], xlabel="Economies without a sizeable pay-off (%)"); a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
for y in (.5, 1.5, 2.5): a.axhline(y, color=G, lw=.3, alpha=.5)
h = [plt.Line2D([], [], marker="o", ls="", mfc=K, mec=K, ms=4.5), plt.Line2D([], [], marker="D", ls="", mfc="white", mec=K, ms=4), plt.Line2D([], [], marker="o", ls="", mfc="white", mec=G, ms=4.5)]
a.legend(h, ["With joint adoption (gateway error)", "All economies (benchmark)", "Without joint adoption"], loc="upper left", bbox_to_anchor=(-.58, -.225), ncol=3, fontsize=7, handletextpad=.2, columnspacing=1.0, borderaxespad=0); lab(a, "a", "Error rate and benchmark", x=-.55)
a = f.add_axes([.535, .17, .17, .68]); a.axvline(0, color=K, lw=.7, ls=(0, (1, 1.5)))
for i, (l, o, nm, c) in enumerate(LK):
    r = q(l, o); y = 3 - i; a.plot([100*r.difference_lo, 100*r.difference_hi], [y]*2, color=c, lw=1.3, solid_capstyle="round"); a.plot(100*r.difference, y, "o", color=c, ms=5); a.text(100*r.difference, y+.16, f"{100*r.difference:+.1f}".replace("-", "−"), ha="center", va="bottom", fontsize=7, color=c, bbox=dict(fc="white", ec="none", pad=.6), zorder=4)
a.set(xlim=(-10, 10), ylim=(-.5, 3.5), yticks=[], xticks=[-10, 0, 10], xlabel="Difference (points)"); a.spines["left"].set_visible(False); lab(a, "b", "Added by joint adoption", x=-.08)
for y in (.5, 1.5, 2.5): a.axhline(y, color=G, lw=.3, alpha=.5)
a = f.add_axes([.795, .17, .205, .68]); a.axhline(50, color=G, lw=.6, ls=(0, (3, 2)))
for (l, o, nm, c), dx in zip(LK, (-.0016, -.0005, .0005, .0016)):
    t = [q(l, o, d) for d in (.03, .05, .08)]; x = np.array([.03, .05, .08]) + dx; ls = "-" if o == "emp" else (0, (3, 1.5)); a.plot(x, [100*r.with_joint_adoption for r in t], color=c, lw=1.1, ls=ls)
    for xx, r in zip(x, t): a.plot([xx]*2, [100*r.with_joint_adoption_lo, 100*r.with_joint_adoption_hi], color=c, lw=.7, alpha=.65); a.plot(xx, 100*r.with_joint_adoption, "o", color=c, mfc=c if o == "emp" else "white", ms=4, mew=.9)
a.set(xlim=(.026, .084), ylim=(40, 101.5), xticks=[.03, .05, .08], xlabel="Sizeable above (SD)", ylabel="Gateway error (%)"); lab(a, "c", "Other thresholds", x=-.2)
h = [plt.Line2D([], [], color=c, lw=1.2) for c in (O, B)] + [plt.Line2D([], [], color=K, lw=1, marker="o", ms=3.5, mfc=m, ls=l) for m, l in ((K, "-"), ("white", (0, (3, 1.5))))]
f.legend(h, ["Export", "Upstream", "Employment", "Sales"], loc="lower right", bbox_to_anchor=(1.01, -.035), ncol=4, fontsize=7, handlelength=1.5, handletextpad=.3, columnspacing=.7, borderaxespad=0)
out(f, "fig7_benchmark")

# ---------------------------------------------------------------- supplement: cross-economy heterogeneity
E = pd.read_csv(R + "s_by_economy.csv"); f = plt.figure(figsize=(7.16, 5.1)); PI = []
for i, (l, o, nm, c) in enumerate(LK):
    a = f.add_axes([.06 + .245*i, .13, .205, .78]); t = E[(E.test == f"growth g_{o} {l}") & (E.term == "Cx" + l)].sort_values("b"); m = s3.remeta(t.b, t.se); k = len(t); y = np.linspace(0, 1, k); w = np.sqrt(t.n / t.n.max()).to_numpy()
    a.axvspan(-.05, .05, color=G, alpha=.16, lw=0); a.axvline(0, color=G, lw=.5)
    seg = [[(b - 1.96*s, yy), (b + 1.96*s, yy)] for b, s, yy in zip(t.b, t.se, y)]; a.add_collection(LineCollection(seg, colors=c, linewidths=.35 + .5*w, alpha=.42)); a.scatter(t.b, y, s=1.5 + 20*w**2, color=c, lw=0, zorder=3)
    h = s3.tq(k-2)*sqrt(m["tau"]**2 + m["se"]**2); PI.append((nm, k, m["b"], m["b"]-h, m["b"]+h)); a.plot([m["b"]-h, m["b"]+h], [-.055]*2, color=K, lw=1); a.fill([m["lo"], m["b"], m["hi"], m["b"]], [-.055, -.040, -.055, -.070], color=K, lw=0)
    a.set(xlim=(-.55, .55), ylim=(-.085, 1.015), yticks=[], xticks=[-.5, 0, .5], xlabel="Interaction (SD)"); a.spines["left"].set_visible(False); lab(a, "abcd"[i], nm, x=-.05, y=1.0); a.text(-.55, .985, f"{k}\neconomies", ha="left", va="top", fontsize=7, color=G)
    if i == 0: a.text(-.13, .5, "Economies, ordered by estimate", rotation=90, va="center", transform=a.transAxes); a.text(-.13, .028, "Average", rotation=90, va="center", ha="left", transform=a.transAxes, fontsize=7)
    print(nm, "outside axis (interval ends):", int(((t.b-1.96*t.se < -.55) | (t.b+1.96*t.se > .55)).sum()), "points outside:", int((t.b.abs() > .55).sum()))
pd.DataFrame(PI, columns=["test", "economies", "mean", "pi_lo", "pi_hi"]).to_csv(R + "s21_prediction_intervals.csv", index=False); print(pd.DataFrame(PI).round(3).to_string()); out(f, "figS3_heterogeneity")

# ---------------------------------------------------------------- supplement: does the estimator work
if os.path.exists(R + "s15_validation.csv"):
    V = pd.read_csv(R + "s15_validation.csv"); f = plt.figure(figsize=(7.16, 2.75)); a = f.add_axes([.07, .17, .28, .70]); a.plot([20, 100], [20, 100], color=G, lw=.7, ls=(0, (3, 2)))
    fam = [("heterogeneity", "Spread of pay-offs", O, "o"), ("mean pay-off", "Average pay-off", B, "s"), ("correlation", "Correlation", T, "^"), ("shape", "Non-normal effects", K, "D")]
    for v, nm, c, mk in fam:
        t = V[V.varied == v]; [a.plot([100*r.true]*2, [100*r.q25, 100*r.q75], color=c, lw=.8) for r in t.itertuples()]; a.plot(100*t.true, 100*t["mean"], mk, color=c, mfc="white" if mk == "D" else c, ms=4, label=nm)
    a.set(xlim=(20, 102), ylim=(20, 102), xlabel="True gateway error (%)", ylabel="Estimated (%)"); a.legend(fontsize=7, loc="upper left", handletextpad=.2, borderaxespad=0); lab(a, "a", "Recovery of a known rate", x=-.2)
    a = f.add_axes([.43, .17, .23, .70]); base = V[(V.varied == "heterogeneity") & (V.tp == .035)].iloc[0]
    for v, x, c, nm in (("economies", lambda t: t.k, B, "Economies"), ("sample size", lambda t: 115/t.scale**2, O, "Firms per economy")):
        t = pd.concat([V[V.varied == v], base.to_frame().T]); xx = (t.k/115 if v == "economies" else 1/t.scale.astype(float)**2).astype(float); i = np.argsort(xx.to_numpy()); a.plot(xx.to_numpy()[i], 100*t.rmse.astype(float).to_numpy()[i], "-o", color=c, ms=4, lw=1.1, label=nm)
    a.set(xscale="log", ylim=(0, None), xticks=[.5, 1, 2, 4, 8, 16], xticklabels=["½", "1", "2", "4", "8", "16"], xlabel="Size relative to Study 3", ylabel="Typical error (points)"); a.minorticks_off(); a.legend(fontsize=7, loc="upper right", borderaxespad=0); lab(a, "b", "More data, less error", x=-.2)
    a = f.add_axes([.80, .17, .20, .70]); a.axvline(95, color=G, lw=.7, ls=(0, (3, 2))); rows = []
    for v, nm, c in (("heterogeneity", "Spread", O), ("mean pay-off", "Average", B), ("economies", "Economies", B), ("sample size", "Firms", O), ("correlation", "Correlation", T), ("shape", "Non-normal", K)): rows.append((nm, 100*V[V.varied == v].coverage, c))
    for i, (nm, z, c) in enumerate(rows[::-1]): a.plot([z.min(), z.max()], [i]*2, color=c, lw=.8); a.plot(z, [i]*len(z), "o", color=c, ms=4, alpha=.75, mew=0)
    a.set(xlim=(75, 101), yticks=range(6), yticklabels=[r[0] for r in rows[::-1]], ylim=(-.5, 5.5), xlabel="Interval covers truth (%)"); a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0); lab(a, "c", "Coverage of 95% intervals", x=-.42); out(f, "figS2_validation")

# ---------------------------------------------------------------- research design, drawn from the survey dates
Y1 = pd.read_csv(R + "s20_study1_by_year.csv").groupby("year").establishments.sum(); D0 = pd.read_csv("results/panel_corrected/v1/p0_descriptives.csv")
V = pd.read_csv(R + "inventory.csv"); V = V[~V.economy.isin(["Indonesia"]) & V.repeat_firms.notna() & (V.repeat_firms > 0)].sort_values("repeat_firms", ascending=False).drop_duplicates("economy"); W = [sorted(int(y) for y in str(w).split("+")) for w in V.waves]; W.sort(key=lambda w: (w[0], w[-1], len(w)))
print("Study 1 establishments", int(Y1.sum()), "| Study 3 economies", len(W)); assert Y1.sum() == 292314 and len(W) == 130
f = plt.figure(figsize=(7.16, 4.35)); X = (2001.3, 2026.9); pos = [(.215, .775, .47, .155), (.215, .625, .47, .125), (.215, .085, .47, .515)]; ax = [f.add_axes(p) for p in pos]
for a in ax: a.set(xlim=X, yticks=[]); a.spines["left"].set_visible(False); [a.axvline(y, color=G, lw=.3, alpha=.35, zorder=0) for y in (2005, 2010, 2015, 2020, 2025)]
for a in ax[:2]: a.spines["bottom"].set_visible(False); a.tick_params(axis="x", length=0, labelbottom=False)
a = ax[0]; h = np.sqrt(Y1/Y1.max()); a.scatter(Y1.index, np.zeros(len(Y1)), s=330*h**2, color=B, alpha=.30, lw=0); a.scatter(Y1.index, np.zeros(len(Y1)), s=330*h**2, facecolor="none", edgecolor=B, lw=.7); a.set_ylim(-1, 1)
a.annotate(f"{Y1.max():,.0f} in {Y1.idxmax():.0f}", (Y1.idxmax(), .62), ha="right" if Y1.idxmax() > 2022 else "center", va="bottom", fontsize=7, color=B)
a = ax[1]; n = {2014: 9281, 2022: 9376}; k = {2014: round(D0.reinterviewed[0]*9281), 2022: round(D0.reinterviewed[1]*9376)}; assert sum(k.values()) == 8285
for p, q_ in ((2014, 2022), (2022, 2025)): w = k[p]/9376*.9; a.fill([p, q_, q_, p], [-w, -w, w, w], color=O, alpha=.22, lw=0); a.text((p+q_)/2, 0, f"{k[p]:,}", ha="center", va="center", fontsize=7.5, color=O)
for y in (2014, 2022, 2025): a.plot([y]*2, [-.62, .62], color=O, lw=2.2, solid_capstyle="round")
a.set_ylim(-1, 1); a.text(2013.5, 0, "Firms followed", ha="right", va="center", fontsize=7, color=O)
a = ax[2]; a.add_collection(LineCollection([[(w[0], i), (w[-1], i)] for i, w in enumerate(W)], colors=T, linewidths=.55, alpha=.55)); a.scatter([y for w in W for y in w], [i for i, w in enumerate(W) for _ in w], s=3.6, color=T, lw=0, zorder=3); a.set(ylim=(len(W)+1, -3), xlabel="Year of interview", xticks=[2005, 2010, 2015, 2020, 2025])
t = [("Study 1", "Breadth", "292,314 establishments\n181 economies", B, .8525), ("Study 2", "Timing", "6,428 re-interviewed firms\nIndia", O, .6875), ("Study 3", "New panels", "40,637 firm-periods\n130 other economies", T, .36)]
for s, nm, d, c, y in t: f.text(0, y + .030, s, weight="bold", fontsize=9, color=c, va="center"); f.text(.075, y + .030, nm, fontsize=8.5, color=c, va="center"); f.text(0, y + .006, d, fontsize=7.5, color=K, va="top", linespacing=1.25)
cols = ["Capability and\ngrowth", "Entry\ngateway", "Pay-off\ngateway", "Gateway\nerror", "Plan fixed\nbeforehand"]; M = [(1, 0, 1, 0, 0), (1, 1, 1, 0, 1), (1, 1, 1, 1, 1)]; xs = np.linspace(.735, .985, 5)
for x, c in zip(xs, cols): f.text(x, .955, c, ha="left", va="bottom", fontsize=7, rotation=38, rotation_mode="anchor", linespacing=.95)
g = f.add_axes([0, 0, 1, 1]); g.axis("off"); g.set(xlim=(0, 1), ylim=(0, 1))
for (s, nm, d, c, y), m in zip(t, M):
    g.plot([xs[0], xs[-1]], [y]*2, color=G, lw=.4, alpha=.6, zorder=1)
    for x, v_ in zip(xs, m): g.scatter(x, y, s=46, facecolor=c if v_ else "white", edgecolor=c if v_ else G, lw=.9, zorder=2)
for y in (.765, .612): g.plot([0, 1.0], [y]*2, color=G, lw=.4, alpha=.5)
f.text(.215, .955, "When firms were interviewed", fontsize=8, va="bottom"); f.text(.735, .085, "Filled: tested", fontsize=7, color=K, va="bottom"); out(f, "fig_design")

# ---------------------------------------------------------------- predicted growth in percentage points
Q = pd.read_csv(R + "s16_predicted.csv"); f = plt.figure(figsize=(7.16, 2.75))
for i, (l, o, nm, c) in enumerate([LK[0], LK[1], LK[2], LK[3]]):
    a = f.add_axes([.065 + .24*i + (.0 if i < 2 else .012), .17, .19, .68]); a.axhline(0, color=G, lw=.5)
    for side, ls, al, fc in (("high", "-", .25, c), ("low", (0, (3, 1.5)), .18, G)):
        z = Q[(Q.link == l) & (Q.outcome == o) & (Q.linkage == side)]; cc = c if side == "high" else K; a.fill_between(z.capability, z.lo, z.hi, color=fc, alpha=al, lw=0); a.plot(z.capability, z.b, color=cc, lw=1.5, ls=ls)
        nn = ({"high": "Exporters", "low": "Non-exporters"} if l == "DOWN" else {"high": "High linkage", "low": "Low linkage"})[side]
        a.annotate(nn, (2, z.hi.iloc[-1] if side == "high" else min(z.lo.iloc[-1], z.lo.iloc[-4], -.05)), (0, 3 if side == "high" else -3), textcoords="offset points", ha="right", va="bottom" if side == "high" else "top", fontsize=7.5, color=cc)
    a.set(xlim=(-1, 2), ylim=(-1.7, 4.5), xticks=[-1, 0, 1, 2], xlabel="Capability (SD)"); lab(a, "abcd"[i], nm, x=-.12)
    if i == 0: a.set_ylabel("Annual growth relative to the\naverage firm (percentage points)")
    else: a.set_yticklabels([])
out(f, "fig8_predicted")
