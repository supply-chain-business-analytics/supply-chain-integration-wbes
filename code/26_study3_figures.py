"""Figure 6 (Study 3). Reads aggregate results in results/study3 only.
Usage (from the repository root): python code/26_study3_figures.py [outdir]"""
import importlib.util, os, sys
from math import sqrt
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
sp = importlib.util.spec_from_file_location("s3", "code/25_study3_analysis.py"); s3 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s3)
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/figures"; os.makedirs(OUT, exist_ok=True); R = "results/study3/"
have = {x.name for x in fm.fontManager.ttflist}; FONT = next((x for x in ("Liberation Sans", "Arial", "Helvetica") if x in have), "DejaVu Sans")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [FONT, "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False})
B, O, G, T, K = "#0B4F8A", "#D1610A", "#7A7A7A", "#16856F", "#222222"
def lab(a, s, t, x=0): a.text(x, 1.03, f"({s})", transform=a.transAxes, weight="bold", fontsize=9, va="bottom"); a.text(x, 1.03, "       " + t, transform=a.transAxes, va="bottom")

E = pd.read_csv(R + "s_by_economy.csv"); GE = pd.read_csv(R + "s3_gateway_error.csv")
get = lambda test, term: E[(E.test == test) & (E.term == term)][["eco", "b", "se", "n"]]
A, P = get("joint adoption DOWN", "CAP"), get("growth g_emp DOWN", "CxDOWN"); J = A.merge(P, on="eco", suffixes=("_a", "_p"))
ma, mp = s3.remeta(J.b_a, J.se_a), s3.remeta(J.b_p, J.se_p); ta, tp = ma["tau"], mp["tau"]
w = 1 / np.sqrt((J.se_a**2 + ta**2) * (J.se_p**2 + tp**2)); r = np.clip(float((w*(J.b_a-ma["b"])*(J.b_p-mp["b"])).sum()/w.sum())/(ta*tp), -.95, .95)
g = GE[(GE.link == "DOWN") & (GE.outcome == "emp")].iloc[0]; assert len(J) == g.economies
print("joint adoption %.3f tau %.3f | interaction %.3f tau %.3f | r %.2f | error %.3f" % (ma["b"], ta, mp["b"], tp, r, g.gateway_error))

f = plt.figure(figsize=(7.16, 5.5))
# (a) one point per economy, with the estimated distribution of true effects
a = f.add_axes([.07, .46, .50, .49]); X, Y = (-.27, .47), (-.33, .36)
a.fill([.05, X[1], X[1], .05], [Y[0], Y[0], .05, .05], color=O, alpha=.10, lw=0); a.plot([.05, .05], Y, color=O, lw=.8); a.plot([.05, X[1]], [.05, .05], color=O, lw=.8)
a.axhline(0, color=G, lw=.5, ls=(0, (1, 2))); a.axvline(0, color=G, lw=.5, ls=(0, (1, 2)))
a.scatter(J.b_a, J.b_p, s=4 + 62*np.sqrt(J.n_p/J.n_p.max()), facecolor=B, alpha=.30, lw=0); a.scatter(J.b_a, J.b_p, s=4 + 62*np.sqrt(J.n_p/J.n_p.max()), facecolor="none", edgecolor=B, lw=.45)
th = np.linspace(0, 2*np.pi, 300)
for q, lw in ((.5, 1.5), (.95, .9)):
    k = sqrt(-2*np.log(1-q)); x = ma["b"] + k*ta*np.cos(th); y = mp["b"] + k*tp*(r*np.cos(th) + sqrt(1-r*r)*np.sin(th)); a.plot(x, y, color=K, lw=lw)
a.plot(ma["b"], mp["b"], "+", color=K, ms=7, mew=1.3)
off = ((J.b_a < X[0]) | (J.b_a > X[1]) | (J.b_p < Y[0]) | (J.b_p > Y[1])).sum(); print("outside the axes:", off)
a.text(X[1]-.006, Y[0]+.012, f"Gateway error\n{100*g.gateway_error:.0f}% of economies with\njoint adoption ({100*g.lo:.0f}–{100*g.hi:.0f}%)", color=O, ha="right", va="bottom")
a.text(X[1]-.006, Y[1]-.008, "Pay-off gateway", color=K, ha="right", va="top")
a.set(xlim=X, ylim=Y, xlabel="Capability and exporting go together (joint adoption, SD)", ylabel="Capability raises the pay-off from exporting\n(interaction, SD of employment growth)"); lab(a, "a", "One point per economy")
# (b) distribution of true effects behind each test
a = f.add_axes([.69, .46, .31, .49]); TS = pd.read_csv(R + "s4_tests.csv"); x = np.linspace(-.15, .34, 800)
rows = [("Joint adoption", "joint adoption", None, O), ("Interaction,\npast growth", "cross-section, past growth", "emp", G), ("Interaction,\nlater growth", "panel, later growth", "emp", B)]
for i, (nm, t, o, c) in enumerate(rows):
    for l, ls, al in (("DOWN", "-", .22), ("UP", (0, (3, 1.5)), 0)):
        q = TS[(TS.test == t) & (TS.link == l)]; q = q[q.outcome == o] if o else q; q = q.iloc[0]; s = max(q.tau, .004); d = np.exp(-.5*((x-q.b)/s)**2)*.78; y0 = 2 - i
        if al: a.fill_between(x, y0, y0 + d, color=c, alpha=al, lw=0)
        a.plot(x, y0 + d, color=c, lw=1.1, ls=ls)
    a.plot(x[[0, -1]], [2-i]*2, color=G, lw=.5); a.text(.345, 2-i+(.50 if i == 0 else .10), nm, ha="right", va="bottom", color=c, fontsize=7.5)
a.plot([.05, .05], [0, 2.95], color=K, lw=.7, ls=(0, (1, 1.5))); a.text(.05, 2.97, "0.05", ha="center", va="bottom", fontsize=7)
a.plot([.235, .275], [1.72, 1.72], color=K, lw=1.1); a.text(.285, 1.72, "Export", va="center", fontsize=7); a.plot([.235, .275], [1.58, 1.58], color=K, lw=1.1, ls=(0, (3, 1.5))); a.text(.285, 1.58, "Upstream", va="center", fontsize=7)
a.set(xlim=(-.15, .345), ylim=(-.04, 3.05), yticks=[], xlabel="True effect across economies (SD)"); a.spines["left"].set_visible(False); lab(a, "b", "What each test measures")
# (c) entry
a = f.add_axes([.07, .075, .36, .27]); En = pd.read_csv(R + "s1_entry.csv"); z = np.linspace(-1, 1.6, 60)
for (k, nm, c, dy) in (("start foreign inputs", "Foreign inputs", T, 4.2), ("start foreign licence", "Foreign licence", B, 4.0), ("start exporting", "Exporting", O, -3.9)):
    q = En[En.test == k].iloc[0]; a.fill_between(z, 100*(q.base + np.minimum(z*q.lo, z*q.hi)), 100*(q.base + np.maximum(z*q.lo, z*q.hi)), color=c, alpha=.18, lw=0); a.plot(z, 100*(q.base + z*q.b), color=c, lw=1.5)
    a.text(-.97, 100*(q.base - .97*q.b) + dy, nm, color=c, va="center"); a.text(1.66, 100*(q.base + 1.6*q.b), f"+{100*q.b:.1f} pts", color=c, va="center", fontsize=7.5)
a.set(xlim=(-1, 1.6), ylim=(5, 48), xlabel="Capability at first interview (SD from mean)", ylabel="Form linkage by next\ninterview (%)", yticks=[10, 20, 30, 40]); lab(a, "c", "Entry")
# (d) which comes first
a = f.add_axes([.69, .075, .31, .27]); L = pd.read_csv(R + "s5_rivals.csv").set_index("path"); S2 = pd.read_csv("results/panel_corrected/v3/p3_sequencing.csv")
a.plot([-.06, .068], [-.06, .068], color=G, lw=.7, ls=(0, (3, 2))); a.axhline(0, color=G, lw=.4); a.axvline(0, color=G, lw=.4)
pts = []
for l, nm, c in (("UP", "Upstream", B), ("EXP", "Export", O)):
    q = S2[S2.link == l].set_index("path"); p1, p2 = q.loc[f"CAP -> later {l}"], q.loc[f"{l} -> later CAP"]; pts.append((p2, p1, c, "white", nm + ", India"))
    k = "DOWN" if l == "EXP" else "UP"; pts.append((L.loc[f"{k} -> later capability"], L.loc[f"capability -> later {k}"], c, c, nm + ", 130 economies"))
for px, py, c, fc, nm in pts: a.plot([px.lo, px.hi], [py.b]*2, color=c, lw=.9); a.plot([px.b]*2, [py.lo, py.hi], color=c, lw=.9); a.plot(px.b, py.b, "o", mfc=fc, mec=c, ms=5, mew=1.1, label=nm)
a.text(-.049, .100, "Capability first", fontsize=7.5, color=K, va="top"); a.text(.088, -.042, "Linkage first", fontsize=7.5, color=K, ha="right", va="bottom")
a.set(xlim=(-.05, .09), ylim=(-.045, .10), xlabel="Linkage → later capability (SD)", ylabel="Capability → later\nlinkage (SD)", xticks=[-.05, 0, .05], yticks=[0, .05, .10]); lab(a, "d", "Which comes first")
h = [plt.Line2D([], [], marker="o", ls="", mfc=m, mec=K, ms=4.5) for m in ("white", K)]; a.legend(h, ["India", "130 economies"], loc="upper right", fontsize=7, handletextpad=.1, borderpad=0, borderaxespad=0, bbox_to_anchor=(1.03, 1.0))
for e in ("pdf", "svg", "png"): f.savefig(f"{OUT}/fig6_study3.{e}", bbox_inches="tight", pad_inches=.03, dpi=300)
