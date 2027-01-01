"""Figures 1-5 of the manuscript. Reads aggregate results only. IEEE two-column width (7.16 in), vector PDF.
Usage (from the repository root): python code/22_paper_figures.py [outdir]"""
import sys, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/figures"; os.makedirs(OUT, exist_ok=True)
from matplotlib import font_manager as fm
_have = {x.name for x in fm.fontManager.ttflist}; FONT = next((x for x in ("Liberation Sans", "Arial", "Helvetica") if x in _have), "DejaVu Sans")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [FONT, "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold", "mathtext.cal": FONT + ":italic", "mathtext.tt": FONT,
    "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False})
B, O, G, T, K = "#0B4F8A", "#D1610A", "#7A7A7A", "#16856F", "#222222"; W = 7.16
def lab(ax, s, t="", x=0, y=1.04): ax.text(x, y, f"({s})", transform=ax.transAxes, weight="bold", fontsize=9, va="bottom"); ax.text(x, y, "       " + t, transform=ax.transAxes, va="bottom", fontsize=8)
def save(f, n):
    for e in ("pdf", "svg", "png"): f.savefig(f"{OUT}/{n}.{e}", bbox_inches="tight", pad_inches=.03, dpi=300)
    plt.close(f)

# ---------------- Fig 1: theory ----------------
f, ax = plt.subplots(1, 3, figsize=(W, 2.45), gridspec_kw=dict(wspace=.36, width_ratios=[1, 1, 1.12])); I = np.linspace(0, 1, 200)
a = ax[0]
for al, be, c, t, yt in [(.9, .25, B, r"$\alpha>\beta$: pay-off gateway", .90), (.57, .57, K, r"$\alpha=\beta$: independent", .60), (.25, .9, O, r"$\alpha<\beta$: borrowing", .17)]:
    a.plot(I, al*I + be*(1-I), color=c, lw=1.6)
a.text(.97, .93, r"$\alpha>\beta$", color=B, ha="right"); a.text(.03, .60, r"$\alpha=\beta$", color=K); a.text(.97, .17, r"$\alpha<\beta$", color=O, ha="right")
a.set(xlim=(0, 1), ylim=(0, 1.05), xticks=[0, 1], yticks=[], xlabel=r"Internal capability $I$"); a.set_xticklabels(["0", r"$\overline{I}$"]); a.set_ylabel(r"Value of a linkage $\phi(I)$"); lab(a, "a", "Pay-off")
a = ax[1]; n = -.45 + 1.0*I; a.axhline(0, color=G, lw=.6)
a.fill_between(I, 0, n, where=n > 0, color=B, alpha=.13, lw=0); a.plot(I, n, color=B, lw=1.6); a.plot(I, 0*I-.45, color=K, lw=1.3, ls=(0, (4, 2)))
a.plot([.45, .45], [-.62, 0], color=G, lw=.6, ls=":"); a.plot(.45, 0, "o", color=B, ms=3.5)
a.text(.62, .40, r"$\psi>0$", color=B, ha="right"); a.text(.97, -.41, r"$\psi=0$", color=K, ha="right", va="bottom"); a.text(.80, .12, "Forms\nlinkage", ha="center", va="center", fontsize=7)
a.set(xlim=(0, 1), ylim=(-.62, .62), xticks=[0, .45, 1], yticks=[0], xlabel=r"Internal capability $I$"); a.set_xticklabels(["0", "Entry", r"$\overline{I}$"]); a.set_ylabel(r"Net benefit $n(I)$", labelpad=1); lab(a, "b", r"Entry when $\alpha=\beta$")
a = ax[2]; x = np.array([-1, 0, 1]); 
a.fill([0, 1, 1, 0], [0, -1, 1, 1], color=B, alpha=.20, lw=0); a.fill([-1, 0, 0, -1], [1, 0, 1, 1], color=T, alpha=.20, lw=0)
a.fill([-1, -1, 0, 0], [1, -1, -1, 0], color=G, alpha=.10, lw=0); a.fill([0, 0, 1], [0, -1, -1], color=O, alpha=.18, lw=0)
a.plot([-1, 1], [1, -1], color=K, lw=1); a.plot([0, 0], [-1, 1], color=K, lw=1)
a.text(.52, .42, "Both\ngateways", ha="center", va="center", color=B, weight="bold"); a.text(-.34, .72, "Entry\nonly", ha="center", va="center", color=T, weight="bold")
a.text(-.5, -.42, "No gateway", ha="center", va="center", color=K, weight="bold"); a.text(.33, -.76, "Pay-off\nonly", ha="center", va="center", color=O, weight="bold")
a.text(.70, -.60, "entry boundary", rotation=-45, ha="center", va="center", fontsize=6.5, rotation_mode="anchor", transform_rotates_text=True)
a.set(xlim=(-1, 1), ylim=(-1, 1), xticks=[0], yticks=[0], xlabel=r"Effect on pay-off, $\gamma(\alpha-\beta)/\overline{I}$"); a.set_ylabel(r"Effect on entry cost, $\psi$", labelpad=1); lab(a, "c", "Two gateways")
save(f, "fig1_two_gateways")

# ---------------- Fig 2: data ----------------
f = plt.figure(figsize=(W, 2.75))
a = f.add_axes([.07, .13, .27, .75])      # interview histories on the real time axis
hist = [((1,0,0), 5215), ((0,1,0), 2948), ((0,0,1), 6260), ((1,1,0), 2209), ((0,1,1), 2362), ((1,1,1), 1857)]; yrs = [2014, 2022, 2025]
for y, (s, n_) in zip([5.3, 4.4, 3.5, 2.2, 1.3, .4], hist):
    on = [t for t, k in zip(yrs, s) if k]; c = B if len(on) > 1 else G; w_ = 9 * n_ / 6260
    if len(on) > 1: a.plot([on[0], on[-1]], [y, y], color=c, lw=w_, alpha=.28, solid_capstyle="butt")
    a.plot([2014, 2025], [y, y], color="#DDDDDD", lw=.5, zorder=0); a.plot(on, [y]*len(on), "o", color=c, ms=4.2, mec="white", mew=.5); a.text(2026, y, f"{n_:,}", va="center", color=c, weight="bold" if len(on) > 1 else "normal", fontsize=7.5)
a.text(2013.4, 2.82, "Followed over time: 6,428 firms", color=B, fontsize=7.5, va="center"); a.text(2013.4, 5.92, "Interviewed once: 14,423 firms", color=G, fontsize=7.5, va="center")
a.set(xlim=(2013.4, 2028.6), ylim=(-.2, 6.2), yticks=[], xticks=yrs); a.set_xticklabels(["2014", "2022", "2025"]); a.spines["left"].set_visible(False); a.spines["bottom"].set_bounds(2014, 2025); lab(a, "a", "India panel: interviews")
a = f.add_axes([.425, .13, .20, .75]); yr = [0, 1, 2]
S = [("Process innovation", [.630,.022,.026], O), ("Website", [.531,.604,.418], T), ("Product innovation", [.449,.041,.046], O), ("Quality certification", [.449,.268,.170], B), ("Formal training", [.427,.135,.081], B), ("Exporter", [.156,.136,.070], T), ("Foreign licence", [.102,.110,.039], T)]
mk = ["o", "s", "^", "o", "s", "^", "D"]
for (t, v_, c), q in zip(S, mk): a.plot(yr, np.array(v_)*100, color=c, marker=q, ms=3.8, lw=1.1, label=t, mfc="white" if t in ("Product innovation", "Formal training", "Exporter") else c)
a.set(xlim=(-.15, 2.15), ylim=(0, 69), xticks=yr); a.set_xticklabels(["2014", "2022", "2025"]); a.set_ylabel("Firms answering yes (%)"); lab(a, "b", "Capability and linkage items")
a.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=6.8, handlelength=1.5, labelspacing=.45, handletextpad=.4)
a = f.add_axes([.875, .30, .165, .50]); C = pd.read_csv("results/panel_corrected/v1/p0_correlations.csv", index_col=0).to_numpy(); L = ["Capability", "Upstream", "Export", "Website"]; M = np.ma.array(C, mask=np.triu(np.ones((4, 4)), 0).astype(bool))[1:, :3]
im = a.imshow(M, cmap="Blues", vmin=0, vmax=.45, aspect="equal")
for i in range(3):
    for j in range(i+1): a.text(j, i, f"{C[i+1, j]:.2f}", ha="center", va="center", color="white" if C[i+1, j] > .26 else K)
a.set_xticks(range(3)); a.set_xticklabels(L[:3], rotation=35, ha="right", rotation_mode="anchor"); a.set_yticks(range(3)); a.set_yticklabels(L[1:]); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]
f.text(.795, .907, "(c)", weight="bold", fontsize=9, va="bottom"); f.text(.795, .907, "       Correlations", va="bottom", fontsize=8)
save(f, "fig2_data")

# ---------------- helpers ----------------
def eb(ax, x, y, lo, hi, c, m="o", fill=True, horiz=True, ms=3.8):
    (ax.plot([lo, hi], [y, y], color=c, lw=1) if horiz else ax.plot([x, x], [lo, hi], color=c, lw=1)); ax.plot(x, y, m, color=c, ms=ms, mfc=c if fill else "white", mew=.9)

# ---------------- Fig 3: Study 1 ----------------
f, ax = plt.subplots(2, 2, figsize=(W, 5.1), gridspec_kw=dict(height_ratios=[1.3, 1], wspace=.12, hspace=.50))
H = pd.read_csv("results/table23_heterogeneity_multiple_testing.csv"); H = H[H.term == "SCI_internal"]; pooled = {"sales_growth": .0504, "emp_growth": .0258}
R_ = [("Firm size", None), ("Small (<20)", "1.0"), ("Medium (20–99)", "2.0"), ("Large (100+)", "3.0"), ("Sector", None), ("Manufacturing", "Manufacturing"), ("Services", "Services"), ("Region", None), ("Sub-Saharan Africa", "1"), ("East Asia & Pacific", "2"), ("Europe & Central Asia", "3"), ("Latin America & Caribbean", "4"), ("MENAAP", "5"), ("South Asia", "6")]
for k, (y, t) in enumerate([("sales_growth", "Capability and sales growth"), ("emp_growth", "Capability and employment growth")]):
    a = ax[0, k]; h = H[H.outcome == y]; a.axvline(0, color=G, lw=.6); a.axvline(pooled[y], color=O, lw=.9, ls=(0, (4, 2)))
    for i, (n_, g) in enumerate(R_):
        if g is None: continue
        r = h[h.group.astype(str) == g]; r = r[r.split == ("size" if "." in g else "sector_MS" if g[0].isalpha() else "region")].iloc[0]
        eb(a, r.coef, -i, r.coef-1.96*r.se, r.coef+1.96*r.se, B, fill=r.p_BH_all < .05)
    a.set_yticks([-i for i in range(len(R_))]); a.set_yticklabels([n_ for n_, _ in R_] if k == 0 else []); a.set_ylim(-13.7, .7); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False)
    if k == 0:
        for tl, (_, g) in zip(a.get_yticklabels(), R_): tl.set_weight("bold" if g is None else "normal")
    a.set_xlabel("Coefficient (95% CI)"); lab(a, "ab"[k], t)
ax[0, 0].legend(handles=[Line2D([], [], marker="o", ls="", color=B, ms=4, label="Adjusted p < 0.05"), Line2D([], [], marker="o", ls="", color=B, mfc="white", ms=4, label="Not significant"), Line2D([], [], color=O, ls=(0, (4, 2)), lw=.9, label="All firms")], loc="upper center", bbox_to_anchor=(1.06, -.155), ncol=3, handletextpad=.4)
D = pd.read_csv("results/table24_sequencing_tests.csv"); D = D[D.model.str.startswith("Split")]
for k, (y, t) in enumerate([("sales_growth", "Linkages and sales growth"), ("emp_growth", "Linkages and employment growth")]):
    a = ax[1, k]; a.axhline(0, color=G, lw=.6)
    for j, (e, c, m_) in enumerate([("SCI_supplier", O, "o"), ("SCI_customer", B, "s"), ("SCI_digital", G, "^")]):
        xs, ys = [], []
        for i, g in enumerate(["Low", "Medium", "High"]):
            r = D[(D.outcome == y) & (D.group == g) & (D.term == e)].iloc[0]; x_ = i+(j-1)*.17; a.plot([x_, x_], [r.coef-1.96*r.se, r.coef+1.96*r.se], color=c, lw=1); xs.append(x_); ys.append(r.coef)
        a.plot(xs, ys, color=c, lw=.7, alpha=.55); a.plot(xs, ys, m_, color=c, ms=4)
    a.set(xlim=(-.5, 2.5), ylim=(-.047, .053), xticks=[0, 1, 2]); a.set_xticklabels(["Low", "Medium", "High"]); a.set_xlabel("Internal capability (tercile)"); lab(a, "cd"[k], t)
    if k == 0: a.set_ylabel("Coefficient (95% CI)")
    else: a.set_yticklabels([])
ax[1, 0].legend(handles=[Line2D([], [], marker=m_, color=c, ms=4, lw=.9, label=l) for l, c, m_ in [("Upstream linkage", O, "o"), ("Export linkage", B, "s"), ("Basic digital adoption", G, "^")]], loc="upper center", bbox_to_anchor=(1.06, -.25), ncol=3)
save(f, "fig3_study1")

# ---------------- Fig 4: pay-off ----------------
f, ax = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw=dict(wspace=.48)); a = ax[0]; Q = pd.read_csv("results/table28_study1_without_india.csv"); Q = Q[Q.term.str.contains(":")]
rows = [(o_, e) for o_ in ("sales_growth", "emp_growth") for e in ("SCI_supplier", "SCI_customer", "SCI_digital")]; nm = {"SCI_supplier": "Upstream", "SCI_customer": "Export", "SCI_digital": "Digital"}
a.axvline(0, color=G, lw=.6); [a.axvline(d_, color=O, lw=.8, ls=(0, (3, 2))) for d_ in (.01, .02)]; yp = [0, -1, -2, -3.6, -4.6, -5.6]
for (o_, e), y in zip(rows, yp):
    for s_, dy, fl in (("All economies", .15, True), ("Without India", -.15, False)):
        r = Q[(Q["sample"] == s_) & (Q.outcome == o_) & (Q.term == "SCI_internal:"+e)].iloc[0]; eb(a, r.b, y+dy, r.lo, r.hi, B, fill=fl)
a.set_yticks(yp); a.set_yticklabels([nm[e] for _, e in rows]); a.set(ylim=(-6.1, 1.0), xlim=(-.06, .035), xlabel="Interaction with capability (95% CI)"); [a.text(-.02, yy, t_, weight="bold", fontsize=7.5, ha="right", va="center", transform=a.get_yaxis_transform()) for yy, t_ in ((.72, "Sales growth"), (-2.85, "Employment growth"))]; a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False); lab(a, "a", "Study 1: 181 economies")
a.legend(handles=[Line2D([], [], marker="o", color=B, ms=4, lw=1, label="All economies"), Line2D([], [], marker="o", color=B, mfc="white", ms=4, lw=1, label="Without India"), Line2D([], [], color=O, ls=(0, (3, 2)), lw=.8, label="Sizes tested")], loc="upper center", bbox_to_anchor=(.42, -.17), ncol=3, columnspacing=1, handletextpad=.4, handlelength=1.6)
a = ax[1]; Z = pd.read_csv("results/panel_corrected/c_confirmatory.csv"); a.axvspan(-.05, .05, color=B, alpha=.07, lw=0); [a.axvline(d_, color=G, lw=.7, ls=(0, (3, 2))) for d_ in (-.05, .05)]; a.axvline(0, color=G, lw=.6)
V = [("corrected process item", "Main measure", B, "o", True), ("planned (script 19)", "Planned", K, "s", True), ("without process item", "Without process item", O, "^", True), ("certification and training only", "Certification, training", T, "o", False)]; yp = [0, -1.15, -2.95, -4.1]; rw = [("sal", "CAPxUP"), ("sal", "CAPxEXP"), ("emp", "CAPxUP"), ("emp", "CAPxEXP")]
for (o_, t), y in zip(rw, yp):
    for k, (v_, _, c, m_, fl) in enumerate(V):
        r = Z[(Z.version == v_) & (Z.outcome == o_) & (Z.term == t)].iloc[0]; eb(a, r.b, y+.33-.22*k, r.b-1.96*r.se, r.b+1.96*r.se, c, m_, fl, ms=3.5)
a.set_yticks(yp); a.set_yticklabels(["Upstream", "Export"]*2); a.set(ylim=(-4.7, 1.05), xlim=(-.068, .068), xticks=[-.05, 0, .05], xlabel="Interaction with capability (SD, 95% CI)"); [a.text(-.02, yy, t_, weight="bold", fontsize=7.5, ha="right", va="center", transform=a.get_yaxis_transform()) for yy, t_ in ((.68, "Sales growth"), (-2.25, "Employment growth"))]; a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False); lab(a, "b", "Study 2: India panel")
a.legend(handles=[Line2D([], [], marker=m_, color=c, mfc=c if fl else "white", ms=4, lw=1, label=l) for _, l, c, m_, fl in V], loc="upper center", bbox_to_anchor=(.42, -.17), ncol=2, columnspacing=1, handletextpad=.4, handlelength=1.6)
save(f, "fig4_payoff")

# ---------------- Fig 5: entry ----------------
f, ax = plt.subplots(1, 2, figsize=(W, 2.45), gridspec_kw=dict(wspace=.52)); S_ = pd.read_csv("results/panel_corrected/c_sequencing.csv"); two = [("corrected process item", "Main measure", B, True, .14), ("certification and training only", "Certification and training only", T, False, -.14)]
def draw(a, its, sc, xl):
    a.axvline(0, color=G, lw=.6)
    for i, (key, _) in enumerate(its):
        for v_, _, c, fl, dy in two: r = S_[(S_.version == v_) & S_.path.str.startswith(key)].iloc[0]; eb(a, r.b*sc, -i+dy, r.lo*sc, r.hi*sc, c, "o", fl)
    a.set_yticks([-i for i in range(len(its))]); a.set_yticklabels([t for _, t in its]); a.set_ylim(-len(its)+.45, .55); a.set_xlabel(xl); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False)
draw(ax[0], [("CAP -> later UP", "Capability → later upstream"), ("UP -> later CAP", "Upstream → later capability"), ("CAP -> later EXP", "Capability → later export"), ("EXP -> later CAP", "Export → later capability")], 1, "Path coefficient (SD, 95% CI)"); lab(ax[0], "a", "Which comes first?")
draw(ax[1], [("CAP -> start exporting", "Exporting"), ("CAP -> start foreign inputs", "Foreign inputs"), ("CAP -> start foreign licence", "Foreign licence")], 100, "Change in probability (points, 95% CI)"); lab(ax[1], "b", "Forming a new linkage")
ax[0].legend(handles=[Line2D([], [], marker="o", color=c, mfc=c if fl else "white", ms=4, lw=1, label=l) for _, l, c, fl, _ in two], loc="upper center", bbox_to_anchor=(1.0, -.24), ncol=2)
save(f, "fig5_entry"); print("saved to", OUT)
