"""Study 3, step 0: unpack the World Bank panel files and list what each contains.

Reports only data availability (survey years, re-interviewed firms, question
coverage and labels). It computes no association between any two study variables,
so it can be run before the analysis plan is fixed.

Usage: python code/23_study3_inventory.py
"""
import io, re, sys, warnings, zipfile
from pathlib import Path
import pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT, RES = ROOT / "data" / "panels", ROOT / "results" / "study3"
SRC = [Path(a) for a in sys.argv[1:]] or [Path.home() / "Downloads", ROOT / "data"]
KEYS = ["b8","l10","d3b","d3c","d12a","d12b","e6","k3f","c22b","l1","l2","d2","n3",
        "b5","b2b","a4a","a4b","a6a","h1","h5","wt","wmedian"]
CORE = ["b8","l10","d12b","d3b","d3c","l1"]

def clean(s): return re.sub(r'[<>:"/\\|?*]', "_", s).strip(" .")

def economy(name):
    s = name.replace("WBES-Panel_", "").split("_2")[0].split("_1")[0]
    return clean(re.sub(r"\d{4}(_Data)?$", "", s.replace("_Data", "")))

BAD = []

def save(z, i, eco):
    """Write one .dta; a damaged member is recorded and skipped, never half-written."""
    p = OUT / eco / clean(i.filename.replace("\\", "/").split("/")[-1])
    if p.exists() and p.stat().st_size == i.file_size: return 1
    try: data = z.read(i)
    except Exception as e:
        BAD.append(f"{eco}: {p.name} ({type(e).__name__})"); return 0
    if p.exists(): return 1            # keep the copy already saved
    p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data); return 1

def unpack(z, items, eco, depth=0):
    """Loose .dta files first, then nested zips."""
    n, items = 0, [i for i in items if not i.is_dir() and "/._" not in "/" + i.filename]
    for i in items:
        if i.filename.lower().endswith(".dta"): n += save(z, i, eco)
    for i in items:
        if i.filename.lower().endswith(".zip") and depth < 4:
            try: q = zipfile.ZipFile(io.BytesIO(z.read(i)))
            except Exception as e:
                BAD.append(f"{eco}: {i.filename.split('/')[-1]} ({type(e).__name__})"); continue
            n += unpack(q, q.infolist(), eco, depth + 1)
    return n

def extract_all():
    seen, none = set(), []
    for d in SRC:
        for f in sorted(d.glob("assets-download*.zip")):
            with zipfile.ZipFile(f) as z:
                tops = {}
                for i in z.infolist():
                    tops.setdefault(i.filename.replace("\\", "/").split("/")[0], []).append(i)
                for t, items in tops.items():
                    if "India" in t or "Documentation" in t or t in seen: continue
                    seen.add(t)
                    if not unpack(z, items, economy(t)): none.append(t)
    print(f"packages unpacked: {len(seen)} | packages with no usable .dta: {none or 'none'}")
    print("damaged copies skipped:", BAD or "none")

def num(s): return pd.to_numeric(s, errors="coerce")

def inspect(f):
    with pd.io.stata.StataReader(f) as r: lab = r.variable_labels()
    low = {k.lower(): k for k in lab}
    alias = {k: [low[c] for c in low if re.fullmatch(r"(_\d{4})*_?" + k, c)] for k in KEYS}
    idc = [low[c] for c in low if re.search(r"panel_?id|id_?panel|^idstd$|^id$|^eec_id$", c)]
    yrc = [low[c] for c in ["year", "a14y", "survey_year", "wave"] if c in low]
    use = list(dict.fromkeys(idc + yrc + sum(alias.values(), [])))
    d = pd.read_stata(f, columns=use, convert_categoricals=False)
    row = {"economy": f.parent.name, "file": f.name, "rows": len(d), "note": ""}
    labels = [{"economy": row["economy"], "file": f.name, "key": k, "variable": c, "label": lab[c]}
              for k in KEYS for c in alias[k]]
    if not yrc: return dict(row, note="NO YEAR; id columns " + ",".join(idc)), [], labels
    d["_y"] = num(d[yrc[0]])
    best, nbest = None, 0
    for c in idc:
        s = d[c].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        s = s.where(d[c].notna() & ~s.isin(["", "nan", ".", "0", "-9"]) & ~s.str.startswith("-"))
        g = d.assign(_i=s).dropna(subset=["_i", "_y"])
        n = int((g.groupby("_i")._y.nunique() > 1).sum())
        if n > nbest: best, nbest = s, n; row["id"] = c
    yrs = sorted(d._y.dropna().unique())
    row["waves"] = "+".join(str(int(y)) for y in yrs)
    row["repeat_firms"] = nbest
    val = {k: pd.concat([num(d[c]) >= 0 for c in alias[k]], axis=1).any(axis=1)
           if alias[k] else pd.Series(False, index=d.index) for k in KEYS}
    cov = []
    for y in yrs:
        m = d._y == y
        cov.append(dict(economy=row["economy"], file=f.name, year=int(y), n=int(m.sum()),
                        **{k: round(100 * val[k][m].mean()) for k in KEYS}))
    row["absent"] = " ".join(k for k in KEYS if not alias[k])
    if best is None:
        row["note"] = "NO REPEATED ID; id columns " + ",".join(idc); return row, cov, labels
    g = pd.DataFrame({"i": best, "y": d._y, **val}).dropna(subset=["i", "y"]).sort_values(["i", "y"])
    row["dup_id_year"] = int(g.duplicated(["i", "y"]).sum())
    g = g.drop_duplicates(["i", "y"], keep=False)
    nx = g.groupby("i").shift(-1)
    b = lambda s: s.fillna(False).astype(bool)
    emp, sale = g.l1 & b(nx.l1), g.d2 & b(nx.d2)
    cap, up, down = g.b8 & g.l10, g.d12b | g.d12a, g.d3b & g.d3c
    row["pairs"] = int(nx.y.notna().sum())
    row["pairs_cap_emp"] = int((emp & cap).sum())
    row["pairs_payoff_up"] = int((emp & cap & up).sum())
    row["pairs_payoff_down"] = int((emp & cap & down).sum())
    row["pairs_sales_down"] = int((sale & cap & down).sum())
    row["pairs_entry_down"] = int((cap & down & b(nx.d3b) & b(nx.d3c)).sum())
    row["pairs_entry_up"] = int((cap & up & (b(nx.d12b) | b(nx.d12a))).sum())
    return row, cov, labels

if __name__ == "__main__":
    extract_all(); RES.mkdir(parents=True, exist_ok=True)
    R, C, L = [], [], []
    files = sorted(OUT.glob("*/*.dta"))
    for f in files:
        try: r, c, l = inspect(f)
        except Exception as e: r, c, l = {"economy": f.parent.name, "file": f.name, "note": f"ERROR {type(e).__name__}: {e}"[:150]}, [], []
        R.append(r); C += c; L += l
    T = pd.DataFrame(R)
    for c in ["repeat_firms","pairs","pairs_cap_emp","pairs_payoff_up","pairs_payoff_down","pairs_sales_down","pairs_entry_down","pairs_entry_up","dup_id_year"]:
        T[c] = T[c].fillna(0).astype(int) if c in T else 0
    for c in ["waves","absent","id","note"]: T[c] = T[c].fillna("") if c in T else ""
    T.to_csv(RES / "inventory.csv", index=False)
    pd.DataFrame(C).to_csv(RES / "inventory_coverage.csv", index=False)
    pd.DataFrame(L).to_csv(RES / "inventory_labels.csv", index=False)
    print(f"files read: {len(files)} | economies: {T.economy.nunique()}\n")
    print("economy | waves | refirms | pairs | cap+emp | payUp | payDown | salesDown | entDown | entUp | dup | id | absent | note")
    for r in T.sort_values("pairs_cap_emp", ascending=False).itertuples():
        print(" | ".join(map(str, [r.economy, r.waves, r.repeat_firms, r.pairs, r.pairs_cap_emp, r.pairs_payoff_up, r.pairs_payoff_down,
              r.pairs_sales_down, r.pairs_entry_down, r.pairs_entry_up, r.dup_id_year, r.id, r.absent, r.note])))
    S = T.sort_values("pairs", ascending=False).drop_duplicates("economy")
    print("\nTOTAL one file per economy:", S[["repeat_firms","pairs","pairs_cap_emp","pairs_payoff_up","pairs_payoff_down","pairs_sales_down","pairs_entry_down","pairs_entry_up"]].sum().to_dict())
    for m in (30, 50, 100, 200): print(f"economies with >= {m} usable pairs:", int((S.pairs_cap_emp >= m).sum()))
    if L:
        q = pd.DataFrame(L); q = q[q.key.isin(CORE + ["e6", "k3f", "d12a"])]
        q["label"] = q.label.str.lower().str.replace(r"[^a-z0-9% ]", "", regex=True).str.strip()
        print("\nquestion wording variants (number of files)")
        for (k, v, t), n in q.groupby(["key", "variable", "label"]).size().sort_values(ascending=False).groupby(level=0, sort=False).head(6).sort_index().items():
            print(f"  {k} [{v}] x{n}: {t[:90]}")
