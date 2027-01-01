"""Study 3, step 0b: confirm that every required panel file is present and sound.

This is a data check only. It reads each file in full and compares it with the
list of packages selected on the World Bank portal. No results are computed.

Usage: python code/24_verify_downloads.py
"""
import importlib.util, sys, unicodedata, warnings
from pathlib import Path
import pandas as pd
warnings.filterwarnings("ignore")
here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("inventory", here / "23_study3_inventory.py")
inv = importlib.util.module_from_spec(spec); spec.loader.exec_module(inv)

# economy | newest survey year named on the portal (India is already held from Study 2)
EXPECTED = """
    Afghanistan|2025; Albania|2025; Angola|2010; Argentina|2026; Armenia|2019;
    Austria|2025; Azerbaijan|2024; Bangladesh|2022; Belarus|2018; Belgium|2025;
    Benin|2024; Bhutan|2024; Bolivia|2025; Bosnia and Herzegovina|2023; Botswana|2006;
    Brazil|2025; Bulgaria|2023; Burkina Faso|2024; Burundi|2025; Cabo Verde|2024;
    Cambodia|2023; Cameroon|2024; Chad|2023; Chile|2025; China|2024;
    Colombia|2023; Congo, Dem. Rep|2024; Congo, Rep|2024; Costa Rica|2023; Croatia|2019;
    Cyprus|2024; Czech Republic|2019; Czech Republic|2025; Côte d'Ivoire|2023; Denmark|2025;
    Dominican Republic|2025; Ecuador|2024; Egypt, Arab Rep|2025; El Salvador|2023; Estonia|2019;
    Ethiopia|2025; Fiji|2025; Finland|2025; Gambia, The|2023; Georgia|2023;
    Germany|2025; Ghana|2023; Greece|2023; Guatemala|2025; Guinea|2025;
    Honduras|2016; Hungary|2023; Indonesia|2015; Iraq|2022; Ireland|2024;
    Israel|2024; Italy|2024; Jordan|2024; Kazakhstan|2019; Kenya|2025;
    Kosovo|2025; Kyrgyz Republic|2023; Lao PDR|2024; Latvia|2024; Lebanon|2019;
    Lesotho|2023; Liberia|2025; Lithuania|2025; Luxembourg|2026; Malawi|2014;
    Malaysia|2024; Mali|2024; Malta|2024; Mauritania|2025; Mauritius|2023;
    Mexico|2023; Moldova|2019; Mongolia|2025; Montenegro|2023; Morocco|2023;
    Mozambique|2025; Myanmar|2016; Nepal|2023; Netherlands|2025; Nicaragua|2016;
    Niger|2025; Nigeria|2014; North Macedonia|2019; Pakistan|2022; Panama|2025;
    Papua New Guinea|2024; Paraguay|2023; Peru|2023; Philippines|2023; Poland|2024;
    Portugal|2023; Romania|2023; Russia|2019; Rwanda|2023; Samoa|2023;
    Saudi Arabia|2025; Senegal|2024; Serbia|2024; Sierra Leone|2023; Slovak Republic|2024;
    Slovenia|2024; Solomon Islands|2025; South Africa|2020; South Sudan|2024; Spain|2024;
    Sri Lanka|2025; Suriname|2025; Sweden|2024; Tajikistan|2019; Tanzania|2013;
    Thailand|2025; Timor-Leste|2021; Togo|2023; Tonga|2024; Tunisia|2024;
    Turkiye|2024; Uganda|2025; Ukraine|2019; Uruguay|2024; Uzbekistan|2019;
    Vanuatu|2023; Venezuela|2010; Vietnam|2023; West Bank and Gaza|2023; Yemen, Rep|2013;
    Zambia|2019; Zimbabwe|2016;
"""
NEED = ["b8", "l10", "d3b", "d3c", "d12b", "l1", "d2"]   # every economy must have these
norm = lambda s: unicodedata.normalize("NFC", s)

def main():
    want = [(norm(a.strip()), int(y)) for a, y in
            (x.split("|") for x in EXPECTED.replace("\n", " ").split(";") if x.strip())]
    inv.extract_all()
    have = {}
    for f in sorted(inv.OUT.glob("*/*.dta")): have.setdefault(norm(f.parent.name), []).append(f)
    ok, missing, damaged, review, done = 0, [], [], [], set()
    info = {}
    for eco, files in have.items():
        for f in files:
            try:
                n = len(pd.read_stata(f, convert_categoricals=False))        # full read
                r, _, _ = inv.inspect(f); r["n"] = n
                ys = [int(y) for y in r.get("waves", "").split("+") if y]
                info[f] = (r, max(ys) if ys else None)
            except Exception as e: info[f] = (None, f"{type(e).__name__}: {e}"[:90])
    for eco, y in want:
        fs = [f for f in have.get(eco, []) if f not in done]
        if not fs: missing.append(f"{eco} {y}"); continue
        good = [f for f in fs if info[f][0]]
        if not good:
            damaged.append(f"{eco} {y}: {info[fs[0]][1]}"); done.add(fs[0]); continue
        f = min(good, key=lambda g: abs((info[g][1] or 0) - y)); done.add(f); r, top = info[f]
        why = []
        if top is None: why.append("no survey year")
        elif abs(top - y) > 1: why.append(f"newest survey is {top}, portal says {y}")
        if len(r.get("waves", "").split("+")) < 2: why.append("only one survey year")
        if not r.get("repeat_firms"): why.append("no firm ID linking years")
        gone = [k for k in NEED if k in r.get("absent", "").split()]
        if gone: why.append("missing questions " + ",".join(gone))
        if why: review.append(f"{eco} ({f.name}): " + "; ".join(why))
        else: ok += 1
    extra = [f"{f.parent.name}/{f.name}" for f in info if f not in done]
    print(f"\nEXPECTED {len(want)} | PASS {ok} | MISSING {len(missing)} | DAMAGED {len(damaged)} | NEEDS REVIEW {len(review)}")
    for t, L in [("MISSING", missing), ("DAMAGED", damaged), ("NEEDS REVIEW", review), ("EXTRA FILES", extra)]:
        if L: print(f"\n{t}"); [print("  ", x) for x in L]
    india = sorted((inv.ROOT / "data").glob("**/India_2014_2022_2025.dta"))
    print("\nIndia panel (Study 2):", "present" if india else "NOT FOUND")
    print("\nALL FILES PRESENT AND READABLE" if not missing and not damaged else "\nNOT COMPLETE: download the files listed above")

if __name__ == "__main__": main()
