"""
check_eeprom_flag.py -- what does the eeprom_integrity column tell us, and would using it
as a model feature be legitimate or circular?

The Random Forest never sees eeprom_integrity (flag-style columns are excluded from the
features). But parser.py's labeling rules USE it: a unit is labeled Coil or ASIC / EEPROM
only if eeprom_integrity is flagged on it, and when the FAR text names a code ("Eeprom
7015 - Coil damage") the unit must carry exactly that code. So before adding the column as
a feature we need to know how much of its predictive power is just the labeling rule
talking back to us.

This script does NOT change the pipeline. It re-runs parser.build_labeled_units with a
read-only hook that copies the tester's eeprom_integrity value onto each labeled unit,
then reports:

  A. Per defect family: how many labeled units have eeprom_integrity flagged (a family
     where this is ~100% by construction cannot show real evidence).
  B. Per eeprom code: how the labeled units split across families (code purity). A pure
     code is the engineers' own code -> cause table, a legitimate tester signal, but one
     the labels were partly built from.
  C. Units flagged ONLY by eeprom_integrity (no other flag, the "blank serial" type seen
     in the demo): which families they were labeled as.
  D. All tester-flagged units in the same files, labeled or not: how many carry the
     eeprom_integrity flag. This is the population the model meets at inference.

Usage (repository root; same inputs as the parser run that produced the labels)
-----------------------------------------------------------------------------
    py src/check_eeprom_flag.py --matched-rows data/processed/usable_far_rows_all.csv --po-dir data/raw/po_reports --ft-dir data/raw/ft_exports --out reports/eeprom_flag_check.txt
"""
import argparse
import os
import sys
from collections import Counter, defaultdict

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import consolidate_categories as cc  # noqa: E402
import parser as ftparser  # noqa: E402

EEPROM = "eeprom_integrity []"
POP = {}  # path -> list of (has_eeprom_flag, has_other_flag) per flagged unit


def code_str(v):
    try:
        f = float(v)
        return str(int(f)) if f == int(f) else str(f)
    except (TypeError, ValueError):
        return "blank" if v in (None, "") else str(v)


def install_hook():
    original = ftparser.load_po_file

    def hooked(path):
        parsed = original(path)
        # read-only copy of the tester code; a param name without the " []" suffix is
        # carried onto each labeled row by the parser, a flag-style name is not
        parsed["params"]["EEPROM_CODE"] = list(parsed["params"].get(EEPROM, []))
        if path not in POP:
            units = []
            for i in ftparser.flagged_unit_indices(parsed):
                fl = [p for p, f in parsed["flags"].items() if i < len(f) and f[i]]
                units.append((any(p.startswith("eeprom_integrity") for p in fl),
                              any(not p.startswith("eeprom_integrity") for p in fl)))
            POP[path] = units
        return parsed

    ftparser.load_po_file = hooked


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matched-rows", required=True)
    ap.add_argument("--po-dir", required=True)
    ap.add_argument("--ft-dir", default=None)
    ap.add_argument("--out", default="reports/eeprom_flag_check.txt")
    args = ap.parse_args()

    install_hook()
    rows, *_ = ftparser.build_labeled_units(args.matched_rows, args.po_dir, args.ft_dir)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No labeled rows produced.")
    df["family"] = df["root_cause_category"].fillna("").map(cc.classify)
    df["has_eeprom_flag"] = df["flagged_params"].fillna("").str.contains("eeprom_integrity")
    df["only_eeprom"] = df["flagged_params"].fillna("").map(
        lambda s: bool(s) and all(p.startswith("eeprom_integrity") for p in s.split(";") if p))
    df["code"] = df["EEPROM_CODE"].map(code_str)
    # the tester stores 1 when the EEPROM check passed; any other value is an error code
    df["code_is_error"] = df["code"].map(lambda c: c not in ("1", "blank"))

    out = []
    P = out.append
    P(f"Labeled units: {len(df)} from {df['PO'].nunique()} POs\n")

    P("A. eeprom_integrity flagged, per defect family")
    a = df.groupby("family").agg(units=("family", "size"), flagged=("has_eeprom_flag", "sum"))
    a["share"] = (a["flagged"] / a["units"]).map("{:.0%}".format)
    P(a.sort_values("units", ascending=False).to_string())
    P("  A family at ~100% is selected by that flag in parser.py, so the flag cannot be "
      "independent evidence for it.\n")

    P("B. Labeled units by eeprom code (error codes only), top codes and their family split")
    b = df[df["has_eeprom_flag"] & df["code_is_error"]]
    for code, g in sorted(b.groupby("code"), key=lambda kv: -len(kv[1]))[:12]:
        top = g["family"].value_counts()
        P(f"  code {code:>6}  n={len(g):>4}  " + ", ".join(
            f"{fam} {cnt / len(g):.0%}" for fam, cnt in top.head(3).items()))
    P("  A code that maps almost purely to one family is the engineers' own code -> cause "
      "table. Real tester output, but the FAR labels were partly written from it.\n")

    P("C. Labeled units flagged ONLY by eeprom_integrity (the blank-serial type)")
    c = df[df["only_eeprom"]]
    P(f"  n={len(c)}; family split: " + (", ".join(
        f"{k} {v}" for k, v in c["family"].value_counts().items()) or "none"))
    blank = (df["unique_number"].isna() | (df["unique_number"].astype(str).str.strip() == "")).sum() \
        if "unique_number" in df else 0
    P(f"  labeled units with a blank serial number: {blank}\n")

    P("D. All tester-flagged units in the same FT files (labeled or not)")
    allu = [u for lst in POP.values() for u in lst]
    n = len(allu)
    e = sum(1 for u in allu if u[0])
    eo = sum(1 for u in allu if u[0] and not u[1])
    P(f"  flagged units: {n}; with eeprom_integrity flag: {e} ({e / n:.0%}); "
      f"eeprom_integrity as the ONLY flag: {eo} ({eo / n:.0%})")
    lab = len(df)
    P(f"  labeled units: {lab} ({lab / n:.0%} of flagged units in these files)\n")

    text = "\n".join(out)
    print(text)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
