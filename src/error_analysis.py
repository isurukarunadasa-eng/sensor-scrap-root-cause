"""
error_analysis.py -- where does each method go wrong, and is the gap real?

Scores the baseline (engineering rules) and the improved method (Random Forest) on the
held-out test set and reports:
  1. Confusion matrices for both methods (counts, saved as CSV and PNG).
  2. Review-flag check: accuracy of the Random Forest on units the pipeline would flag
     for human review (confidence < 0.50 or the two methods disagree) versus the rest.
     A useful flag has LOWER accuracy on the flagged units.
  3. Confidence check: accuracy of the Random Forest by confidence band.
  4. Disagreements: where the two methods differ, who was right.
  5. Bootstrap by PO: resample whole POs with replacement and recompute macro F1 for
     both methods, giving a 95% interval for the difference (improved minus baseline).

Note: the eeprom_integrity review rule used on uploaded reports needs the tester flags,
which are not stored in test_units.csv, so it is not part of this offline check.

Usage (repository root)
-----------------------
    py src/error_analysis.py --test-units data/processed/test_units.csv --test-features data/processed/test_features.csv --model models/defect_classifier.joblib --out-dir reports/error_analysis
"""
import argparse
import csv
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rules_baseline  # noqa: E402

LOW_CONFIDENCE = 0.50
BANDS = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0001]


def load(test_units, test_features, model_path):
    feats = pd.read_csv(test_features)
    y = feats["model_target"].astype(str).to_numpy()
    po = feats["PO"].astype(str).to_numpy()
    model = joblib.load(model_path)
    cols = list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else \
        [c for c in feats.columns if c not in ("PO", "model_target")]
    proba = model.predict_proba(feats[cols])
    classes = [str(c) for c in model.classes_]
    ml = np.array([classes[i] for i in proba.argmax(axis=1)])
    conf = proba.max(axis=1)
    with open(test_units, encoding="latin-1") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(feats):
        raise SystemExit(f"test_units has {len(rows)} rows, test_features has {len(feats)}")
    base = np.array([rules_baseline.classify_unit(
        {k: ("" if v is None else str(v)) for k, v in r.items()})[0] for r in rows])
    flagged = np.array([(r.get("flagged_params") or "") for r in rows])
    return y, po, ml, conf, base, sorted(set(y) | set(ml) | set(base)), flagged


def confusion(y, pred, labels):
    return pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="predicted")
                       ).reindex(index=labels, columns=labels, fill_value=0)


def save_heatmap(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(len(cm.columns)), cm.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(cm.index)), cm.index)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm.values[i, j]
            if v:
                ax.text(j, i, str(v), ha="center", va="center",
                        color="white" if v > cm.values.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bootstrap(y, po, ml, base, n_boot, seed):
    rng = np.random.default_rng(seed)
    pos = np.unique(po)
    idx_by_po = {p: np.where(po == p)[0] for p in pos}
    diffs, f_ml, f_base = [], [], []
    for _ in range(n_boot):
        pick = rng.choice(pos, size=len(pos), replace=True)
        idx = np.concatenate([idx_by_po[p] for p in pick])
        a = f1_score(y[idx], ml[idx], average="macro", zero_division=0)
        b = f1_score(y[idx], base[idx], average="macro", zero_division=0)
        f_ml.append(a)
        f_base.append(b)
        diffs.append(a - b)
    return np.array(diffs), np.array(f_ml), np.array(f_base)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-units", required=True)
    ap.add_argument("--test-features", required=True)
    ap.add_argument("--model", default="models/defect_classifier.joblib")
    ap.add_argument("--out-dir", default="reports/error_analysis")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    y, po, ml, conf, base, labels, flagged = load(args.test_units, args.test_features, args.model)
    n = len(y)
    out = []
    P = out.append

    P(f"Test set: {n} units, {len(set(po))} POs. Classes: {', '.join(labels)}\n")
    P("HEADLINE (same units for both methods)")
    for name, pred in (("Baseline (rules)", base), ("Improved (Random Forest)", ml)):
        P(f"  {name:<26} macro F1 {f1_score(y, pred, average='macro', zero_division=0):.3f}"
          f"   accuracy {accuracy_score(y, pred):.1%}")

    # 1. confusion matrices
    for name, pred, fn in (("Baseline", base, "baseline"), ("Random Forest", ml, "random_forest")):
        cm = confusion(y, pred, labels)
        cm.to_csv(os.path.join(args.out_dir, f"confusion_{fn}.csv"))
        save_heatmap(cm, f"{name}: true vs predicted (test set)",
                     os.path.join(args.out_dir, f"confusion_{fn}.png"))
        P(f"\nCONFUSION MATRIX: {name} (rows = true, columns = predicted)")
        P(cm.to_string())
        P("  Largest confusions:")
        pairs = [(cm.index[i], cm.columns[j], int(cm.values[i, j]))
                 for i in range(len(labels)) for j in range(len(labels))
                 if i != j and cm.values[i, j] > 0]
        for t, p_, c in sorted(pairs, key=lambda x: -x[2])[:5]:
            P(f"    {c:>4} x  true {t}  ->  predicted {p_}")

    # 2. review flag
    agree = ml == base
    review = (conf < LOW_CONFIDENCE) | ~agree
    P("\nREVIEW FLAG (confidence < 0.50 or the two methods disagree), Random Forest accuracy")
    for lab, m in (("flagged for review", review), ("not flagged", ~review)):
        if m.sum():
            P(f"  {lab:<20} n={int(m.sum()):>4}   accuracy {accuracy_score(y[m], ml[m]):.1%}")
    P("  A useful flag has clearly lower accuracy on the flagged units. "
      f"Share of all errors caught by the flag: "
      f"{(review & (ml != y)).sum()}/{(ml != y).sum()}")

    # 3. confidence bands
    P("\nCONFIDENCE BANDS (Random Forest)")
    band = pd.cut(conf, BANDS, right=False)
    for b, g in pd.Series(np.arange(n)).groupby(band, observed=True):
        i = g.values
        P(f"  {str(b):<14} n={len(i):>4}   accuracy {accuracy_score(y[i], ml[i]):.1%}")

    # 3b. by tester-flag type (uses flagged_params stored in test_units.csv)
    def flag_group(s):
        ps = [p for p in s.split(";") if p]
        if not ps:
            return "no flag recorded"
        e = [p.startswith("eeprom_integrity") for p in ps]
        return "eeprom_integrity only" if all(e) else ("eeprom_integrity + other" if any(e)
                                                        else "no eeprom flag (measurement flags)")
    grp = np.array([flag_group(s) for s in flagged])
    P("\nBY TESTER-FLAG TYPE (flags as recorded by the tester on each unit)")
    for g in ["eeprom_integrity only", "eeprom_integrity + other",
              "no eeprom flag (measurement flags)", "no flag recorded"]:
        m = grp == g
        if m.sum():
            P(f"  {g:<36} n={int(m.sum()):>4}   RF accuracy {accuracy_score(y[m], ml[m]):.1%}"
              f"   baseline accuracy {accuracy_score(y[m], base[m]):.1%}")
    eo = grp == "eeprom_integrity only"
    if eo.sum():
        P("  True family of the eeprom_integrity-only test units: " + ", ".join(
            f"{k} {v}" for k, v in pd.Series(y[eo]).value_counts().items()))
        P("  Review rule check: if every eeprom_integrity-only unit is sent to review, "
          f"{int((eo | review).sum())} of {n} units ({(eo | review).mean():.0%}) are flagged, "
          f"catching {int(((eo | review) & (ml != y)).sum())} of {int((ml != y).sum())} Random Forest errors.")

    # 4. disagreements
    d = ~agree
    P(f"\nDISAGREEMENTS: the two methods differ on {int(d.sum())} of {n} units")
    if d.sum():
        ml_ok, b_ok = (ml == y) & d, (base == y) & d
        P(f"  Random Forest right: {int(ml_ok.sum())}   Baseline right: {int(b_ok.sum())}"
          f"   both wrong: {int((d & (ml != y) & (base != y)).sum())}")

    # 5. bootstrap by PO
    diffs, f_ml, f_base = bootstrap(y, po, ml, base, args.n_boot, args.seed)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    P(f"\nBOOTSTRAP BY PO ({args.n_boot} resamples of whole POs, seed {args.seed})")
    P(f"  Random Forest macro F1: {np.percentile(f_ml, 2.5):.3f} to {np.percentile(f_ml, 97.5):.3f}")
    P(f"  Baseline macro F1     : {np.percentile(f_base, 2.5):.3f} to {np.percentile(f_base, 97.5):.3f}")
    P(f"  Difference (RF minus baseline): mean {diffs.mean():+.3f}, 95% interval [{lo:+.3f}, {hi:+.3f}]")
    P(f"  Share of resamples where the Random Forest is ahead: {(diffs > 0).mean():.1%}")
    P("  If the interval includes 0, the gap is not reliably different from chance on this test set.")

    text = "\n".join(out)
    print(text)
    with open(os.path.join(args.out_dir, "error_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\nSaved to {args.out_dir}/")


if __name__ == "__main__":
    main()
