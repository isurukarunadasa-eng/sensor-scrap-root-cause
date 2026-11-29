"""
experiment_eeprom_code.py -- does the tester's eeprom_integrity ERROR CODE help the
Random Forest, once the circularity in the labels is controlled for?

Why a guard is needed
---------------------
parser.py labels a unit Coil or ASIC / EEPROM only if eeprom_integrity is flagged on it,
and when the FAR text names a code ("Eeprom 7026 - ferrite crack") the unit must carry
exactly that code. For those rows the label was built from the code, so a model that
reads the code looks good by reading the labeling rule back. The fair test is on units
whose FAR text does NOT name a code: the label then comes from the engineers' diagnosis,
and the code is an independent tester observation.

This is an EXPERIMENT. It changes no pipeline file, model or frozen number. It re-runs the
parser's labeling with a read-only hook to recover each unit's code, joins the codes onto
train_units.csv / test_units.csv, and compares four arms with identical settings:

  A  control          : existing features, trained on all train rows
  B  + code           : existing features + code features, all train rows
  C  control, code-free train rows only
  D  + code, code-free train rows only

Each arm is scored on (1) the whole test set and (2) the code-free test units only (the
fair subset), and on the eeprom_integrity-only units, over several random seeds.

Usage (repository root, same inputs as the parser run behind the labels)
------------------------------------------------------------------------
    py src/experiment_eeprom_code.py --matched-rows data/processed/usable_far_rows_all.csv --po-dir data/raw/po_reports --ft-dir data/raw/ft_exports --train data/processed/train_units.csv --test data/processed/test_units.csv --model models/defect_classifier.joblib --out reports/eeprom_code_experiment.txt
"""
import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as ftfeatures  # noqa: E402
import parser as ftparser  # noqa: E402

EEPROM = "eeprom_integrity []"
MIN_CODE_COUNT = 10  # codes seen fewer times in train share one "other error code" bucket


def norm(v):
    return "" if v is None else str(v)


def code_str(v):
    try:
        f = float(v)
        return str(int(f)) if f == int(f) else str(f)
    except (TypeError, ValueError):
        return "blank"


def recover_codes(matched, po_dir, ft_dir):
    """Re-run the labeling with a read-only hook that carries the tester's eeprom code
    onto each labeled row (a param name without ' []' is copied by the parser)."""
    original = ftparser.load_po_file

    def hooked(path):
        parsed = original(path)
        parsed["params"]["EEPROM_CODE"] = list(parsed["params"].get(EEPROM, []))
        return parsed

    ftparser.load_po_file = hooked
    try:
        rows, *_ = ftparser.build_labeled_units(matched, po_dir, ft_dir)
    finally:
        ftparser.load_po_file = original
    return rows


def read_rows(path):
    with open(path, encoding="latin-1") as f:
        r = csv.DictReader(f)
        return list(r), list(r.fieldnames)


# Free-text and label columns are left out of the join key: the pipeline re-reads and
# re-writes them with different encodings (latin-1 in, utf-8 out), so a narrative with a
# degree sign or dash differs between the in-memory and on-disk copies of the same unit.
TEXT_COLS = {"root_cause_category", "root_cause_narrative", "defect_family", "model_target",
             "EEPROM_CODE"}


def attach_codes(split_rows, split_cols, code_rows):
    """Match each train/test row to a re-parsed labeled row by its measurement content."""
    common = [c for c in split_cols if c in code_rows[0] and c not in TEXT_COLS]
    index = defaultdict(list)
    for r in code_rows:
        index[tuple(norm(r.get(c)) for c in common)].append(code_str(r.get("EEPROM_CODE")))
    codes, miss, ambiguous = [], 0, 0
    for r in split_rows:
        hit = index.get(tuple(norm(r.get(c)) for c in common))
        if not hit:
            codes.append(None)
            miss += 1
            if miss <= 3:
                print(f"  unmatched row: PO {r.get('PO')}, source_file {r.get('source_file')}, "
                      f"CC_reference {r.get('CC_reference')}")
        else:
            if len(set(hit)) > 1:
                ambiguous += 1
            codes.append(hit[0])
    return codes, miss, ambiguous


def code_matrix(codes, vocab):
    cols = [f"code_{c}" for c in vocab] + ["code_other_error", "code_is_error"]
    M = np.zeros((len(codes), len(cols)))
    for i, c in enumerate(codes):
        if c in vocab:
            M[i, vocab.index(c)] = 1
        elif c not in ("1", "blank", None):
            M[i, len(vocab)] = 1
        M[i, len(vocab) + 1] = 1 if c not in ("1", "blank", None) else 0
    return M, cols


def is_eeprom_only(fp):
    ps = [p for p in (fp or "").split(";") if p]
    return bool(ps) and all(p.startswith("eeprom_integrity") for p in ps)


def metrics(y, pred):
    return (f1_score(y, pred, average="macro", zero_division=0), accuracy_score(y, pred))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matched-rows", required=True)
    ap.add_argument("--po-dir", required=True)
    ap.add_argument("--ft-dir", default=None)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--model", required=True, help="existing model: its hyperparameters are reused")
    ap.add_argument("--out", default="reports/eeprom_code_experiment.txt")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--allow-unmatched", action="store_true",
                    help="drop train/test rows that cannot be matched instead of stopping")
    args = ap.parse_args()

    code_rows = recover_codes(args.matched_rows, args.po_dir, args.ft_dir)
    tr_rows, tr_cols = read_rows(args.train)
    te_rows, te_cols = read_rows(args.test)
    tr_code, m1, a1 = attach_codes(tr_rows, tr_cols, code_rows)
    te_code, m2, a2 = attach_codes(te_rows, te_cols, code_rows)
    if (m1 or m2) and not args.allow_unmatched:
        raise SystemExit(f"Could not match {m1} train and {m2} test rows to re-parsed units "
                         "(examples printed above). Use the same --matched-rows / --po-dir / "
                         "--ft-dir as the parser run behind these train/test files, or rerun "
                         "with --allow-unmatched to drop them and report how many.")
    ok_tr = np.array([c is not None for c in tr_code])
    ok_te = np.array([c is not None for c in te_code])

    named_re = ftparser.EEPROM_CODE_RE
    tr_named = np.array([bool(named_re.search(r.get("root_cause_category") or "")) for r in tr_rows])
    te_named = np.array([bool(named_re.search(r.get("root_cause_category") or "")) for r in te_rows])
    te_only = np.array([is_eeprom_only(r.get("flagged_params")) for r in te_rows])

    X_tr, y_tr, _, X_te, y_te, _, names = ftfeatures.build_feature_matrix(args.train, args.test)
    X_tr, X_te = np.array(X_tr, dtype=float), np.array(X_te, dtype=float)
    y_tr, y_te = np.array(y_tr).astype(str), np.array(y_te).astype(str)
    if len(X_tr) != len(tr_rows) or len(X_te) != len(te_rows):
        raise SystemExit("Feature rows do not line up with the CSV rows.")

    counts = Counter(c for c in tr_code if c not in ("1", "blank"))
    vocab = sorted(c for c, n in counts.items() if n >= MIN_CODE_COUNT)
    C_tr, cnames = code_matrix(tr_code, vocab)
    C_te, _ = code_matrix(te_code, vocab)

    base = joblib.load(args.model)
    base = getattr(base, "best_estimator_", base)

    free_tr = ~tr_named
    free_te = ~te_named
    arms = {
        "A control (all train)": (X_tr, X_te, ok_tr),
        "B + code (all train)": (np.hstack([X_tr, C_tr]), np.hstack([X_te, C_te]), ok_tr),
        "C control (code-free train)": (X_tr, X_te, free_tr & ok_tr),
        "D + code (code-free train)": (np.hstack([X_tr, C_tr]), np.hstack([X_te, C_te]), free_tr & ok_tr),
    }
    evals = {"all test": ok_te, "code-free test units": free_te & ok_te,
             "eeprom_integrity-only test units": te_only & ok_te}

    res = {(a, e): [] for a in arms for e in evals}
    for seed in range(args.seeds):
        for a, (Xa, Xb, mask) in arms.items():
            m = clone(base).set_params(random_state=seed).fit(Xa[mask], y_tr[mask])
            pred = m.predict(Xb)
            for e, em in evals.items():
                if em.sum():
                    res[(a, e)].append(metrics(y_te[em], pred[em]))

    out = []
    P = out.append
    P(f"Rows matched to re-parsed units: train {int(ok_tr.sum())} of {len(tr_rows)}, "
      f"test {int(ok_te.sum())} of {len(te_rows)} (ambiguous duplicates: {a1 + a2})")
    if m1 or m2:
        P(f"  Dropped as unmatched: {m1} train, {m2} test (kept out of every arm)")
    P(f"Train labels whose FAR text names an eeprom code (circular for a code feature): "
      f"{int(tr_named.sum())} of {len(tr_named)}; test: {int(te_named.sum())} of {len(te_named)}")
    P(f"Code features: {', '.join(cnames)}")
    P("Code counts in train (error codes): " + ", ".join(f"{c}:{n}" for c, n in counts.most_common(8)))
    P(f"Hyperparameters reused from the saved model; {args.seeds} random seeds per arm\n")
    P(f"{'arm':<30}{'evaluated on':<36}{'n':>5}{'macro F1':>16}{'accuracy':>16}")
    for a in arms:
        for e, em in evals.items():
            v = np.array(res[(a, e)])
            if len(v):
                P(f"{a:<30}{e:<36}{int(em.sum()):>5}"
                  f"{v[:, 0].mean():>10.3f} ±{v[:, 0].std():.3f}{v[:, 1].mean():>10.3f} ±{v[:, 1].std():.3f}")
        P("")
    P("PAIRED DIFFERENCE, B minus A (same seeds), the code feature's effect:")
    for e in evals:
        v = np.array(res[("B + code (all train)", e)]) - np.array(res[("A control (all train)", e)])
        if len(v):
            P(f"  {e:<36} macro F1 {v[:, 0].mean():+.3f} (sd {v[:, 0].std():.3f})   "
              f"accuracy {v[:, 1].mean():+.3f} (sd {v[:, 1].std():.3f})")
    P("\nHow to read this: the fair test is 'code-free test units'. A gain only counts if it "
      "shows there, is larger than the seed-to-seed spread (sd), and survives the code-free "
      "train arms (C vs D). A gain on 'all test' that disappears on code-free units is the "
      "labeling rule read back, not new evidence.")
    text = "\n".join(out)
    print(text)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
