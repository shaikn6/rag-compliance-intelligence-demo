"""Fit refusal cutoffs on ObliQA dev checkpoints and score them on test.

Run from the repository root: python -m tests.fit_obliqa_refusal
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANSWERABLE = "answerable_B"
UNANSWERABLE = "unanswerable_B"


def read_rows(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["run"] in (ANSWERABLE, UNANSWERABLE):
            rows[(row["run"], row["QuestionID"])] = row
    return rows


def score(rows, field, threshold):
    def refuses(row):
        return (field == "p" and row["cause"] == "unknown_terms") or row[field] < threshold

    positive = [not refuses(r) for r in rows if r["run"] == ANSWERABLE]
    negative = [refuses(r) for r in rows if r["run"] == UNANSWERABLE]
    if not positive or not negative:
        raise ValueError("Each split must contain both answerable_B and unanswerable_B rows")
    return {"answered_answerable": {"k": sum(positive), "n": len(positive)},
            "refused_unanswerable": {"k": sum(negative), "n": len(negative)},
            "balanced_accuracy": (sum(positive) / len(positive) + sum(negative) / len(negative)) / 2}


def fit(rows, field):
    values = sorted({r[field] for r in rows})
    candidates = sorted({0, 1, *((a + b) / 2 for a, b in zip(values, values[1:]))})

    def objective(threshold):
        metrics = score(rows, field, threshold)
        pos, neg = metrics["answered_answerable"], metrics["refused_unanswerable"]
        # A common denominator keeps exact ties independent of floating-point rounding.
        return pos["k"] * neg["n"] + neg["k"] * pos["n"]

    return max(candidates, key=objective)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-rows", type=Path, default=HERE / "obliqa_dev_holdout_rows.jsonl")
    parser.add_argument("--test-rows", type=Path, default=HERE / "obliqa_test_holdout_rows.jsonl")
    args = parser.parse_args()
    dev = list(read_rows(args.dev_rows).values())
    rules = (
        ("This app (answerability ≥ 0.92 + name check)", "p", 0.92,
         "this Space's own question sets (tuned there)"),
        ("Answerability threshold fitted on ObliQA dev (+ name check)", "p", fit(dev, "p"),
         "ObliQA dev hold-out"),
        ("Similarity ≥ 0.50 (the earlier rule)", "best_sim", 0.50, "earlier version of this app"),
        ("Similarity cutoff fitted on ObliQA dev", "best_sim", fit(dev, "best_sim"),
         "ObliQA dev hold-out"),
    )
    test = read_rows(args.test_rows)
    result = {
        "criterion": "Maximise balanced accuracy on ObliQA dev (mean of the answerable share "
                     "answered and the unanswerable share refused). Candidates are midpoints "
                     "between distinct consecutive dev scores plus 0 and 1. Ties use the lowest threshold.",
        "rules": [{"label": label, "threshold": threshold, "fitted_on": fitted_on,
                   "dev": score(dev, field, threshold), "test": score(test.values(), field, threshold)}
                  for label, field, threshold, fitted_on in rules],
        "notes": [
            "Thresholds were fitted on the ObliQA dev hold-out (13 documents removed, same filters as test).",
            "The test hold-out was scored once with them. The test what-if grid at 0.5–0.95 had been seen before.",
            "The app's own threshold is not changed by this fit.",
        ],
    }
    earlier_path = HERE / "obliqa_rows.jsonl"
    if earlier_path.exists():
        earlier = read_rows(earlier_path)
        pairs = [(row, earlier[key]) for key, row in test.items() if key in earlier]
        comparison = {
            "n_compared": len(pairs),
            "max_abs_p_diff": max((abs(a["p"] - b["p"]) for a, b in pairs), default=None),
            "abstained_mismatches": sum(a["abstained"] != b["abstained"] for a, b in pairs),
        }
        result["reproducibility"] = comparison
        print(json.dumps(comparison))
    (HERE / "obliqa_refusal.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
