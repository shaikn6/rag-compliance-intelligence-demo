"""Render the evaluation results shared by the README and the app."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BEGIN = "<!-- results:begin -->"
END = "<!-- results:end -->"


def wilson(k, n):
    if not n:
        return 0.0, 1.0
    p = k / n
    z = 1.96
    scale = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / scale
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / scale
    return max(0.0, center - margin), min(1.0, center + margin)


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({lo * 100:.0f}-{hi * 100:.0f}%)"


def _table(headers, rows, notes=()):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    if notes:
        lines.extend(("", "\n\n".join(notes)))
    return "\n".join(lines)


def own_table(results: dict) -> str:
    columns = results["columns"]
    rows = [
        [f"{row['label']} — {row['tuned']}"]
        + [fmt(**row["cells"][col["key"]]) for col in columns]
        for row in results["rows"]
    ]
    return _table(["Question set"] + [col["label"] for col in columns], rows, results.get("notes", []))


def llm_table(results: dict) -> str:
    metrics = {
        "correct": "Correct",
        "refused_unanswerable": "Unanswerable refused",
        "wrongly_refused": "Wrongly refused",
        "self_refused": "Self-refused",
        "fallback": "Fallback",
        "invented_number": "Invented number",
        "judge_correct": "Judge-rated correct",
        "judge_partial": "Judge-rated partial",
        "judge_incorrect": "Judge-rated incorrect",
        "section_cited": "Expected section cited",
    }

    def cell(key, value):
        if value is None:
            return "—"
        if key == "latency_s":
            if not value["n"]:
                return "—"
            return (
                f"median {value['median']:g} s (min-max {value['min']:g}-{value['max']:g} s, n={value['n']})"
            )
        return fmt(value["k"], value["n"])

    rows = []
    try:
        for item in results["sets"]:
            modes = item["modes"]
            label = f"{item['label']} — {item['status']}"
            fast = modes["extractive"]
            llm = modes["llm"]
            for key, metric in metrics.items():
                if key in fast or key in llm:
                    rows.append([label, metric, cell(key, fast.get(key)), cell(key, llm.get(key))])
    except KeyError:
        return ""
    return _table(
        ["Question set", "Metric", "Fast extractive (default)", "Language model (opt-in)"],
        rows, results.get("notes", []),
    ) if rows else ""


def quote_table(new: dict, old: dict | None, first: dict | None = None) -> str:
    """Extractive answers under each quote rule, same questions and retrieval; labels match across runs."""
    if not old:
        return ""
    runs = [old] + ([first] if first else []) + [new]

    def cells(results):
        return {row["label"].split(" — ")[0]: row["cells"]["app"] for row in results["rows"] if row["kind"] == "correct"}

    by_run = [cells(r) for r in runs]
    rows = []
    for label in by_run[-1]:
        if not all(label in c for c in by_run):
            continue
        use = ("frozen in round 3: first rule scored once, final rule post-hoc" if label.startswith("Set 5")
               else "no, but scored in earlier rounds (post-hoc re-run)" if label.startswith(("Set 3", "Set 4"))
               else "yes (tuned)")
        rows.append([label] + [fmt(**c[label]) for c in by_run] + [use])
    if all("repeated_quote" in r for r in runs):
        rows.append(["Answers repeating part of another quote (all answered bundled questions)"]
                    + [fmt(**r["repeated_quote"]) for r in runs] + ["yes (tuned)"])
    if all("quote_order" in r for r in runs):
        rows.append(["First quote contains the fact (answered KNOWN, HELD_OUT, FRESH)"]
                    + [fmt(**r["quote_order"]["cross_encoder"]) for r in runs] + ["yes (tuned)"])
    headers = (["Question set (answer contains the fact)", "Round 2 rule"]
               + (["Round 3, first rule"] if first else []) + ["Round 3, final rule (app)", "Used to choose the rule"])
    return _table(headers, rows, (
        "Round 3 lets the cross-encoder order the five best sentences (it used to see three) and drops a sentence "
        "that overlapping passages repeat, whole or cut. The final rule also always keeps the quote the three-sentence "
        "pool would have led with; it was added after the first rule lost two set-4 answers, so set-4 and set-5 "
        "numbers for it are post-hoc. Refusals are unchanged. Every column is a fresh run of `python -m tests.evaluate` "
        "on the same questions (`tests/results_own_round2.json`, `tests/results_own_round3a.json`).",
    )) if rows else ""


def refusal_table(results: dict) -> str:
    rows = []
    try:
        for rule in results["rules"]:
            test = rule["test"]
            threshold = rule["threshold"]
            rows.append([
                rule["label"], "—" if threshold is None else f"{threshold:g}", rule["fitted_on"],
                fmt(**test["answered_answerable"]), fmt(**test["refused_unanswerable"]),
                f"{test['balanced_accuracy']:.1%}",
            ])
    except KeyError:
        return ""
    if not rows:
        return ""
    table = _table([
        "Rule", "Threshold", "Fitted on", "Answerable answered (test)",
        "Unanswerable refused (test)", "Balanced accuracy",
    ], rows, results.get("notes", []))
    criterion = results.get("criterion")
    return f"{criterion}\n\n{table}" if criterion else table


# Published passage-retrieval results on the same public ObliQA test split (2,786 questions):
# Gokhan et al., "RIRAG: Regulatory Information Retrieval and Answer Generation",
# arXiv 2409.05677 (v2), Table 4, passage-only rows. The COLING 2025 shared task scored
# a separate hidden set of 446 questions, so its table is not comparable to these runs.
RIRAG_TABLE4 = (
    ("BM25 (paper)", 76.1, 62.4),
    ("DRAGON+", 74.3, 58.1),
    ("SPLADEv2", 75.7, 60.4),
    ("ColBERTv2", 77.7, 63.0),
    ("NV-Embed-v2", 78.3, 63.5),
    ("BGE-EN-ICL, 3-shot", 79.5, 64.1),
    ("BGE-EN-ICL, 5-shot", 79.3, 64.4),
)


def obliqa_table(r: dict) -> str:
    def percent(metric):
        value = metric["value"]
        lo, hi = metric["ci95"]
        return "N/A" if value is None else f"{value:.1%} ({lo * 100:.1f}-{hi * 100:.1f})"

    try:
        full = r["A"]
        runs = (("Plain BM25 (this repo)", full["baselines"]["bm25"]),
                ("Dense only, MiniLM (this repo)", full["baselines"]["dense"]),
                ("This app's hybrid blend", full))
        rows = [[label, percent(m["recall@10"]), percent(m["hit@10"]), percent(m["MAP@10"])]
                for label, m in runs]
        rows += [[f"{name} — published, RIRAG Table 4", f"{recall:.1f}%", "—", f"{map10:.1f}%"]
                 for name, recall, map10 in RIRAG_TABLE4]
        header = (
            f"`RegNLP/ObliQA` {r['split']} split, {r['n_questions_split']} questions, dataset revision "
            f"`{r['dataset_revision'][:7]}`; 40 financial-regulation documents ({r['n_nonempty_corpus']} "
            "passages), a different corpus from the six bundled documents. Published rows: Gokhan et al., "
            "arXiv 2409.05677 v2, Table 4 (passage-only, same test split); they are quoted, not rerun here, "
            "and this is not a shared-task submission. Run: `python -m tests.evaluate_obliqa --split test`."
        )
        table = _table(["Passage retrieval, top 10", "Recall@10", "Hit@10", "MAP@10"], rows)
        if "B" in r:
            b = r["B"]
            answered = b["answerable_B"]["abstain_rate"]
            refused = b["unanswerable_B"]["abstain_rate"]
            auc = b["AUROC"]
            table += "\n\n" + _table(["Refusal at the app's threshold (0.92), ObliQA test hold-out", "Result"], [
                [f"Answerable questions answered ({len(r['held_out_documents'])} documents removed)",
                 fmt(answered["n"] - answered["k"], answered["n"])],
                ["Questions whose gold passages were only in the removed documents: refused",
                 fmt(refused["k"], refused["n"])],
                ["AUROC of the answerability score",
                 f"{auc['value']:.3f} ({auc['ci95'][0]:.3f}-{auc['ci95'][1]:.3f})"],
            ])
        return f"{header}\n\n{table}"
    except (KeyError, TypeError):
        return ""


def load(name) -> dict | None:
    try:
        return json.loads((ROOT / "tests" / name).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def readme_block() -> str:
    sections = []
    for name, heading, render in (
        ("results_own.json", "Bundled question sets", own_table),
        ("results_own.json", "Quote selection: round 2 against round 3",
         lambda results: quote_table(results, load("results_own_round2.json"), load("results_own_round3a.json"))),
        ("llm_results.json", "Extractive and language-model answers", llm_table),
        ("obliqa_results.json", "Outside benchmark: ObliQA retrieval", obliqa_table),
        ("obliqa_refusal.json", "Outside benchmark: refusal on ObliQA (hold-out)", refusal_table),
    ):
        results = load(name)
        table = render(results) if results else ""
        if table:
            sections.append(f"### {heading}\n\n{table}")
    return "\n\n".join(sections)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write-readme", action="store_true")
    action.add_argument("--check-readme", action="store_true")
    args = parser.parse_args()

    path = ROOT / "README.md"
    original = path.read_text(encoding="utf-8")
    lines = original.splitlines(keepends=True)
    try:
        begin = next(i for i, line in enumerate(lines) if line.rstrip("\r\n") == BEGIN)
        end = next(i for i, line in enumerate(lines) if i > begin and line.rstrip("\r\n") == END)
    except StopIteration:
        parser.error("README.md is missing the results markers")
    block = readme_block()
    replacement = [f"\n{block}\n\n"] if block else []
    updated = "".join(lines[:begin + 1] + replacement + lines[end:])
    if args.write_readme:
        path.write_text(updated, encoding="utf-8")
    return int(args.check_readme and updated != original)


if __name__ == "__main__":
    raise SystemExit(main())
