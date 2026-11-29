"""Measure answer recall and abstention on tests/eval_set.py.

Run from the repo root:  python -m tests.evaluate
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from rag import retriever
from rag.generator import top_sentences
from rag.pipeline import RAGPipeline
from report import load
from tests import eval_set

DOCS = Path(__file__).resolve().parent.parent / "data" / "sample_docs"
HERE = Path(__file__).resolve().parent

# Regulations added to the corpus on 2026-11-06 (HIPAA, CCPA/CPRA, PCI DSS).
# Older sets still label questions about them out of corpus.
NOW_COVERED = (
    "hipaa", "health insurance portability",
    "ccpa", "california consumer privacy", "california privacy rights", "cpra",
    "pci", "payment card industry", "card industry data security",
)


def still_out_of_corpus(questions):
    return [q for q in questions if not any(t in q.lower() for t in NOW_COVERED)]


def frozen_items(name: str):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def frozen_set(name: str):
    """(answerable (question, fact) pairs, unanswerable questions) from a frozen JSON set."""
    items = frozen_items(name)
    return (
        [(it["q"], it["expected"]) for it in items if it["answerable"]],
        [it["q"] for it in items if not it["answerable"]],
    )


def build_pipeline() -> RAGPipeline:
    pipeline = RAGPipeline()
    pipeline.index_directory(DOCS)
    return pipeline


def recall(pipeline: RAGPipeline, items) -> list[str]:
    """Questions whose answer does not contain the expected fact (abstaining counts as a miss)."""
    misses = []
    for question, expected in items:
        r = pipeline.query(question)
        if r.abstained or expected.lower() not in r.answer.lower():
            misses.append(question)
    return misses


def answered(pipeline: RAGPipeline, questions) -> list[str]:
    """Out-of-corpus questions that were answered instead of abstained on."""
    return [q for q in questions if not pipeline.query(q).abstained]


_NUMBER_WORDS = dict(zip(
    ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
     "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty "
     "sixty seventy eighty ninety").split(),
    (*range(21), *range(30, 100, 10)),
))
_NUMBER_WORD = re.compile(r"\b(?:" + "|".join(_NUMBER_WORDS) + r")\b")


def normalize(text):
    text = text.lower().replace("-", " ").replace("–", " ")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = _NUMBER_WORD.sub(lambda m: str(_NUMBER_WORDS[m[0]]), text)
    return " ".join(text.split())


def clean_answer(answer):
    answer = re.split(r"\n\n(?:⚠️|_The language model|_The answer cited)", answer, maxsplit=1)[0]
    return re.sub(r"\[[^\]\n]*§[^\]\n]*\]|\[\s*\d+(?:\s*,\s*\d+)*\s*\]", "", answer)


def contains_fact(answer, expected, alternates=()):
    clean = normalize(clean_answer(answer))
    return any(normalize(fact) in clean for fact in (expected, *alternates))


_MARKER = re.compile(r"\s*\[[^\]\n]*§[^\]\n]*\]\.?\s*")
_HEADING_PREFIX = re.compile(r"^(?:SECTION \d+:[^.]*?|\d+\.\d+ [^.]*?): ")


def repeats_a_quote(answer):
    """True when one quoted sentence (heading prefix removed) is contained in another quote of the answer."""
    bodies = [" ".join(_HEADING_PREFIX.sub("", part).split()).rstrip(" .…")
              for part in _MARKER.split(answer.split("\n\n", 1)[0]) if part.strip()]
    return any(i != j and a in b for i, a in enumerate(bodies) for j, b in enumerate(bodies))


def run(out_path=None) -> dict:
    def facts(*sets):
        return [{"q": q, "expected": expected} for items in sets for q, expected in items]

    def unanswerable(*sets):
        return [{"q": q} for q in still_out_of_corpus([q for items in sets for q in items])]

    fitted = "tuned (fitted the refusal weights)"
    chose_threshold = "tuned (chose 0.92)"
    known, held, fresh = map(facts, (eval_set.KNOWN, eval_set.HELD_OUT, eval_set.FRESH))
    fresh_all = fresh + facts(eval_set.FRESH_2)
    rows = [
        ("KNOWN", "correct", fitted, known),
        ("HELD_OUT", "correct", fitted, held),
        ("FRESH + FRESH_2", "correct", fitted, fresh_all),
        ("off-topic and out-of-corpus", "refused", fitted,
         unanswerable(eval_set.OUT_OF_CORPUS, eval_set.FRESH_OUT_OF_CORPUS)),
        ("NEAR_TOPIC", "refused", fitted, unanswerable(eval_set.NEAR_TOPIC)),
    ]
    total = known + held + fresh_all
    for number, (name, tuned) in enumerate((
        ("answerability_set.json", fitted),
        ("answerability_test2.json", chose_threshold),
        ("answerability_test3.json", "tuned (held out for refusal until round 2, now used up; re-run after the final quote rule)"),
        ("answerability_test4.json", "tuned (frozen and scored once in round 2, now used up; re-run after the final quote rule)"),
        ("answerability_test5.json", "frozen in round 3 and scored once with the first round-3 quote rule; the final rule is a post-hoc re-run"),
    ), 1):
        try:
            items = frozen_items(name)
        except FileNotFoundError:
            print(f"{name}: missing, skipped")
            continue
        ans = [it for it in items if it["answerable"]]
        unans = [it for it in items if not it["answerable"]]
        if number <= 2:
            unans = unanswerable([it["q"] for it in unans])
            total += ans
        rows.extend([
            (f"Set {number}: unanswerable refused", "refused", tuned, unans),
            (f"Set {number}: answerable wrongly refused", "wrongly_refused", tuned, ans),
            (f"Set {number}: answer contains the fact", "correct", tuned, ans),
        ])
    rows.append(("All answerable through set 2: wrongly refused", "wrongly_refused", chose_threshold, total))

    questions = dict.fromkeys(it["q"] for _, _, _, items in rows for it in items)
    pipeline = build_pipeline()
    records = {}
    for q in questions:
        response = pipeline.query(q, force_answer=True)
        records[q] = {
            "answerability": response.answerability,
            "unknown": bool(pipeline._retriever.unknown_terms(q)),
            "best_similarity": response.best_similarity,
            "answer": response.answer,
            "retrieval": response.retrieval_results,
        }

    # The weight is global, so keep the two retrieval passes separate.
    weight = retriever.LEXICAL_WEIGHT
    try:
        retriever.LEXICAL_WEIGHT = 0.0
        dense = build_pipeline()
        dense_answers = {q: dense.query(q, force_answer=True).answer for q in questions}
    finally:
        retriever.LEXICAL_WEIGHT = weight

    def app_refuses(record):
        p = record["answerability"]
        return record["unknown"] or (p is not None and p < RAGPipeline.ANSWERABLE_THRESHOLD)

    cutoff = next((
        rule["threshold"] for rule in (load("obliqa_refusal.json") or {}).get("rules", [])
        if rule["label"].startswith("Similarity cutoff")
    ), None)
    rules = [
        ("dense", "Plain dense RAG (baseline)", lambda record: False),
        ("sim050", "Similarity ≥ 0.50", lambda record: record["best_similarity"] < 0.50),
    ]
    if cutoff is not None:
        rules.append(("simfit", "Similarity cutoff fitted on ObliQA dev",
                      lambda record: record["best_similarity"] < cutoff))
    rules.append(("app", "This app", app_refuses))

    def matches(it, key, refuses, kind):
        q = it["q"]
        record = records[q]
        if kind != "correct":
            return refuses(record)
        answer = dense_answers[q] if key == "dense" else record["answer"]
        return not refuses(record) and contains_fact(answer, it["expected"], it.get("alternates", ()))

    results = {
        "rubric": "answer contains the expected fact after normalization (tests/evaluate.py:contains_fact)",
        "columns": [{"key": key, "label": label} for key, label, _ in rules],
        "rows": [],
        "notes": [
            "Correctness requires the answer to contain the expected fact after normalization.",
            "Older unanswerable sets exclude questions covered by the added HIPAA, CCPA, and PCI DSS documents.",
        ],
    }
    for label, kind, tuned, items in rows:
        cells = {}
        for key, _, refuses in rules:
            hits = [matches(it, key, refuses, kind) for it in items]
            cells[key] = {"k": sum(hits), "n": len(items)}
            if key == "app":
                print(f"{label}: {sum(hits)}/{len(items)} {kind.replace('_', ' ')}")
                if items is not total:
                    detail = {"correct": "miss", "refused": "answered", "wrongly_refused": "wrongly refused"}[kind]
                    for it, hit in zip(items, hits):
                        if hit == (kind == "wrongly_refused"):
                            print(f"   {detail}: {it['q']}")
        results["rows"].append({"label": label, "kind": kind, "tuned": tuned, "cells": cells})

    n = cross_encoder = blend = 0
    for it in known + held + fresh:
        record = records[it["q"]]
        if app_refuses(record):
            continue
        expected = it["expected"].lower()
        first = top_sentences(record["retrieval"], 3)
        n += 1
        cross_encoder += expected in record["answer"].split(" [", 1)[0].lower()
        blend += bool(first and expected in first[0][2].lower())
    results["quote_order"] = {"cross_encoder": {"k": cross_encoder, "n": n}, "blend": {"k": blend, "n": n}}
    answered_facts = [q for q in dict.fromkeys(it["q"] for _, kind, _, items in rows if kind == "correct"
                                               for it in items) if not app_refuses(records[q])]
    repeats = sum(repeats_a_quote(records[q]["answer"]) for q in answered_facts)
    results["repeated_quote"] = {"k": repeats, "n": len(answered_facts)}
    print(f"Answers repeating part of an earlier quote: {repeats}/{len(answered_facts)}")
    print(f"Quote order: cross-encoder {cross_encoder}/{n}, blend {blend}/{n}")
    results["notes"].append(
        "Among answered KNOWN, HELD_OUT, and FRESH questions, the first quote contained the expected "
        f"fact on {cross_encoder}/{n} in cross-encoder order and {blend}/{n} in blend order."
    )

    if out_path is not None:
        Path(out_path).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results_own.json")
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
