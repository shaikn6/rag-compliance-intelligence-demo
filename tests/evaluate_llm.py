"""Score both answer modes and prepare the evaluation report.

Run from the repository root: python -m tests.evaluate_llm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from statistics import mean
import time

HERE = Path(__file__).resolve().parent
MODES = ("extractive", "llm")
OWN_FILES = {"Set 3": "answerability_test3.json", "Set 4": "answerability_test4.json"}
FULL = "answerable_full_index"
HOLDOUT = "unanswerable_holdout"
SELF_REFUSAL = re.compile(
    r"do not contain|does not contain|do not provide|does not provide|not mentioned|"
    r"not specified|no information|cannot be determined|do not specify|does not specify|"
    r"do not include|does not include|not found in the", re.IGNORECASE,
)


def pin_retrieval_device():
    """Keep the embedder and cross-encoder on the app's device (CPU) unless a job asks otherwise,
    so refusals and quotes match the app even when the answer model runs on a GPU."""
    import os
    import sentence_transformers as st

    device = os.environ.get("EVAL_RETRIEVAL_DEVICE", "cpu")
    for cls in (st.SentenceTransformer, st.CrossEncoder):
        init = cls.__init__

        def patched(self, *args, _init=init, **kwargs):
            kwargs.setdefault("device", device)
            _init(self, *args, **kwargs)

        cls.__init__ = patched


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def row_key(row):
    if "set" in row:
        return row["set"], row["mode"], row["q"]
    return row["sample"], row["mode"], row["QuestionID"]


def read_judgments(path):
    return {(row["source"], tuple(row["key"])): row for row in read_rows(path)}


def append_row(handle, row):
    handle.write(json.dumps(row) + "\n")
    handle.flush()


def refused(row):
    return row["abstained"] or row["self_refused"]


def wait_for_model(llm):
    llm.start_loading()
    if not llm._loaded.wait(3600) or not llm.ready:
        raise SystemExit("The language model failed to load or was not ready within 3600 seconds.")


def timed_query(pipeline, question):
    from tests.evaluate import clean_answer

    t = time.perf_counter()
    r = pipeline.query(question)
    latency = time.perf_counter() - t
    return r, {
        "abstained": r.abstained, "answer": r.answer, "fallback_reason": r.fallback_reason,
        "unverified": r.unverified, "latency_s": round(latency, 2), "answerability": r.answerability,
        "self_refused": not r.abstained and bool(SELF_REFUSAL.search(clean_answer(r.answer))),
    }


def own(args):
    from rag.llm_generator import LLMGenerator
    from rag.pipeline import RAGPipeline
    from tests.evaluate import DOCS, contains_fact, frozen_items

    path = args.out_dir / "llm_rows_own.jsonl"
    saved = {row_key(r) for r in read_rows(path)} if path.exists() else set()
    sets = {name: frozen_items(filename) for name, filename in OWN_FILES.items()}
    if all((name, mode, item["q"]) in saved
           for name, items in sets.items() for item in items for mode in MODES):
        return
    llm = LLMGenerator()
    pipelines = {"extractive": RAGPipeline(), "llm": RAGPipeline(generator=llm)}
    for pipeline in pipelines.values():
        pipeline.index_directory(DOCS)
    wait_for_model(llm)
    pipelines["llm"].query("What is the SAR filing threshold?")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for name, items in sets.items():
            for item in items:
                q = item["q"]
                expected, alternates = item.get("expected"), item.get("alternates", [])
                for mode in MODES:
                    key = (name, mode, q)
                    if key in saved:
                        continue
                    r, result = timed_query(pipelines[mode], q)
                    correct = refused(result)
                    if item["answerable"]:
                        correct = not correct and contains_fact(r.answer, expected, alternates)
                    append_row(handle, {
                        "set": name, "mode": mode, "q": q, "answerable": item["answerable"],
                        "expected": expected, "alternates": alternates, **result,
                        "citations": [c.marker for c in r.citations], "correct": correct,
                    })
                    saved.add(key)


def latency_run(args):
    """Answer time of language-model mode on the app's own hardware. Uses the tuned questions in
    tests/eval_set.py (KNOWN, then HELD_OUT) so the frozen sets are scored only once, by `own`."""
    from rag.llm_generator import LLMGenerator
    from rag.pipeline import RAGPipeline
    from tests import eval_set
    from tests.evaluate import DOCS

    llm = LLMGenerator()
    pipeline = RAGPipeline(generator=llm)
    pipeline.index_directory(DOCS)
    wait_for_model(llm)
    pipeline.query("What is the SAR filing threshold?")
    questions = [q for q, _ in eval_set.KNOWN + eval_set.HELD_OUT][:args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for q in questions:
            _, result = timed_query(pipeline, q)
            append_row(handle, {"q": q, "abstained": result["abstained"],
                                "fallback_reason": result["fallback_reason"], "latency_s": result["latency_s"]})


def obliqa(args):
    from tests import evaluate_obliqa as benchmark
    from rag.generator import MockGenerator
    from rag.llm_generator import LLMGenerator
    from rag.pipeline import RAGPipeline

    path = args.out_dir / "obliqa_llm_rows_text.jsonl"
    ids = json.loads(args.ids.read_text(encoding="utf-8"))
    saved = {row_key(r) for r in read_rows(path)} if path.exists() else set()
    pending = [(sample, qid, mode) for sample in (FULL, HOLDOUT)
               for qid in ids[sample] for mode in MODES if (sample, mode, qid) not in saved]
    if not pending:
        return
    # Match the benchmark's FAISS thread setting before searching the full index.
    benchmark.faiss.omp_set_num_threads(1)
    questions, corpus = benchmark.load_data(args.cache.expanduser(), "test")
    chunks = benchmark.embed_corpus(corpus)
    full = RAGPipeline()
    full.index_chunks(chunks)
    kept, _, negative, _ = benchmark.holdout_sets(questions, chunks)
    holdout = RAGPipeline()
    holdout.index_chunks(kept)
    lookups = {
        FULL: {q["QuestionID"]: q for q in questions},
        HOLDOUT: {q["QuestionID"]: q for q in negative},
    }
    jobs = [(sample, lookups[sample][qid], mode) for sample, qid, mode in pending]
    llm = LLMGenerator()
    generators = {"extractive": MockGenerator(), "llm": llm}
    pipelines = {FULL: full, HOLDOUT: holdout}
    wait_for_model(llm)
    # Warm generation outside the frozen sample, even if the pipeline would refuse.
    warmup = next(q for q in questions if q["QuestionID"] not in ids[FULL])
    full._generator = llm
    full.query(warmup["Question"], force_answer=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for i, (sample, item, mode) in enumerate(jobs, 1):
            pipeline = pipelines[sample]
            pipeline._generator = generators[mode]
            r, result = timed_query(pipeline, item["Question"])
            append_row(handle, {
                "sample": sample, "QuestionID": item["QuestionID"], "Question": item["Question"],
                "mode": mode, **result, "gold_passages": [p["Passage"] for p in item["Passages"]],
                "retrieved_passages": [res.chunk.text for res in r.retrieval_results],
            })
            if i % 10 == 0:
                print(f"ObliQA: {i}/{len(jobs)} new rows", flush=True)


def judge_fields(judgment):
    return {"judge": judgment.get("label"), "Es": judgment.get("Es"), "Cs": judgment.get("Cs")}


def strip(args):
    judgments = read_judgments(args.judge_rows)
    rows = read_rows(args.input)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            # Allowlist fields so no corpus text can pass into the report data.
            output = {k: row[k] for k in (
                "sample", "QuestionID", "mode", "abstained", "self_refused", "fallback_reason",
                "latency_s", "answerability",
            )}
            output["n_unverified"] = len(row["unverified"])
            output.update(judge_fields(judgments.get(("obliqa", row_key(row)), {})))
            append_row(handle, output)


def count(flags):
    flags = list(flags)
    return {"k": sum(flags), "n": len(flags)}


def latency(rows):
    from numpy import percentile

    values = [r["latency_s"] for r in rows if not r["abstained"]]
    if not values:
        return {"min": None, "median": None, "p90": None, "max": None, "n": 0}
    return {"min": round(min(values), 1), "median": round(float(percentile(values, 50)), 1),
            "p90": round(float(percentile(values, 90)), 1), "max": round(max(values), 1),
            "n": len(values)}


def mode_metrics(rows, group, mode, n_full):
    own_set = group in OWN_FILES
    positive = [r for r in rows if r["answerable"]] if own_set else rows if group == FULL else []
    negative = [r for r in rows if not r["answerable"]] if own_set else rows if group == HOLDOUT else []
    answered = [r for r in rows if not r["abstained"]]
    metrics = {
        "invented_number": count(bool(r["unverified"] if own_set else r["n_unverified"]) for r in answered),
        "latency_s": latency(rows),
    }
    if own_set:
        metrics["correct"] = count(r["correct"] for r in positive)
        # Read from the stored answers only: does a citation name the SECTION holding the expected fact?
        metrics["section_cited"] = count(r["expected_marker"] in r["citations"] for r in positive
                                         if not refused(r) and r.get("expected_marker"))
    if own_set or group == FULL:
        metrics["wrongly_refused"] = count(refused(r) for r in positive)
    if own_set or group == HOLDOUT:
        metrics["refused_unanswerable"] = count(refused(r) for r in negative)
    if group == FULL:
        for label in ("CORRECT", "PARTIAL", "INCORRECT"):
            metrics[f"judge_{label.lower()}"] = {
                "k": sum(not refused(r) and r.get("judge") == label for r in rows),
                "n": n_full,
            }
    if mode == "llm":
        metrics["self_refused"] = count(r["self_refused"] for r in rows)
        metrics["fallback"] = count(r["fallback_reason"] is not None for r in answered)
    return metrics


def expected_marker(row, items, sections, docs):
    """Citation marker of the SECTION holding the subsection the judge check uses as gold."""
    from tests.judge_answers import own_gold

    gold = own_gold(row, items, sections)
    if gold is None:
        return None
    doc = next(name for name, parts in sections.items() if gold in parts)
    text = docs[doc]
    above = re.findall(r"^SECTION \d+:.*$", text[:text.index(gold)], re.M)
    return f"[{doc} §{above[-1].strip() if above else 'General'}]"


def mcnemar(rows):
    """Exact two-sided McNemar test of judge-rated CORRECT, paired by ObliQA question."""
    from math import comb

    ok = {(r["QuestionID"], r["mode"]): not refused(r) and r.get("judge") == "CORRECT" for r in rows}
    ids = sorted({qid for qid, _ in ok})
    llm_only = sum(ok[q, "llm"] and not ok[q, "extractive"] for q in ids)
    extractive_only = sum(ok[q, "extractive"] and not ok[q, "llm"] for q in ids)
    n = llm_only + extractive_only
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(llm_only, extractive_only) + 1)) / 2 ** n) if n else 1.0
    return {"n": len(ids), "llm_only": llm_only, "extractive_only": extractive_only, "p": p}


def judge_check(rows, judgments):
    pairs = [(r["correct"], judgments["own", row_key(r)]["label"] == "CORRECT")
             for r in rows if r["answerable"] and not refused(r) and ("own", row_key(r)) in judgments]
    n = len(pairs)
    agree = sum(rubric == judge for rubric, judge in pairs)
    rubric_pos = sum(rubric for rubric, _ in pairs)
    judge_pos = sum(judge for _, judge in pairs)
    expected = rubric_pos * judge_pos + (n - rubric_pos) * (n - judge_pos)
    return {"n": n, "agree": agree, "accuracy": agree / n if n else None,
            "kappa": (agree * n - expected) / (n * n - expected) if n * n != expected else None}


def summarize(args):
    from tests.evaluate_obliqa import bootstrap_mean, write_json
    from tests import eval_set
    from tests.judge_answers import JUDGE_MODEL, JUDGE_REVISION

    own_rows, obliqa_rows = read_rows(args.own_rows), read_rows(args.obliqa_rows)
    judgments = read_judgments(args.judge_rows)
    for row in obliqa_rows:
        judgment = judgments.get(("obliqa", row_key(row)))
        if judgment is not None:
            row.update(judge_fields(judgment))
    from tests.judge_answers import subsections

    doc_dir = HERE.parent / "data" / "sample_docs"
    docs = {path.stem: path.read_text(encoding="utf-8") for path in sorted(doc_dir.glob("*.txt"))}
    sections = {path.stem: subsections(path) for path in sorted(doc_dir.glob("*.txt"))}
    items = {(name, item["q"]): item for name, filename in OWN_FILES.items()
             for item in json.loads((HERE / filename).read_text(encoding="utf-8"))}
    for row in own_rows:
        row["expected_marker"] = expected_marker(row, items, sections, docs)
    sets = (
        ("Set 3", "Set 3", "in-house, held out for refusal; scored once in each mode; then used to choose the default mode"),
        ("Set 4", "Set 4", "in-house, new facts, frozen before scoring; scored once; then used to choose the default mode"),
        (FULL, "ObliQA test sample", "public, 100 seeded test questions; retrieval on test seen before, answers scored once; then used to choose the default mode"),
        (HOLDOUT, "ObliQA hold-out (gold documents removed)", "public, 40 seeded hold-out questions; scored once"),
    )
    cpu_rows = read_rows(args.latency_rows) if args.latency_rows.exists() else []
    latency_cpu = {"hardware": args.hardware_latency, **latency(cpu_rows),
                   "fallback": count(r["fallback_reason"] is not None for r in cpu_rows if not r["abstained"]),
                   "questions": f"the first {len(cpu_rows)} of the {len(eval_set.KNOWN) + len(eval_set.HELD_OUT)} "
                                "KNOWN + HELD_OUT questions in tests/eval_set.py (tuned questions)"}
    check = judge_check(own_rows, judgments)
    repass = {}
    notes = [
        f"Judge checkpoint: {JUDGE_MODEL} at revision {JUDGE_REVISION}.",
        f"Own-set judge check: agreement {check['agree']}/{check['n']}, "
        f"accuracy {format_score(check['accuracy'])}, Cohen's kappa {format_score(check['kappa'])}.",
    ]
    for mode in MODES:
        judged = [r for r in obliqa_rows if r["sample"] == FULL and r["mode"] == mode
                  and not refused(r) and r.get("judge")]
        repass[mode] = {}
        details = []
        for field in ("Es", "Cs"):
            values = [r[field] for r in judged if r.get(field) is not None]
            value = mean(values) if values else None
            ci = bootstrap_mean(values)
            repass[mode][field] = {"value": value, "ci95": ci, "n": len(values)}
            details.append(f"{field} {format_score(value)} (95% CI "
                           f"{format_score(ci[0])}–{format_score(ci[1])}, n={len(values)})")
        notes.append(f"ObliQA RePASs partial metrics ({mode}): " + ", ".join(details) + ".")
    full_rows = [r for r in obliqa_rows if r["sample"] == FULL]
    paired = mcnemar(full_rows)
    counts = {mode: {label: sum(r["mode"] == mode and not refused(r) and r.get("judge") == label
                                for r in full_rows) for label in ("CORRECT", "INCORRECT")} for mode in MODES}
    notes.append(
        f"Paired on the same {paired['n']} ObliQA questions, the judge rated {paired['llm_only']} answers correct "
        f"only in language-model mode and {paired['extractive_only']} only in extractive mode (exact McNemar "
        f"p = {paired['p']:.2f}): no significant difference. It rated {counts['llm']['INCORRECT']} language-model "
        f"answers and {counts['extractive']['INCORRECT']} extractive answers INCORRECT.")
    both = {}
    for r in full_rows:
        if not refused(r) and r.get("judge") and r.get("Es") is not None:
            both.setdefault(r["QuestionID"], {})[r["mode"]] = r
    both = [pair for pair in both.values() if len(pair) == len(MODES)]
    repass["paired"] = {mode: {field: mean(pair[mode][field] for pair in both) for field in ("Es", "Cs")}
                        for mode in MODES} if both else {}
    if both:
        notes.append(
            "The two RePASs rows above are not paired (each mode is averaged over its own answered questions). "
            f"On the {len(both)} questions both modes answered: Es "
            f"{format_score(repass['paired']['extractive']['Es'])} extractive vs "
            f"{format_score(repass['paired']['llm']['Es'])} language model, Cs "
            f"{format_score(repass['paired']['extractive']['Cs'])} vs {format_score(repass['paired']['llm']['Cs'])}. "
            "Higher Es and lower Cs are better; both modes' Cs is far worse than the 0.123 published below. "
            "Quoting retrieved text verbatim raises Es by construction, so Es does not show the extractive "
            "answers are more correct.")
    repass["paired_n"] = len(both)
    gpu_latency = {(group, mode): latency([r for r in own_rows + obliqa_rows if row_key(r)[:2] == (group, mode)])
                   for group in ("Set 4", FULL) for mode in MODES}
    notes.extend([
        "RIRAG paper (arXiv 2409.05677, Table 5), BM25 + GPT-4 on the full ObliQA test split: "
        "Es 0.308, Cs 0.123 (different retrieval, all 2,786 questions).",
        *([f"Language-model latency on {latency_cpu['hardware']} ({latency_cpu['questions']}): median "
           f"{latency_cpu['median']} s, max {latency_cpu['max']} s, n={latency_cpu['n']} answered; fell back to the "
           f"passage-based answer {latency_cpu['fallback']['k']}/{latency_cpu['fallback']['n']} "
           f"(reasons: {', '.join(sorted({r['fallback_reason'] for r in cpu_rows if r['fallback_reason']})) or 'none'})."] if cpu_rows else
          ["Language-model latency on the free CPU: not yet measured."]),
        "Fallback reasons in the table rows: " + (", ".join(sorted({
            r["fallback_reason"] for r in own_rows + obliqa_rows if r["mode"] == "llm" and r["fallback_reason"]
        })) or "none") + "; a fallback answer is the passage-based answer and is scored as shown.",
        f"Accuracy rows were generated on HF Jobs {args.hardware_own} for the own sets and "
        f"{args.hardware_obliqa} for ObliQA. The Space answers on CPU, so its fallback rate and latency "
        "are the CPU figures above. The job latencies in tests/llm_results.json are not comparable with each "
        "other: the extractive median was "
        f"{gpu_latency['Set 4', 'extractive']['median']:g} s on set 4 (embedder and cross-encoder on the CPU) and "
        f"{gpu_latency[FULL, 'extractive']['median']:g} s on ObliQA (on the GPU).",
        "The extractive answers in this table come from the round-2 quote selection; round 3 changed it "
        "(see the quote-selection table), so the extractive rows here are not the current app's answers.",
    ])
    frozen_ids = json.loads((HERE / "frozen" / "obliqa_llm_sample_ids.json").read_text(encoding="utf-8"))
    n_full = len(frozen_ids[FULL])
    write_json(args.out, {
        "sets": [{"label": label, "status": status, "modes": {
            mode: mode_metrics([r for r in own_rows + obliqa_rows
                                if row_key(r)[:2] == (group, mode)], group, mode, n_full)
            for mode in MODES}} for group, label, status in sets],
        "hardware": {"own_sets": args.hardware_own, "obliqa": args.hardware_obliqa},
        "latency_cpu": latency_cpu if cpu_rows else {},
        "judge_check": check, "repass_partial": repass, "notes": notes,
    })


def format_score(value):
    return "N/A" if value is None else f"{value:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, command in (("own", own), ("obliqa", obliqa)):
        run = sub.add_parser(name)
        run.add_argument("--out-dir", type=Path, required=True)
        run.set_defaults(command_func=command)
    run.add_argument("--ids", type=Path, default=HERE / "frozen" / "obliqa_llm_sample_ids.json")
    run.add_argument("--cache", type=Path, default=Path("~/.cache/obliqa").expanduser())

    summary = sub.add_parser("summarize")
    summary.add_argument("--own-rows", type=Path, default=HERE / "llm_rows_own.jsonl")
    summary.add_argument("--obliqa-rows", type=Path, default=HERE / "obliqa_llm_rows.jsonl")
    summary.add_argument("--hardware-own", default="l4x1 (answer model on the GPU in float32, embedder and cross-encoder on the CPU)")
    summary.add_argument("--hardware-obliqa", default="l4x1 (answer model, embedder and cross-encoder on the GPU)")
    summary.add_argument("--latency-rows", type=Path, default=HERE / "latency_rows_cpu.jsonl")
    summary.add_argument("--hardware-latency", default="cpu-basic (2 vCPU, the free Space hardware)")
    timing = sub.add_parser("latency")
    timing.add_argument("--out", type=Path, default=HERE / "latency_rows_cpu.jsonl")
    timing.add_argument("--limit", type=int, default=30)
    timing.set_defaults(command_func=latency_run)
    summary.add_argument("--out", type=Path, default=HERE / "llm_results.json")
    summary.set_defaults(command_func=summarize)

    sanitize = sub.add_parser("strip")
    sanitize.add_argument("--in", dest="input", type=Path, required=True)
    sanitize.add_argument("--out", type=Path, default=HERE / "obliqa_llm_rows.jsonl")
    sanitize.set_defaults(command_func=strip)
    for command in (summary, sanitize):
        command.add_argument("--judge-rows", type=Path, default=HERE / "judge_rows.jsonl")

    args = parser.parse_args()
    if args.command in ("own", "obliqa", "latency"):
        pin_retrieval_device()
    if args.command == "obliqa":
        directory = args.out_dir.resolve()
        path = (directory / "obliqa_llm_rows_text.jsonl").resolve()
        if directory == HERE or HERE in directory.parents or HERE in path.parents:
            parser.error("--out-dir must be outside tests/ because the rows contain corpus text")
    args.command_func(args)


if __name__ == "__main__":
    main()
