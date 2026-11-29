"""Score ObliQA retrieval and abstention, including a document hold-out.

Run from the repository root: python -m tests.evaluate_obliqa --split test
Rows checkpoint each question. Use separate rows/out files for different runs.
Only the optional sample export contains text; never commit that file.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import shutil
import ssl
import time
from typing import List
import urllib.request

# Initialise both native runtimes consistently before importing FAISS or Torch.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import faiss
import numpy as np
from huggingface_hub import hf_hub_download
from rank_bm25 import BM25Okapi
from sklearn.metrics import roc_auc_score

from rag.document_loader import DocumentChunk, DocumentLoader
from rag.pipeline import RAGPipeline
from rag.retriever import RetrievalResult, Retriever, RERANK_MODEL, tokenize

DATA_REV = "53d87b5b72f9450c56e90cbde216885c8021dbf7"
CORPUS_REV = "c1b2c3c04aee1f6ce75f76106ce13af672d48e02"
HELD_OUT = set(range(3, 40, 3))
THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.92, 0.95)
BM25_BASELINE = "rank_bm25 BM25Okapi, rag.retriever.tokenize"


def wilson(k, n):
    if not n:
        return [None, None]
    z = 1.959963984540054
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, center - half), min(1.0, center + half)]


def bootstrap_mean(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return [None, None]
    rng = np.random.default_rng(0)
    means = []
    # Bound memory for the full split.
    for _ in range(100):
        indices = rng.integers(len(values), size=(100, len(values)))
        means.extend(values[indices].mean(axis=1))
    return np.percentile(means, [2.5, 97.5]).tolist()


def proportion(values):
    values = list(values)
    k, n = sum(values), len(values)
    return {"value": k / n if n else None, "ci95": wilson(k, n), "k": k, "n": n}


def mean_metric(values):
    values = list(values)
    return {"value": float(np.mean(values)) if values else None,
            "ci95": bootstrap_mean(values), "k": None, "n": len(values)}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 4)
    return value


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def print_json(path):
    print("OBLIQA_JSON_BEGIN")
    print(path.read_text(encoding="utf-8"), end="")
    print("OBLIQA_JSON_END")


def gold_keys(question):
    return {(int(p["DocumentID"]), str(p["PassageID"])) for p in question["Passages"]}


def chunk_key(chunk):
    return int(chunk.source_doc), chunk.section


def shuffled(items, limit):
    items = list(items)
    random.Random(0).shuffle(items)
    return items[:limit] if limit is not None else items


def load_data(cache, split):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"ObliQA_{split}.json"
    if not path.exists():
        downloaded = hf_hub_download("RegNLP/ObliQA", f"ObliQA/ObliQA_{split}.json",
                                     repo_type="dataset", revision=DATA_REV, cache_dir=str(cache))
        shutil.copyfile(downloaded, path)
    questions = json.loads(path.read_text(encoding="utf-8"))
    corpus = []
    cert = Path("/etc/ssl/cert.pem")
    context = ssl.create_default_context(cafile=str(cert) if cert.exists() else None)
    for i in range(1, 41):
        path = cache / "corpus" / f"{i}.json"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = (f"https://raw.githubusercontent.com/RegNLP/ObliQADataset/{CORPUS_REV}/"
                   f"StructuredRegulatoryDocuments/{i}.json")
            with urllib.request.urlopen(url, context=context) as response:
                data = response.read()
            json.loads(data)
            path.write_bytes(data)
        corpus.extend(json.loads(path.read_text(encoding="utf-8")))
    return questions, corpus


def results_to_json(results):
    output = []
    for result in results:
        item = asdict(result)
        item["chunk"] = {k: item["chunk"][k] for k in
                         ("chunk_id", "text", "source_doc", "section")}
        item["sentences"] = [list(s) for s in result.sentences]
        output.append(item)
    return output


def results_from_json(items) -> List[RetrievalResult]:
    results = []
    for item in items:
        chunk = DocumentChunk(**item["chunk"], char_start=0, char_end=len(item["chunk"]["text"]))
        results.append(RetrievalResult(chunk=chunk, **{
            k: ([tuple(s) for s in v] if k == "sentences" else v)
            for k, v in item.items() if k != "chunk"}))
    return results


def score_ranking(row, chunks, gold, prefix=""):
    seen, ap = set(), 0.0
    first = None
    for rank, chunk in enumerate(chunks, 1):
        key = chunk_key(chunk)
        if key in gold and key not in seen:
            seen.add(key)
            if first is None:
                first = rank
            ap += len(seen) / rank
    row[prefix + "first_gold_rank"] = first
    row[prefix + "recall10"] = len(seen) / len(gold)
    row[prefix + "ap10"] = ap / len(gold)


def query_row(pipeline, question, run, bm25=None):
    retriever = pipeline._retriever
    relevance = retriever.relevance
    scores = []

    def capture(q, results):
        if not scores:
            scores.append(relevance(q, results))
        return scores[0]

    # Reuse query's cross-encoder scores; unknown-term queries still need p.
    retriever.relevance = capture
    try:
        response = pipeline.query(question["Question"])
        results = response.retrieval_results
        best = max((r.sentence_similarity for r in results), default=0.0)
        p = RAGPipeline.answerability(best, *capture(question["Question"], results))
    finally:
        retriever.relevance = relevance
    unknown = bool(retriever.unknown_terms(question["Question"]))
    gold = gold_keys(question)
    row = {"run": run, "QuestionID": question["QuestionID"], "n_gold": len(gold),
           "first_gold_rank": None, "recall10": None, "ap10": None, "p": p, "best_sim": best,
           "abstained": response.abstained,
           "cause": "unknown_terms" if unknown else "threshold" if response.abstained else None,
           "gold_in_top5_query": any(chunk_key(r.chunk) in gold for r in results)}
    if run == "A":
        q = question["Question"]
        ranked = retriever.retrieve(q, top_k=10)
        score_ranking(row, (r.chunk for r in ranked), gold)
        chunks = pipeline._store.chunks
        bm25_top = np.argsort(-bm25.get_scores(tokenize(q)))[:10]
        score_ranking(row, (chunks[i] for i in bm25_top), gold, "bm25_")
        query_vec = retriever._encode([q])[0]
        dense_top = pipeline._store.search(query_vec, top_k=10)
        score_ranking(row, (chunk for chunk, _ in dense_top), gold, "dense_")
    return row, results


def evaluate(pipeline, questions, run, saved, handle):
    started = time.perf_counter()
    rows, computed = [], 0
    bm25 = BM25Okapi([tokenize(c.text) or [""] for c in pipeline._store.chunks]) if run == "A" else None
    for i, question in enumerate(questions, 1):
        key = (run, question["QuestionID"])
        # Older checkpoints need a fresh query to capture sentence similarity.
        if key not in saved or "best_sim" not in saved[key]:
            row, _ = query_row(pipeline, question, run, bm25)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            saved[key] = row
            computed += 1
        rows.append(saved[key])
        if i % 100 == 0:
            print(f"{run}: {i}/{len(questions)}; elapsed {time.perf_counter() - started:.1f}s", flush=True)
    print(f"{run}: {len(rows)} questions, {computed} computed, {len(rows) - computed} resumed", flush=True)
    return rows


def abstention_metrics(rows):
    return {"abstain_rate": proportion(r["abstained"] for r in rows),
            "by_cause": {cause: proportion(r["cause"] == cause for r in rows)
                         for cause in ("unknown_terms", "threshold")},
            "mean_p": mean_metric(r["p"] for r in rows)}


def ranking_metrics(rows):
    metrics = abstention_metrics(rows)
    metrics.update({f"hit@{k}": proportion(r["first_gold_rank"] is not None and
                                          r["first_gold_rank"] <= k for r in rows)
                    for k in (1, 5, 10)})
    metrics["recall@10"] = mean_metric(r["recall10"] for r in rows)
    metrics["MAP@10"] = mean_metric(r["ap10"] for r in rows)
    metrics["baselines"] = {}
    for name in ("bm25", "dense"):
        first, recall, ap = (f"{name}_{key}" for key in ("first_gold_rank", "recall10", "ap10"))
        # Missing recall marks an old checkpoint row. A scored miss still counts toward hit rates.
        scored = [r for r in rows if r.get(recall) is not None]
        metrics["baselines"][name] = {
            **{f"hit@{k}": proportion(r.get(first) is not None and r[first] <= k for r in scored)
               for k in (1, 5, 10)},
            "recall@10": mean_metric(r[recall] for r in scored),
            "MAP@10": mean_metric(r[ap] for r in rows if r.get(ap) is not None),
        }
    metrics["by_gold_in_top5_query"] = {
        str(flag).lower(): abstention_metrics([r for r in rows if r["gold_in_top5_query"] == flag])
        for flag in (True, False)}
    return metrics


def auc_metric(positive, negative):
    if not positive or not negative:
        return {"value": None, "ci95": [None, None], "k": None, "n": len(positive) + len(negative)}
    labels = np.array([1] * len(positive) + [0] * len(negative))
    scores = np.array([r["p"] for r in positive + negative])
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(10000):
        idx = rng.integers(len(scores), size=len(scores))
        if len(np.unique(labels[idx])) == 2:
            samples.append(roc_auc_score(labels[idx], scores[idx]))
    return {"value": float(roc_auc_score(labels, scores)),
            "ci95": np.percentile(samples, [2.5, 97.5]).tolist(), "k": None, "n": len(scores)}


def holdout_metrics(positive, negative):
    return {"answerable_B": abstention_metrics(positive),
            "unanswerable_B": abstention_metrics(negative), "AUROC": auc_metric(positive, negative),
            "what-if, not the app's setting": {
                str(threshold): {name: proportion(r["cause"] == "unknown_terms" or r["p"] < threshold
                                                 for r in rows)
                                 for name, rows in (("answerable_B", positive), ("unanswerable_B", negative))}
                for threshold in THRESHOLDS}}


def holdout_sets(questions, chunks):
    kept = [c for c in chunks if int(c.source_doc) not in HELD_OUT]
    positive, negative, mixed = [], [], 0
    for question in questions:
        docs = {key[0] for key in gold_keys(question)}
        if docs.isdisjoint(HELD_OUT):
            positive.append(question)
        elif docs <= HELD_OUT:
            negative.append(question)
        else:
            mixed += 1
    def normalize(text):
        return " ".join(text.casefold().split())

    kept_text = {normalize(c.text) for c in kept}
    exact = [q for q in negative if not any(normalize(p["Passage"]) in kept_text for p in q["Passages"])]
    vectors = np.stack([c.embedding for c in kept])
    candidates = {key for q in exact for key in gold_keys(q)}
    similar = set()
    candidate_chunks = [c for c in chunks if chunk_key(c) in candidates]
    # Include every variant of duplicate passage IDs, using bounded batches.
    for start in range(0, len(candidate_chunks), 128):
        batch = candidate_chunks[start:start + 128]
        maxima = (np.stack([c.embedding for c in batch]) @ vectors.T).max(axis=1)
        similar.update(chunk_key(c) for c, score in zip(batch, maxima) if score >= 0.90)
    filtered = [q for q in exact if gold_keys(q).isdisjoint(similar)]
    counts = {"answerable_before_limit": len(positive), "unanswerable_before_filters": len(negative),
              "after_exact_filter": len(exact), "after_cosine_filter": len(filtered), "mixed_excluded": mixed}
    print(f"Hold-out counts: {counts}", flush=True)
    return kept, positive, filtered, counts


def sanity_check(pipeline, chunks):
    selected = shuffled([c for c in chunks if len(c.text.split()) >= 8], 200)
    first, ten = [], []
    for chunk in selected:
        results = pipeline._retriever.retrieve(chunk.text, top_k=10)
        first.append(bool(results) and chunk_key(results[0].chunk) == chunk_key(chunk))
        ten.append(any(chunk_key(r.chunk) == chunk_key(chunk) for r in results))
    metrics = {"rank1": proportion(first), "hit@10": proportion(ten)}
    print(f"Sanity check: {rounded(metrics)}", flush=True)
    if first and np.mean(first) < 0.5:
        print("WARNING: SANITY RANK-1 RATE BELOW 0.5; ID MAPPING IS LIKELY BROKEN!", flush=True)
    return metrics


def export_sample(args, questions, rows, pipeline):
    selected_ids = {r["QuestionID"] for r in rows if not r["abstained"]}
    selected = shuffled([q for q in questions if q["QuestionID"] in selected_ids], args.export_sample)
    output = []
    for q in selected:
        response = pipeline.query(q["Question"])
        output.append({"QuestionID": q["QuestionID"], "Question": q["Question"],
                       "gold_passages": [p["Passage"] for p in q["Passages"]],
                       "retrieval_results": results_to_json(response.retrieval_results)})
    write_json(args.sample_out, output)


def embed_corpus(corpus):
    chunks = [DocumentChunk(f"{p['DocumentID']}:{p['PassageID']}:{n}", p["Passage"],
                            str(p["DocumentID"]), str(p["PassageID"]), 0, len(p["Passage"]))
              for n, p in enumerate(corpus) if p["Passage"].strip()]
    print(f"Embedding {len(chunks)} non-empty passages", flush=True)
    DocumentLoader(model_name=RAGPipeline.DEFAULT_MODEL)._embed(chunks)
    return chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cache", type=Path, default=Path("~/.cache/obliqa").expanduser())
    parser.add_argument("--out", type=Path, default=Path("tests/obliqa_results.json"))
    parser.add_argument("--rows", type=Path, default=Path("tests/obliqa_rows.jsonl"))
    parser.add_argument("--export-sample", type=int, default=0)
    parser.add_argument("--sample-out", type=Path, default=Path("obliqa_answer_sample.json"))
    runs = parser.add_mutually_exclusive_group()
    runs.add_argument("--skip-holdout", action="store_true")
    runs.add_argument("--holdout-only", action="store_true")
    args = parser.parse_args()
    if (args.limit is not None and args.limit <= 0) or args.export_sample < 0:
        parser.error("limit must be positive and export-sample nonnegative")
    if args.holdout_only:
        args.export_sample = 0
    if args.export_sample and Path(__file__).parent.resolve() in args.sample_out.resolve().parents:
        parser.error("sample-out must be outside tests/; it contains corpus text and must not be committed")
    # Avoid the macOS FAISS/PyTorch OpenMP runtime crash on full-store searches.
    faiss.omp_set_num_threads(1)
    started = time.perf_counter()
    questions, corpus = load_data(args.cache.expanduser(), args.split)
    selected = shuffled(questions, args.limit)
    saved = {}
    if args.rows.exists():
        for line in args.rows.read_text().splitlines():
            row = json.loads(line)
            saved[(row["run"], row["QuestionID"])] = row
    signature = {"split": args.split, "limit": args.limit, "skip_holdout": args.skip_holdout,
                 "holdout_only": args.holdout_only,
                 "dataset_revision": DATA_REV, "corpus_revision": CORPUS_REV,
                 "threshold": RAGPipeline.ANSWERABLE_THRESHOLD}
    previous = json.loads(args.out.read_text()) if args.out.exists() else None
    # Completed checkpoints need no model/index/sanity recomputation.
    if previous and previous.get("resume_config") == signature:
        expected = previous["completed_pairs"]
        sample_ready = not args.export_sample
        if args.export_sample and args.sample_out.exists():
            eligible = [q for q in selected if ("A", q["QuestionID"]) in saved
                        and not saved[("A", q["QuestionID"])]["abstained"]]
            sample_ids = [q["QuestionID"] for q in shuffled(eligible, args.export_sample)]
            exported = json.loads(args.sample_out.read_text(encoding="utf-8"))
            sample_ready = [q["QuestionID"] for q in exported] == sample_ids
        # Hold-out-only runs exist to record best_sim; older full runs resume without it.
        if sample_ready and all((run, qid) in saved and (not args.holdout_only or "best_sim" in saved[(run, qid)])
                                for run, qid in expected):
            groups = {run: [saved[(r, qid)] for r, qid in expected if r == run]
                      for run in ("A", "answerable_B", "unanswerable_B")}
            if "A" in previous:
                previous["A"] = ranking_metrics(groups["A"])
                previous["config"]["bm25_baseline"] = BM25_BASELINE
            if "B" in previous:
                previous["B"] = holdout_metrics(groups["answerable_B"], groups["unanswerable_B"])
            previous["timings_seconds"]["resume"] = time.perf_counter() - started
            write_json(args.out, rounded(previous))
            if previous["sanity"] is not None:
                print(f"Sanity check (checkpoint): {previous['sanity']}")
            print(f"Resumed {len(expected)} rows; no retrieval or model computation.")
            print(json.dumps(rounded({k: previous[k] for k in ("A", "B") if k in previous}), indent=2))
            print_json(args.out)
            return
    t = time.perf_counter()
    chunks = embed_corpus(corpus)
    timings = {}
    sanity = None
    if not args.holdout_only:
        pipeline = RAGPipeline()
        pipeline.index_chunks(chunks)
        timings["embedding_index"] = time.perf_counter() - t
        t = time.perf_counter()
        sanity = sanity_check(pipeline, chunks)
        timings["sanity"] = time.perf_counter() - t
    else:
        timings["embedding"] = time.perf_counter() - t
    summary = {"dataset": "RegNLP/ObliQA", "dataset_revision": DATA_REV,
               "corpus": "RegNLP/ObliQADataset", "corpus_revision": CORPUS_REV,
               "licence_notes": {"questions": "apache-2.0", "corpus": "No licence; IDs-only metrics and rows. Explicit sample exports contain text; do not commit."},
               "split": args.split, "n_questions_split": len(questions), "n_corpus": len(corpus),
               "n_nonempty_corpus": len(chunks), "held_out_documents": sorted(HELD_OUT),
               "config": {"top_k": RAGPipeline.DEFAULT_TOP_K, "ranking_top_k": 10,
                          "answerable_threshold": RAGPipeline.ANSWERABLE_THRESHOLD,
                          "embedding_model": RAGPipeline.DEFAULT_MODEL,
                          "retriever_model": Retriever.DEFAULT_MODEL, "reranker_model": RERANK_MODEL,
                          "bootstrap_resamples": 10000, "seed": 0, "faiss_threads": 1},
               "resume_config": signature, "sanity": sanity}
    args.rows.parent.mkdir(parents=True, exist_ok=True)
    with args.rows.open("a", encoding="utf-8") as handle:
        completed = []
        if not args.holdout_only:
            summary["config"]["bm25_baseline"] = BM25_BASELINE
            t = time.perf_counter()
            rows = evaluate(pipeline, selected, "A", saved, handle)
            timings["A"] = time.perf_counter() - t
            summary["A"] = ranking_metrics(rows)
            completed = [("A", q["QuestionID"]) for q in selected]
            if args.export_sample:
                export_sample(args, selected, rows, pipeline)
        if not args.skip_holdout:
            t = time.perf_counter()
            kept, positive, negative, counts = holdout_sets(questions, chunks)
            positive, negative = shuffled(positive, args.limit), shuffled(negative, args.limit)
            other = RAGPipeline()
            other.index_chunks(kept)
            pos_rows = evaluate(other, positive, "answerable_B", saved, handle)
            neg_rows = evaluate(other, negative, "unanswerable_B", saved, handle)
            summary["holdout_counts"] = counts
            summary["B"] = holdout_metrics(pos_rows, neg_rows)
            completed += [(run, q["QuestionID"]) for run, items in
                          (("answerable_B", positive), ("unanswerable_B", negative)) for q in items]
            timings["B"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - started
    summary["timings_seconds"] = timings
    summary["completed_pairs"] = completed
    write_json(args.out, rounded(summary))
    print(json.dumps(rounded({k: summary[k] for k in ("A", "B") if k in summary}), indent=2))
    print_json(args.out)


if __name__ == "__main__":
    main()
