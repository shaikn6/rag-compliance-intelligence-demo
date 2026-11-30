"""Accuracy and abstention checks on the bundled documents.

Run from the repo root:  python -m pytest tests
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import rag.generator as generator
import rag.llm_generator as llm_generator
import report
from rag.document_loader import DocumentChunk, DocumentLoader
from rag.generator import _sentence_body
from rag.llm_generator import LLMGenerator, _flag_unverified, unverified_numbers
from rag.retriever import RetrievalResult, split_sentences
from tests import eval_set
from tests.evaluate import DOCS, build_pipeline, recall, run


@pytest.fixture(scope="module")
def pipeline():
    return build_pipeline()


def test_known_questions_all_answered(pipeline):
    assert recall(pipeline, eval_set.KNOWN) == []


def test_out_of_corpus_abstains(pipeline):
    for q in ("What is the capital of France?", "What does MiFID II require for trade reporting?"):
        r = pipeline.query(q)
        assert r.abstained and r.citations == [] and "Not found" in r.answer


def test_split_sentences_keeps_headings_as_labels():
    text = (
        "3.1 Right of Access (Article 15)\n"
        "Data subjects may get a copy. Requests must be fulfilled\n"
        "within one month.\n"
        "SECTION 4: DATA BREACH NOTIFICATION\n"
        "4.1 Internal Detection\n"
        "components: 1. Control Environment: tone."
    )
    s3, s4 = "SECTION 3: DATA SUBJECT RIGHTS", "SECTION 4: DATA BREACH NOTIFICATION"
    assert split_sentences(text, s3) == [
        (s3, "3.1 Right of Access (Article 15)", "Data subjects may get a copy."),
        (s3, "3.1 Right of Access (Article 15)", "Requests must be fulfilled within one month."),
        (s4, "4.1 Internal Detection", "components: 1. Control Environment: tone."),
    ]


def test_every_sentence_is_labelled_with_its_own_section():
    """The section given for a sentence is the last SECTION heading above it in the document."""
    docs = {p.stem: p.read_text() for p in DOCS.glob("*.txt")}
    for chunk in DocumentLoader().load_directory(DOCS):
        doc = docs[chunk.source_doc]
        for section, _, sentence in split_sentences(chunk.text, chunk.start_section):
            pattern = r"\s+".join(map(re.escape, sentence.split()))
            pos = re.compile(pattern).search(doc, chunk.char_start).start()
            above = re.findall(r"^SECTION \d+:.*$", doc[:pos], re.M)
            expected = above[-1].strip() if above else "General"  # title lines before SECTION 1
            assert section == expected, (chunk.chunk_id, sentence[:60])


def test_citation_names_the_cited_sentences_section(pipeline):
    r = pipeline.query("How quickly must access be revoked for terminated employees under SOX ITGC?")
    assert "24 hours" in r.answer
    assert r.citations[0].marker == "[sox_controls §SECTION 4: IT GENERAL CONTROLS (ITGCs)]"
    assert "Terminated employees" in r.citations[0].excerpt


def test_fast_answer_leads_with_the_fact_and_quotes_verbatim(pipeline):
    for q in (
        "What is the CTR reporting threshold?",
        "What is the CTR threshold?",
        "What is the CTR threshold for filing a Currency Transaction Report?",
    ):
        answer = pipeline.query(q).answer
        # The first quoted sentence ends at its citation marker.
        assert "10,000" in answer.split(" [", 1)[0], answer
        # Quotes keep the document's own capitalisation.
        assert "Financial institutions must file a Currency Transaction Report" in answer


def test_extractive_quote_names_the_actor_asked_about(pipeline):
    q = "Within how many days must individuals be notified of a HIPAA breach?"
    r = pipeline.query(q)
    assert not r.abstained
    first_quote = r.answer.split(" [", 1)[0]
    assert "4.1 Notification to Individuals" in first_quote
    assert "60 calendar days" in first_quote


def test_extractive_answer_does_not_repeat_a_sentence(pipeline):
    for q in (
        "How many days does a firm have to file a SAR with FinCEN?",
        "How often must service accounts be reviewed?",
        "What is a data processor?",
        "Can data be processed further for research purposes?",
    ):
        r = pipeline.query(q)
        quotes = re.split(r"\s*\[[^\]\n]*§[^\]\n]*\]\.?\s*", r.answer)
        bodies = [_sentence_body(quote) for quote in quotes if quote]
        for i, body in enumerate(bodies):
            for j, other in enumerate(bodies):
                if i != j:
                    assert body not in other, (q, body, other)


def test_dedupe_keeps_the_complete_sentence(monkeypatch):
    section = "SECTION 4: REPORTING"
    bare = "The compliance team reviews SARs and makes the determination."
    full = f"4.1 Suspicious Activity Reports (SARs): {bare}"
    fragment = "SARs and makes the determination."
    unrelated = "Records must be retained for five years."
    results = []
    for i, quote in enumerate((full, bare, fragment, unrelated)):
        chunk = DocumentChunk(str(i), quote, "aml_policy", section, 0, len(quote))
        results.append(RetrievalResult(
            chunk, 0.5, chunk.source_doc, section,
            sentences=[(1.0 - i * 0.1, quote, 0.5, section)],
        ))

    class StubReranker:
        def predict(self, pairs, show_progress_bar=False):
            scores = {full: 3.0, bare: 4.0, fragment: 5.0, unrelated: 2.0}
            return np.array([scores[quote] for _, quote in pairs])

    monkeypatch.setattr(generator, "_reranker", StubReranker)
    r = generator.MockGenerator().generate("Who reviews SARs?", results)
    quotes = re.split(r"\s*\[[^\]\n]*§[^\]\n]*\]\.?\s*", r.answer)
    assert [quote for quote in quotes if quote] == [full, unrelated]


def test_quoted_chunks_share_one_citation(monkeypatch):
    section = "SECTION 4: REPORTING"
    quotes = ["The compliance team reviews SARs.", "Records must be retained for five years."]
    results = []
    for i, quote in enumerate(quotes):
        chunk = DocumentChunk(str(i), quote, "aml_policy", section, 0, len(quote))
        results.append(RetrievalResult(
            chunk, 0.5, chunk.source_doc, section,
            sentences=[(1.0 - i * 0.1, quote, 0.5, section)],
        ))

    class StubReranker:
        def predict(self, pairs, show_progress_bar=False):
            return np.array([3.0, 2.0])

    monkeypatch.setattr(generator, "_reranker", StubReranker)
    r = generator.MockGenerator().generate("What are the reporting rules?", results)
    assert r.quoted_chunk_ids == ["0", "1"]
    assert len(r.citations) == 1
    assert r.citations == [generator.Citation(
        marker=f"[aml_policy §{section}]", source_doc="aml_policy", section=section,
        score=0.5, excerpt=quotes[0], chunk_id="0",
    )]
    assert r.answer == f"{quotes[0]} [aml_policy §{section}] {quotes[1]} [aml_policy §{section}]."


def test_unknown_names_abstain(pipeline):
    # FINRA is not in the corpus; the name check must catch it (HIPAA now is in the corpus).
    r = pipeline.query("What are the FINRA rules for broker-dealers?")
    assert r.abstained and "FINRA" in r.answer
    # Names the documents do use do not trigger it.
    assert pipeline._retriever.unknown_terms("Which SOX section covers CEO and CFO certification?") == []
    # In Title Case only acronyms count as names.
    assert not pipeline.query("How Quickly Must Access Be Revoked For Terminated Employees?").abstained


def test_nearby_rules_in_document_words_abstain(pipeline):
    """Questions about rules the documents never cover, worded with words they do use."""
    for q in (
        "How does the SEC regulate investment advisers?",
        "What does the EU's sixth anti-money laundering directive add to money laundering offences?",
        "What does the Corporate Transparency Act require for beneficial ownership reports to FinCEN?",
        "What does EU Regulation 833/2014 require for sanctions screening?",
        "What activities does the Bank Holding Company Act restrict?",
    ):
        r = pipeline.query(q)
        assert r.abstained and r.citations == [], q
    r = pipeline.query("Which article gives the right to object?")
    assert not r.abstained and "Article 21" in r.answer


CTR_QUESTION = "What is the CTR threshold?"
CITATION_MARKER = re.compile(r"\[[^\]\n]*§[^\]\n]*\]")


def test_results_file_matches_a_fresh_run():
    saved = report.load("results_own.json")
    if saved is None:
        pytest.skip("results_own.json is missing")
    fresh = run()
    assert [(r["label"], r["kind"], r["cells"]) for r in fresh["rows"]] == [
        (r["label"], r["kind"], r["cells"]) for r in saved["rows"]
    ]


def test_published_frozen_scoring_script_reproduces_results(tmp_path):
    here = Path(__file__).parent
    frozen = here / "frozen"
    script = frozen / "evaluate_llm_scoring_pass.py"
    first_block = (frozen / "scoring_code.sha256.txt").read_text(
        encoding="utf-8"
    ).split("frozen_utc", 1)[0]
    hashes = {
        path: digest
        for digest, path in re.findall(r"^([0-9a-f]{64})  (.+)$", first_block, re.M)
    }
    assert hashlib.sha256(script.read_bytes()).hexdigest() == hashes["tests/evaluate_llm.py"]

    spec = importlib.util.spec_from_file_location("evaluate_llm_scoring_pass", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.HERE = here
    out = tmp_path / "old.json"
    module.summarize(argparse.Namespace(
        own_rows=here / "llm_rows_own.jsonl",
        obliqa_rows=here / "obliqa_llm_rows.jsonl",
        judge_rows=here / "judge_rows.jsonl",
        latency_rows=here / "latency_rows_cpu.jsonl",
        hardware_latency="x",
        hardware_own="x",
        hardware_obliqa="x",
        out=out,
    ))

    old_sets = json.loads(out.read_text(encoding="utf-8"))["sets"]
    current = report.load("llm_results.json")
    assert current is not None, "tests/llm_results.json is missing"
    current_sets = current["sets"]
    assert [s["label"] for s in old_sets] == [s["label"] for s in current_sets]
    for old, new in zip(old_sets, current_sets):
        for mode, metrics in old["modes"].items():
            for key, value in metrics.items():
                assert new["modes"][mode][key] == value, (old["label"], mode, key)


def test_code_matches_current_manifest():
    manifest = Path(__file__).parent / "frozen" / "current_code.sha256.txt"
    assert manifest.is_file(), f"Missing code manifest: {manifest}"
    entries = re.findall(
        r"^([0-9a-fA-F]{64})  (.+)$", manifest.read_text(encoding="utf-8"), re.M
    )
    required = {"rag/generator.py", "tests/evaluate.py", "tests/evaluate_llm.py"}
    missing = required - {path for _, path in entries}
    assert not missing, f"Code manifest is missing entries: {sorted(missing)}"
    root = manifest.parents[2]
    for digest, path in entries:
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest.lower(), path


def test_readme_matches_results():
    text = (report.ROOT / "README.md").read_text(encoding="utf-8")
    _, middle = text.split(report.BEGIN, 1)
    block, _ = middle.split(report.END, 1)
    assert block.strip() == report.readme_block()


def test_app_answer_end_to_end_with_stub_model(monkeypatch):
    monkeypatch.setattr(LLMGenerator, "start_loading", lambda self: None)
    import app

    monkeypatch.setattr(app.LLM, "_model", object())
    monkeypatch.setattr(app.LLM, "_loaded", threading.Event())
    app.LLM._loaded.set()
    monkeypatch.setattr(app.LLM, "_complete", lambda messages, max_time: (
        "The CTR threshold is $10,000 [1]. It is filed within 3 days [2].", True
    ))
    assert app.use_llm.value is False  # the extractive answer is the default
    body, src, sc = list(app.answer(CTR_QUESTION, True))[-1]
    assert "10,000" in body
    assert "[1]" not in body and "[2]" not in body
    markers = CITATION_MARKER.findall(body.split("**Answer engine:**", 1)[0])
    assert markers and all(marker in src for marker in markers)
    assert "Unverified numbers" in body and "3" in body.split("Unverified numbers", 1)[1]
    assert "Answerability score" in body
    assert "quoted in the answer" in sc

    body, _, _ = list(app.answer(CTR_QUESTION, False))[-1]
    assert "10,000" in body and "SAR" not in body

    for use_llm in (False, True):
        body, src, sc = list(app.answer("What is the capital of France?", use_llm))[-1]
        assert "Not found" in body
        assert "No answer was given" in src
        assert "quoted in the answer" not in sc


@pytest.fixture
def stub_llm(monkeypatch):
    monkeypatch.setattr(LLMGenerator, "start_loading", lambda self: None)
    return LLMGenerator()


def test_llm_mode_falls_back_when_model_unavailable(pipeline, stub_llm):
    stub_llm._loaded.set()
    results = pipeline._retriever.retrieve(CTR_QUESTION)
    answer = stub_llm.generate(CTR_QUESTION, results)
    assert "10,000" in answer.answer and "passage-based answer" in answer.answer
    assert answer.fallback_reason == "failed to load"


def test_llm_deadline_when_loading(pipeline, stub_llm, monkeypatch):
    monkeypatch.setattr(llm_generator, "REQUEST_BUDGET_S", 0.5)
    results = pipeline._retriever.retrieve(CTR_QUESTION)
    start = time.monotonic()
    answer = stub_llm.generate(CTR_QUESTION, results)
    assert time.monotonic() - start < 20  # far below the 60 s it used to wait
    assert "still loading" in answer.fallback_reason
    assert "passage-based answer" in answer.answer


def test_llm_deadline_when_busy(pipeline, stub_llm, monkeypatch):
    monkeypatch.setattr(llm_generator, "REQUEST_BUDGET_S", 0.5)
    stub_llm._model = object()
    stub_llm._loaded.set()
    results = pipeline._retriever.retrieve(CTR_QUESTION)
    with stub_llm._generate_lock:
        start = time.monotonic()
        answer = stub_llm.generate(CTR_QUESTION, results)
        assert time.monotonic() - start < 20  # far below the 60 s it used to wait
    assert "busy" in answer.fallback_reason


def test_llm_out_of_range_citation_removed(pipeline, stub_llm, monkeypatch):
    stub_llm._model = object()
    stub_llm._loaded.set()
    monkeypatch.setattr(stub_llm, "_complete", lambda messages, max_time: (
        "See [9]. The threshold is $10,000 [1].", True
    ))
    answer = stub_llm.generate(CTR_QUESTION, pipeline._retriever.retrieve(CTR_QUESTION))
    assert "[9]" not in answer.answer
    assert "not provided" in answer.answer
    assert CITATION_MARKER.search(answer.answer)


@pytest.mark.skipif(os.environ.get("RUN_REAL_MODEL") != "1", reason="requires RUN_REAL_MODEL=1")
def test_real_model_answer(pipeline):
    llm = LLMGenerator()
    llm.start_loading()
    # The first download takes longer than one request's budget.
    assert llm._loaded.wait(1800) and llm.ready
    answer = llm.generate(CTR_QUESTION, pipeline._retriever.retrieve(CTR_QUESTION))
    assert answer.fallback_reason is None
    assert "10,000" in answer.answer
    assert set(CITATION_MARKER.findall(answer.answer)) <= {c.marker for c in answer.citations}


def test_number_guard_flags_fabricated_numbers():
    evidence = "Transactions over $10,000 require a Currency Transaction Report."
    assert _flag_unverified("The CTR threshold is $10,000.", evidence) == "The CTR threshold is $10,000."
    flagged = _flag_unverified("The CTR threshold is $25,000.", evidence)
    assert "⚠️" in flagged and "25000" in flagged
    assert _flag_unverified("See passages [1, 2] and [4–6].", evidence) == "See passages [1, 2] and [4–6]."

    context = "[1] The SAR must be filed within 30 calendar days."
    assert unverified_numbers("File within 3 days [1].", context) == ["3"]


def test_load_keeps_the_pipelines_embedding_model(tmp_path, monkeypatch):
    """A loaded store must be queried with the model the pipeline embeds with, not the default."""
    import rag.vector_store as vector_store
    from rag.pipeline import RAGPipeline

    monkeypatch.setattr(vector_store, "_HMAC_KEY", b"test-key")
    model = "sentence-transformers/paraphrase-MiniLM-L3-v2"
    pipe = RAGPipeline(model_name=model)
    pipe.index_chunks([DocumentChunk("c0", "text", "doc", "General", 0, 4, embedding=np.ones(384, dtype=np.float32))])
    pipe.save(tmp_path)

    pipe.load(tmp_path)

    assert pipe.index_size == 1
    assert pipe._retriever._model_name == model
