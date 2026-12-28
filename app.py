"""Gradio demo — RAG Compliance Intelligence.

Natural-language Q&A across AML / GDPR / SOX / HIPAA / CCPA / PCI DSS compliance
documents with cited sources. FAISS + sentence-transformers + offline generator
(no API key).
"""
from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).parent))
import report
from rag.llm_generator import LLMGenerator, REQUEST_BUDGET_S
from rag.pipeline import RAGPipeline

# Build the index once at startup.
PIPELINE = RAGPipeline()
DOCS = Path(__file__).parent / "data" / "sample_docs"
INDEXED = PIPELINE.index_directory(DOCS)
PIPELINE.query("What is the CTR threshold?")  # loads the cross-encoder before the first visitor
# Second pipeline whose answers are written by a small language model, loaded in
# the background from startup so the first request does not pay for the download.
LLM = LLMGenerator()
LLM.start_loading()
PIPELINE_LLM = RAGPipeline(generator=LLM)
PIPELINE_LLM.index_directory(DOCS)

SAMPLES = [
    "What is the SAR filing threshold?",
    "When must a data breach be reported to authorities?",
    "What are the GDPR rights of data subjects?",
    "What is the CTR reporting threshold?",
    "What internal control over financial reporting does SOX require management to assess?",
    "What is Enhanced Due Diligence?",
    "How long must AML records be retained?",
    "Within how many days must individuals be notified of a HIPAA breach?",
    "How long does a business have to respond to a CCPA consumer request?",
    "What is the minimum password length under PCI DSS version 4.0?",
]


def llm_checkbox_label() -> str:
    results = report.load("llm_results.json") or {}
    latency = results.get("latency_cpu", {})
    detail = ""
    if latency.get("n"):
        fallback = latency["fallback"]
        detail = (
            f"Qwen2.5-1.5B on the free 2-vCPU CPU: median {latency['median']:g} s, up to {latency['max']:g} s "
            f"in {latency['n']} measured answers to tuned questions, {fallback['k']} of which fell back to the passage-based "
            f"answer; after {REQUEST_BUDGET_S:.0f} s, or "
        )
    return (
        f"Opt in: write the answer with the language model instead ({detail}if the model cannot load, "
        "the passage-based answer is shown). Left unchecked, the answer quotes the best passages."
    )


def answer(question: str, use_llm: bool):
    if not question or not question.strip():
        yield "Enter a question above.", "", ""
        return
    if len(question) > 600:
        yield "Question is too long — please ask a focused question under 600 characters.", "", ""
        return
    if use_llm and not LLM.ready:
        yield (
            "### Answer\n_Loading the language model (about 3 GB, downloaded after each restart). "
            f"The passage-based answer is shown if the model is not ready within {REQUEST_BUDGET_S:.0f} seconds._",
            "",
            "",
        )
    r = (PIPELINE_LLM if use_llm else PIPELINE).query(question)
    engine = "Qwen2.5-1.5B language model" if use_llm else "passage extraction"
    # Distinct source documents the answer is grounded in — the compliance regime(s).
    regimes = list(dict.fromkeys(c.source_doc for c in r.citations))
    grounded = f"  ·  **Grounded in:** {', '.join(regimes)}" if regimes else ""
    if r.answerability is not None:
        answerability = (
            f"**Answerability score:** {r.answerability:.2f} "
            f"(answers at {RAGPipeline.ANSWERABLE_THRESHOLD:.2f} or above)"
        )
    else:
        answerability = "**Refused:** names the documents never use"
    meta = (
        f"**Answer engine:** {engine}  ·  "
        f"{answerability}  ·  "
        f"**Latency:** {r.latency_ms:.0f} ms  ·  "
        f"**Citations:** {len(r.citations)}{grounded}"
    )
    if use_llm and r.fallback_reason:
        meta += f"  ·  **Fallback:** {r.fallback_reason}"
    if use_llm and r.unverified:
        meta += f"  ·  **Unverified numbers:** {', '.join(r.unverified)}"
    sources = ""
    for c in r.citations:
        sources += f"- **{c.marker}** — {c.excerpt[:180].strip()}…\n"
    quoted = set(r.quoted_chunk_ids) if not r.abstained else set()
    scores = ""
    for res in r.retrieval_results[:5]:
        bar = "█" * max(1, round(res.score * 20))
        start = res.chunk.start_section
        section = start if start == res.section else f"{start[:30]} → {res.section[:30]}"
        mark = " ← quoted in the answer" if res.chunk.chunk_id in quoted else ""
        scores += f"- `{res.score:.3f}` {bar}  {res.source_doc} §{section}{mark}\n"
    body = f"### Answer\n{r.answer}\n\n{meta}"
    if r.abstained:
        src = "### Sources\n_No answer was given, so no passage is cited._"
    elif sources:
        src = f"### 📎 Cited sources — the answer is grounded in these passages\n{sources}"
    else:
        src = ""
    sc = f"### Retrieved passages (ranked by the semantic + keyword blend)\n{scores}" if scores else ""
    yield body, src, sc


with gr.Blocks(title="RAG Compliance Intelligence", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# ⚖️ RAG Compliance Intelligence\n"
        "Ask questions across **AML, GDPR, SOX, HIPAA, CCPA, and PCI DSS** compliance documents — "
        "answers come with cited sources. FAISS + sentence-transformers, no API key. By default the answer quotes the best-matching sentences verbatim. A small local language model (Qwen2.5-1.5B) can write the answer instead (opt-in checkbox); it is not the default because in the measurements it was not more accurate than the quoted answer, 7 of its 87 answered ObliQA questions (85 written answers, 2 refusals) contained a number not in the passages, and 9 of 29 answers on the free CPU fell back to the quoted answer. Check the cited sources.  \n"
        f"*{INDEXED} document chunks indexed · "
        "source in the Files tab*"
    )
    with gr.Row():
        q = gr.Textbox(
            label="Your question",
            placeholder="e.g. What is the threshold for filing a Currency Transaction Report?",
            scale=4,
        )
        btn = gr.Button("Ask", variant="primary", scale=1)
    use_llm = gr.Checkbox(
        label=llm_checkbox_label(),
        value=False,  # measured: no accuracy gain, invented numbers, frequent fallbacks
    )
    gr.Examples(SAMPLES, inputs=q, label="Sample questions")
    out = gr.Markdown()
    src = gr.Markdown()
    sc = gr.Markdown()
    # Several requests at once, so fast answers do not queue behind a slow model answer
    # (the model itself answers one request at a time).
    btn.click(answer, inputs=[q, use_llm], outputs=[out, src, sc], concurrency_limit=4)
    q.submit(answer, inputs=[q, use_llm], outputs=[out, src, sc], concurrency_limit=4)

    with gr.Accordion("How it works & measured evaluation", open=False):
        gr.Markdown(
            "**Retrieval:** sentence-transformers `all-MiniLM-L6-v2` embeddings in a FAISS `IndexFlatIP`, blended 50/50 with BM25 keyword scores; passages are ranked by that blend. "
            "The `ms-marco-MiniLM-L-12-v2` cross-encoder does not re-rank passages: it scores the question against the top sentences and passages for the refusal rule, and in fast mode it orders the candidate sentences for quotation (best first).\n\n"
            "**Refusal:** a logistic answerability estimate must reach **0.92** or the app refuses rather than guess; questions naming terms the documents never use (e.g. FINRA) are refused outright.\n\n"
            "**Measured on this Space's own question sets** (`python -m tests.evaluate`). "
            "An answer counts as correct when it contains the expected fact after normalization. "
            "The question sets were written from the same six documents.\n\n"
            "**Limitations:** answers cover only the six bundled sample documents (AML, GDPR, SOX, HIPAA, CCPA, PCI DSS); this is not legal advice. The language model can phrase things wrongly; numbers it writes that are not in the retrieved passages are flagged (digits only). Always read the cited sources.\n\n"
            + report.readme_block()
        )

if __name__ == "__main__":
    demo.launch()
