"""
llm_generator.py
Answer generator backed by a real small language model (Qwen2.5-1.5B-Instruct on CPU).

Same interface as MockGenerator: it receives the retrieved chunks, writes a short
answer from the best retrieved sentences only, and returns citations for them.
Every number in the answer is checked against those sentences; numbers that do not
appear there are reported so the reader can discount the answer.

On the free 2-vCPU hardware the model is slow, so it is loaded in the background,
generation has a time budget, and the passage-based answer is returned instead
when the model is not ready or does not finish in time.
"""

from __future__ import annotations

import os
import re
import threading
import time
from typing import List

from rag import MODEL_REVISIONS, _cpu_quota
from rag.generator import Citation, GeneratedAnswer, MockGenerator, _make_citation_marker, top_sentences
from rag.retriever import RetrievalResult

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_CONTEXT_SENTENCES = 5
MAX_NEW_TOKENS = 96
REQUEST_BUDGET_S = 60.0
_NUMBER_MARKER = re.compile(r"\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]")
_CITATION_GROUP = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")
_NUMBER = re.compile(r"\$?\d[\d,]*(?:\.\d+)?")

_SYSTEM = (
    "You answer compliance questions using only the numbered passages provided. "
    "Cite the passage you use by its number, like [1]. If the passages do not contain the answer, "
    "say that they do not. Keep the answer under four sentences."
)


def _numbers(text: str) -> set[str]:
    return {m.rstrip(".,").lstrip("$").replace(",", "") for m in _NUMBER.findall(text)}


def unverified_numbers(text: str, evidence: str) -> list[str]:
    """Return numbers that do not appear in the quoted evidence."""
    return sorted(_numbers(_NUMBER_MARKER.sub("", text)) - _numbers(evidence))


def _flag_unverified(text: str, evidence: str) -> str:
    unverified = unverified_numbers(text, evidence)
    if unverified:
        text += f"\n\n⚠️ Not found in the retrieved passages: {', '.join(unverified)}. Check the sources before relying on these."
    return text


class LLMGenerator:
    """Loads the model in a background thread so the app starts fast."""

    def __init__(self, model_id: str = MODEL_ID):
        self._model_id = model_id
        self._tok = None
        self._model = None
        self._loader: threading.Thread | None = None
        self._loaded = threading.Event()
        self._start_lock = threading.Lock()
        self._generate_lock = threading.Lock()
        self._fallback = MockGenerator()

    @property
    def ready(self) -> bool:
        return self._model is not None

    def start_loading(self) -> None:
        """Start downloading and loading the model (once)."""
        with self._start_lock:
            if self._loader is None:
                self._loader = threading.Thread(target=self._load, daemon=True)
                self._loader.start()

    def _load(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            t0 = time.perf_counter()
            torch.set_num_threads(_cpu_quota())
            revision = MODEL_REVISIONS.get(self._model_id)
            tok = AutoTokenizer.from_pretrained(self._model_id, revision=revision)
            model = AutoModelForCausalLM.from_pretrained(
                self._model_id, dtype=torch.float32, revision=revision
            ).eval()
            # The Space runs on CPU; evaluation jobs may set a GPU to score faster.
            model.to(os.environ.get("RAG_LLM_DEVICE", "cpu"))
            self._tok, self._model = tok, model
            print(f"{self._model_id} loaded in {time.perf_counter() - t0:.0f} s, {torch.get_num_threads()} threads")
        except Exception as exc:  # the passage-based answer is still served
            print(f"{self._model_id} failed to load: {exc!r}")
        finally:
            self._loaded.set()

    def _passage_answer(self, question: str, results: List[RetrievalResult], reason: str) -> GeneratedAnswer:
        fallback = self._fallback.generate(question, results)
        fallback.answer += f"\n\n_The language model {reason}, so this is the passage-based answer._"
        fallback.fallback_reason = reason
        return fallback

    def generate(self, question: str, results: List[RetrievalResult]) -> GeneratedAnswer:
        deadline = time.monotonic() + REQUEST_BUDGET_S
        budget = f"{REQUEST_BUDGET_S:.0f} s"
        if not results:
            return GeneratedAnswer(
                question=question,
                answer="No relevant compliance documents were found for your query.",
                citations=[],
                confidence=0.0,
            )
        self.start_loading()
        if not self.ready:
            self._loaded.wait(max(0.0, deadline - time.monotonic()))
        if not self.ready:
            reason = "failed to load" if self._loaded.is_set() else f"was still loading after {budget}"
            return self._passage_answer(question, results, reason)

        used = top_sentences(results, MAX_CONTEXT_SENTENCES)
        if not used:
            return self._passage_answer(question, results, "had no passages to quote")
        context = "\n".join(f"[{i}] ({r.source_doc}) {quote}" for i, (_, r, quote, _) in enumerate(used, 1))
        messages = [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"},
        ]
        remaining = max(0.0, deadline - time.monotonic())
        if not self._generate_lock.acquire(timeout=remaining):
            return self._passage_answer(question, results, f"was busy with another answer for {budget}")
        try:
            remaining = deadline - time.monotonic()
            text, finished = self._complete(messages, remaining) if remaining > 0 else ("", False)
        finally:
            self._generate_lock.release()
        if not finished:
            return self._passage_answer(question, results, f"did not finish within {budget}")
        # A live answer was just "[4]".
        if not any(char.isalnum() for char in _NUMBER_MARKER.sub("", text)):
            return self._passage_answer(question, results, "returned only a passage number")

        evidence = "\n".join(quote for _, _, quote, _ in used)
        unverified = unverified_numbers(text, evidence)
        text = _flag_unverified(text, evidence)

        citations: dict[str, Citation] = {}
        markers = []
        for _, r, quote, section in used:
            marker = _make_citation_marker(r.source_doc, section)
            markers.append(marker)
            if marker not in citations:
                citations[marker] = Citation(
                    marker=marker,
                    source_doc=r.source_doc,
                    section=section,
                    score=round(r.score, 4),
                    excerpt=quote[:120],
                    chunk_id=r.chunk.chunk_id,
                )

        cited = {}
        quoted_chunk_ids = {}
        dropped = False

        def replace_group(match: re.Match[str]) -> str:
            nonlocal dropped
            group = {}
            for number in dict.fromkeys(map(int, match[1].split(","))):
                if 1 <= number <= len(markers):
                    marker = markers[number - 1]
                    quoted_chunk_ids[used[number - 1][1].chunk.chunk_id] = None
                    group[marker] = None
                    cited[marker] = citations[marker]
                else:
                    dropped = True
            return "".join(group)

        text = _CITATION_GROUP.sub(replace_group, text)
        if dropped:
            text += "\n\n_The answer cited a passage number that was not provided; it was removed._"
        confidence = sum(sim for sim, _, _, _ in used) / len(used)
        if not cited:
            text += (
                "\n\n_The model's answer did not cite any of the provided passages, "
                "so none are marked as grounding it._"
            )
        return GeneratedAnswer(
            question=question, answer=text, citations=list(cited.values()),
            confidence=round(confidence, 4), unverified=unverified,
            quoted_chunk_ids=list(quoted_chunk_ids),
        )

    def _complete(self, messages, max_time) -> tuple[str, bool]:
        started = time.monotonic()
        import torch

        prompt = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self._tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(self._model.device)
        # Tokenization also uses part of the time left for generation.
        remaining = max_time - (time.monotonic() - started)
        if remaining <= 0:
            return "", False
        with torch.no_grad():
            out = self._model.generate(
                **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, max_time=remaining
            )
        new_tokens = out[0, enc["input_ids"].shape[1]:]
        eos = self._model.generation_config.eos_token_id
        eos = set(eos) if isinstance(eos, (list, tuple)) else {eos}
        finished = bool(eos & set(new_tokens.tolist())) or len(new_tokens) >= MAX_NEW_TOKENS
        return self._tok.decode(new_tokens, skip_special_tokens=True).strip(), finished
