"""
generator.py
Mock LLM answer generator.

Composes a cited answer from the best retrieved sentences using
template-based synthesis — no external API key required.
The output mimics the format produced by a real LLM with citation markers
like "[aml_policy §SECTION 3]".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from rag.retriever import RetrievalResult, _reranker


@dataclass
class Citation:
    """One source cited in the generated answer."""

    marker: str        # e.g. "[aml_policy §SECTION 3]"
    source_doc: str
    section: str
    score: float
    excerpt: str       # first 120 chars of the quote
    chunk_id: str = ""


@dataclass
class GeneratedAnswer:
    """The complete output of the generator."""

    question: str
    answer: str
    citations: List[Citation] = field(default_factory=list)
    confidence: float = 0.0
    fallback_reason: Optional[str] = None
    unverified: List[str] = field(default_factory=list)
    quoted_chunk_ids: List[str] = field(default_factory=list)


def _make_citation_marker(source_doc: str, section: str) -> str:
    return f"[{source_doc} §{section}]"


def top_sentences(
    results: List[RetrievalResult], n: int
) -> List[tuple[float, RetrievalResult, str, str]]:
    """
    Best *n* distinct sentences across all retrieved passages, as
    (cosine similarity, passage, sentence, section of that sentence). Ranked by
    the sentence's hybrid score plus its passage's hybrid score, so passage
    context still counts.
    """
    ranked = sorted(
        (
            (score + r.score, sim, quote, section, r)
            for r in results
            for score, quote, sim, section in r.sentences
        ),
        key=lambda x: x[0],
        reverse=True,
    )
    picks: List[tuple[float, RetrievalResult, str, str]] = []
    seen: set[str] = set()
    for _, sim, quote, section, r in ranked:
        if quote not in seen:
            seen.add(quote)
            picks.append((sim, r, quote, section))
    return picks[:n]


_HEADING_PREFIX = re.compile(r"^(?:SECTION \d+:[^.]*?|\d+\.\d+ [^.]*?): ")


def _sentence_body(quote: str) -> str:
    """Quote without its heading prefix, so the same sentence quoted with and without it compares equal."""
    return _HEADING_PREFIX.sub("", " ".join(quote.split())).rstrip(" .…")


class MockGenerator:
    """
    Extractive answer generator that requires no external API key.

    Strategy:
    1. Take the 5 best sentences the retriever scored (dense + BM25) across
       the retrieved passages.
    2. Drop sentences repeated by overlapping passages.
    3. Order the survivors by cross-encoder relevance to the question.
    4. Quote the first sentence and up to two close-scoring, complete candidates,
       always keeping the best-scored of the three best-blended sentences.
    5. Report confidence as the mean similarity of the grounding.
    """

    CANDIDATES = 5
    MAX_QUOTES = 3
    KEEP_LEAD_OF = 3  # the pool size before round 3
    # Chosen on the tuned questions in tests/eval_set.py.
    PAD_MARGIN = 6.0

    @staticmethod
    def _cut_off(res: RetrievalResult, quote: str) -> bool:
        quote = " ".join(quote.split())
        return not quote.endswith((".", "!", "?", ")", '"')) and " ".join(
            res.chunk.text.split()
        ).endswith(quote[-40:])

    def generate(
        self,
        question: str,
        results: List[RetrievalResult],
    ) -> GeneratedAnswer:
        """
        Parameters
        ----------
        question : str
            The user's natural-language compliance question.
        results : List[RetrievalResult]
            Ordered (descending similarity) retrieval results.

        Returns
        -------
        GeneratedAnswer with answer text, citations, and confidence.
        """
        if not results:
            return GeneratedAnswer(
                question=question,
                answer=(
                    "No relevant compliance documents were found for your query. "
                    "Please ensure documents have been indexed."
                ),
                citations=[],
                confidence=0.0,
            )

        candidates = top_sentences(results, self.CANDIDATES)
        bodies = [_sentence_body(quote) for _, _, quote, _ in candidates]
        grounding = [
            candidate for i, (candidate, body) in enumerate(zip(candidates, bodies))
            if not any(
                body in other and (len(other) > len(body) or j < i)
                for j, other in enumerate(bodies)
            )
        ]
        if len(grounding) > 1:
            pairs = [(question, quote) for _, _, quote, _ in grounding]
            scores = _reranker().predict(pairs, show_progress_bar=False)
            ranked = sorted(zip(scores, grounding), key=lambda pair: pair[0], reverse=True)
            cutoff = ranked[0][0] - self.PAD_MARGIN
            grounding = [ranked[0][1]] + [
                item for score, item in ranked[1:]
                if score >= cutoff and not self._cut_off(item[1], item[2])
            ]
            grounding = grounding[:self.MAX_QUOTES]
            # The wider pool may add a better quote but never drops the one the three-sentence pool
            # would have led with (the best-scored of the first three candidates that survived).
            early = {id(c) for c in candidates[:self.KEEP_LEAD_OF]}
            lead = next((item for _, item in ranked if id(item) in early), None)
            if lead is not None and all(item is not lead for item in grounding):
                order = {id(item): rank for rank, (_, item) in enumerate(ranked)}
                grounding = sorted(grounding[:self.MAX_QUOTES - 1] + [lead], key=lambda item: order[id(item)])

        # Build citations
        citations: List[Citation] = []
        seen_markers: set[str] = set()
        for score, res, quote, section in grounding:
            marker = _make_citation_marker(res.source_doc, section)
            if marker in seen_markers:
                continue
            seen_markers.add(marker)
            citations.append(
                Citation(
                    marker=marker,
                    source_doc=res.source_doc,
                    section=section,
                    score=round(score, 4),
                    excerpt=quote[:120],
                    chunk_id=res.chunk.chunk_id,
                )
            )

        # Compose the answer
        answer_parts: List[str] = []
        for _, res, key_sentence, section in grounding:
            marker = _make_citation_marker(res.source_doc, section)
            if not answer_parts and self._cut_off(res, key_sentence):
                key_sentence += " …"
            answer_parts.append(f"{key_sentence} {marker}")

        answer_text = " ".join(answer_parts)
        if not answer_text.endswith("."):
            answer_text += "."

        confidence = float(
            sum(s for s, _, _, _ in grounding) / len(grounding)
        ) if grounding else 0.0

        return GeneratedAnswer(
            question=question,
            answer=answer_text,
            citations=citations,
            quoted_chunk_ids=list(dict.fromkeys(res.chunk.chunk_id for _, res, _, _ in grounding)),
            confidence=round(confidence, 4),
        )
