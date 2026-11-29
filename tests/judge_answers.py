"""Judge non-refused answers against reference passages and score entailment.

Run from the repository root: python -m tests.judge_answers
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
from statistics import mean

from tests.evaluate_llm import HERE, OWN_FILES, append_row, read_judgments, read_rows, refused, row_key

JUDGE_MODEL = os.environ.get("JUDGE_MODEL") or "microsoft/Phi-3.5-mini-instruct"
JUDGE_REVISION = os.environ.get("JUDGE_REVISION") or "2fe192450127e6a83f7441aef6e3ca586c338b77"
NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
NLI_REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
JUDGE_PROMPT = (
    "You are grading an answer to a question about a regulatory text.\n\n"
    "Reference passage(s):\n{gold}\n\n"
    "Question: {question}\n\n"
    "Answer to grade:\n{answer}\n\n"
    "Grade the answer only against the reference passage(s).\n"
    "CORRECT: it answers the question and everything it states is supported by the reference.\n"
    "PARTIAL: it is supported but leaves out a key part of what the question asks, or mixes supported and unsupported statements.\n"
    "INCORRECT: it does not answer the question, or it contradicts or is not supported by the reference.\n"
    "Reply with one word: CORRECT, PARTIAL or INCORRECT."
)
HEADING = re.compile(r"^\d+\.\d+ ", re.MULTILINE)
LABEL = re.compile(r"INCORRECT|CORRECT|PARTIAL")


def subsections(path):
    text = path.read_text(encoding="utf-8")
    starts = [match.start() for match in HEADING.finditer(text)]
    return [text[start:end].strip() for start, end in zip(starts, starts[1:] + [len(text)])]


def own_gold(row, items, sections):
    if not row["answerable"]:
        return None
    # The row already carries the expected fact; the frozen item only adds its document.
    doc = items.get((row["set"], row["q"]), {}).get("doc")
    candidates = sections[doc] if doc else [s for group in sections.values() for s in group]
    facts = [" ".join(fact.lower().split()) for fact in (row["expected"], *row["alternates"])]
    matching = [s for s in candidates if any(fact in " ".join(s.lower().split()) for fact in facts)]
    words = set(re.findall(r"\w+", row["q"].lower()))
    return max(matching, key=lambda s: len(words.intersection(re.findall(r"\w+", s.lower()))),
               default=None)


def grade(tokenizer, model, torch, device, gold, question, answer):
    prompt = JUDGE_PROMPT.format(gold=gold, question=question, answer=answer)
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True,
        return_tensors="pt", return_dict=True,
    ).to(device)
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=4)
    raw = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    match = LABEL.search(raw.upper())
    return (match.group() if match else "UNPARSED"), raw


def repass(tokenizer, model, torch, device, sent_tokenize, passages, answer):
    premises = [sentence for passage in passages for sentence in sent_tokenize(passage)]
    hypotheses = sent_tokenize(answer)
    if not premises or not hypotheses:
        return None, None
    entailment, contradiction = [], []
    for sentence in hypotheses:
        scores = []
        # Bound memory for questions with long retrieved passages.
        for start in range(0, len(premises), 32):
            batch = premises[start:start + 32]
            inputs = tokenizer(batch, [sentence] * len(batch), padding=True, truncation=True,
                               return_tensors="pt").to(device)
            with torch.inference_mode():
                scores.extend(model(**inputs).logits.softmax(dim=-1).tolist())
        contradiction.append(max(p[0] for p in scores))
        entailment.append(max(p[1] for p in scores))
    return mean(entailment), mean(contradiction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--own-rows", type=Path, default=HERE / "llm_rows_own.jsonl")
    parser.add_argument("--obliqa-rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "judge_rows.jsonl")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    import nltk
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
    from tests.evaluate import DOCS, clean_answer, frozen_items

    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    saved = set(read_judgments(args.out)) if args.out.exists() else set()
    items = {(name, item["q"]): item for name, filename in OWN_FILES.items()
             for item in frozen_items(filename)}
    sections = {path.stem: subsections(path) for path in sorted(DOCS.glob("*.txt"))}
    jobs = []
    for source, path in (("own", args.own_rows), ("obliqa", args.obliqa_rows)):
        for row in read_rows(path):
            key = row_key(row)
            if refused(row) or (source, key) in saved:
                continue
            if source == "own":
                gold = own_gold(row, items, sections)
                question = row["q"]
            else:
                gold = "\n\n".join(row["gold_passages"])[:6000]
                question = row["Question"]
            if gold is None:
                continue
            jobs.append((source, key, row, gold, question))
            saved.add((source, key))
    jobs = jobs[:args.limit]

    n = unparsed = 0
    if jobs:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL, revision=JUDGE_REVISION)
        model = AutoModelForCausalLM.from_pretrained(
            JUDGE_MODEL, revision=JUDGE_REVISION, dtype=dtype,
        ).to(device).eval()
        if any(source == "obliqa" for source, *_ in jobs):
            nli_tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL, revision=NLI_REVISION)
            nli_model = AutoModelForSequenceClassification.from_pretrained(
                NLI_MODEL, revision=NLI_REVISION,
            ).to(device).eval()

        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as handle:
            for source, key, row, gold, question in jobs:
                answer = clean_answer(row["answer"])
                label, raw = grade(tokenizer, model, torch, device, gold, question, answer)
                es = cs = None
                if source == "obliqa":
                    es, cs = repass(nli_tokenizer, nli_model, torch, device, nltk.sent_tokenize,
                                    row["retrieved_passages"], answer)
                append_row(handle, {"source": source, "key": key, "label": label,
                                    "raw": raw, "Es": es, "Cs": cs})
                n += 1
                unparsed += label == "UNPARSED"
    print(f"JUDGE_DONE n={n} unparsed={unparsed}")


if __name__ == "__main__":
    main()
