[![CI](https://github.com/shaikn6/rag-compliance-intelligence-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/shaikn6/rag-compliance-intelligence-demo/actions/workflows/ci.yml)
**Source:** github.com/shaikn6/rag-compliance-intelligence-demo

# RAG Compliance Intelligence

**Answers questions over six sample compliance documents (AML, GDPR, SOX, HIPAA, CCPA/CPRA, PCI DSS) with cited
sentences, and refuses when the documents do not answer.** On a new in-house set frozen before scoring in round 3
(set 5: 17 answerable questions on facts no earlier set asks, 8 unanswerable), the default extractive answer contained
the expected fact for 16/17 and the app refused 7/8 unanswerable questions; plain dense RAG contained the fact 17/17
but refused none. The opt-in language model showed no significant accuracy difference from the extractive mode: on
100 ObliQA test questions a judge rated 65 of its answers correct against 60 (12 questions correct only with the
model, 7 only extractive, McNemar p = 0.36), but rated 7 of its answers incorrect against 2, and 7 of its 87 answered questions (85 written answers; in 2 the model
declined) contained a number not in the quoted passages. On the bundled sets 3 and 4 the two modes were level (18 vs 17/20 and
19 vs 19/20, measured with the round-2 quote selection). On the free 2-vCPU CPU the model answered 29 tuned questions
in a median 9.9 s (max 20.8 s), and 9 of them fell back to the passage-based answer because it returned only a passage
number. Retrieval on ObliQA (Recall@10 79.0%) is within the published range; the refusal rule does not transfer well
to that corpus.

Ask a question about the bundled sample documents (an AML policy, a GDPR compliance document, SOX internal controls,
and public summaries of HIPAA, CCPA/CPRA and PCI DSS) and get an answer with cited passages. By default the answer
quotes the best-matching sentences verbatim. `Qwen/Qwen2.5-1.5B-Instruct` can write the answer instead (opt-in
checkbox). It is not the default because, in the measurements below, it gave no significant accuracy gain over the
quoted answer, 7 of its 87 answered ObliQA questions (85 written answers; 2 were the model declining) contained a number not in the quoted passages, and 9 of 29 answers on the free
CPU fell back to the quoted answer; the extractive answer was made the default after these results. The in-app "How it works &
measured evaluation" panel shows the same generated tables as this README.

## How it works

1. **Retrieval:** the documents are split into overlapping passages, embedded with
   `sentence-transformers/all-MiniLM-L6-v2` and searched with a FAISS `IndexFlatIP` index. Each passage's cosine
   similarity is blended 50/50 with its BM25 keyword score (max-normalised); passages are ranked by this blend, and the
   same blend picks the best sentences inside the top passages.
2. **Refusal:** the app gives no answer when the question names something the documents never use (a capitalised
   word or acronym such as FINRA), or when its answerability score is below **0.92**. The score is a logistic
   combination of the best sentence cosine similarity and the best scores the cross-encoder
   `cross-encoder/ms-marco-MiniLM-L-12-v2` gives the question paired with each top sentence and each of the five top
   passages. The app shows this score with every answer. The cross-encoder does not re-rank the passages.
3. **Answer, language-model mode (opt-in checkbox):** the model writes a short answer from the five best sentences, citing
   them as `[n]`; each `[n]` is rewritten to the `[document §section]` marker of that sentence, so every marker in the
   answer is in the sources list, and a number outside 1-5 is removed with a note. Numbers in the answer that do not
   occur in the quoted sentences are listed as unverified (`rag/llm_generator.py:unverified_numbers`). Loading,
   waiting for a busy model and generation share one 60-second deadline; after it the passage-based answer is shown
   with the reason.
4. **Answer, extractive mode (default):** takes the five best sentences (the same five the language model gets),
   drops any sentence that overlapping passages repeat (with or without its heading, or cut at a passage edge),
   and quotes the one the cross-encoder scores best plus up to two more within 6 points of it whose end is not cut
   off at a passage boundary. The quote the cross-encoder prefers among the three best-blended sentences is always
   kept, so widening the pool can add a quote but not drop the earlier lead quote. The pool size and margin were chosen on tuned questions (`tests/eval_set.py`,
   sets 1 and 2).
5. **Citations:** each quoted sentence carries a `[document §section]` marker naming the section it sits in, and the
   retrieval panel marks the passages the answer quotes. A refusal never cites a passage.

Model revisions are pinned in `rag/__init__.py`, Python packages in `requirements.txt` (direct) and
`requirements.lock` (full `pip freeze`, Python 3.10); evaluation-only packages are in `requirements-eval.txt`.

## Measured results

All tables below are generated from result files by `python report.py --write-readme`;
`tests/test_rag.py::test_readme_matches_results` fails if they differ. Commands:

- `python -m tests.evaluate` → `tests/results_own.json` (bundled question sets; four refusal rules side by side).
- `python -m tests.evaluate_llm own|obliqa|summarize` and `python -m tests.judge_answers` → `tests/llm_results.json`
  (language-model mode against fast mode; rubric frozen in `tests/frozen/llm_eval_rubric.txt`).
- `python -m tests.evaluate_obliqa --split test` → `tests/obliqa_results.json`;
  `python -m tests.evaluate_obliqa --split dev|test --holdout-only` and `python -m tests.fit_obliqa_refusal` →
  `tests/obliqa_refusal.json` (refusal thresholds fitted on ObliQA dev, scored once on test).

Every bundled question set is in-house (written by the author from the same six documents). Which sets were used to
tune what is stated in each row.

<!-- results:begin -->

### Bundled question sets

| Question set | Plain dense RAG (baseline) | Similarity ≥ 0.50 | Similarity cutoff fitted on ObliQA dev | This app |
|---|---|---|---|---|
| KNOWN — tuned (fitted the refusal weights) | 13/14 (69-99%) | 14/14 (78-100%) | 9/14 (39-84%) | 14/14 (78-100%) |
| HELD_OUT — tuned (fitted the refusal weights) | 37/44 (71-92%) | 42/44 (85-99%) | 27/44 (47-74%) | 42/44 (85-99%) |
| FRESH + FRESH_2 — tuned (fitted the refusal weights) | 38/44 (73-94%) | 41/44 (82-98%) | 15/44 (22-49%) | 38/44 (73-94%) |
| off-topic and out-of-corpus — tuned (fitted the refusal weights) | 0/55 (0-7%) | 54/55 (90-100%) | 55/55 (93-100%) | 55/55 (93-100%) |
| NEAR_TOPIC — tuned (fitted the refusal weights) | 0/33 (0-10%) | 21/33 (47-78%) | 32/33 (85-99%) | 33/33 (90-100%) |
| Set 1: unanswerable refused — tuned (fitted the refusal weights) | 0/73 (0-5%) | 48/73 (54-76%) | 73/73 (95-100%) | 73/73 (95-100%) |
| Set 1: answerable wrongly refused — tuned (fitted the refusal weights) | 0/53 (0-7%) | 8/53 (8-27%) | 37/53 (56-80%) | 6/53 (5-23%) |
| Set 1: answer contains the fact — tuned (fitted the refusal weights) | 39/53 (60-84%) | 38/53 (58-82%) | 14/53 (16-40%) | 38/53 (58-82%) |
| Set 2: unanswerable refused — tuned (chose 0.92) | 0/60 (0-6%) | 42/60 (57-80%) | 57/60 (86-98%) | 60/60 (94-100%) |
| Set 2: answerable wrongly refused — tuned (chose 0.92) | 0/57 (0-6%) | 10/57 (10-29%) | 38/57 (54-78%) | 12/57 (12-33%) |
| Set 2: answer contains the fact — tuned (chose 0.92) | 51/57 (79-95%) | 44/57 (65-86%) | 19/57 (22-46%) | 41/57 (59-82%) |
| Set 3: unanswerable refused — tuned (held out for refusal until round 2, now used up; re-run after the final quote rule) | 0/20 (0-16%) | 9/20 (26-66%) | 20/20 (84-100%) | 18/20 (70-97%) |
| Set 3: answerable wrongly refused — tuned (held out for refusal until round 2, now used up; re-run after the final quote rule) | 0/20 (0-16%) | 2/20 (3-30%) | 12/20 (39-78%) | 2/20 (3-30%) |
| Set 3: answer contains the fact — tuned (held out for refusal until round 2, now used up; re-run after the final quote rule) | 17/20 (64-95%) | 18/20 (70-97%) | 8/20 (22-61%) | 18/20 (70-97%) |
| Set 4: unanswerable refused — tuned (frozen and scored once in round 2, now used up; re-run after the final quote rule) | 0/20 (0-16%) | 4/20 (8-42%) | 19/20 (76-99%) | 18/20 (70-97%) |
| Set 4: answerable wrongly refused — tuned (frozen and scored once in round 2, now used up; re-run after the final quote rule) | 0/20 (0-16%) | 0/20 (0-16%) | 9/20 (26-66%) | 0/20 (0-16%) |
| Set 4: answer contains the fact — tuned (frozen and scored once in round 2, now used up; re-run after the final quote rule) | 18/20 (70-97%) | 17/20 (64-95%) | 11/20 (34-74%) | 17/20 (64-95%) |
| Set 5: unanswerable refused — frozen in round 3 and scored once with the first round-3 quote rule; the final rule is a post-hoc re-run | 0/8 (0-32%) | 1/8 (2-47%) | 8/8 (68-100%) | 7/8 (53-98%) |
| Set 5: answerable wrongly refused — frozen in round 3 and scored once with the first round-3 quote rule; the final rule is a post-hoc re-run | 0/17 (0-18%) | 1/17 (1-27%) | 8/17 (26-69%) | 1/17 (1-27%) |
| Set 5: answer contains the fact — frozen in round 3 and scored once with the first round-3 quote rule; the final rule is a post-hoc re-run | 17/17 (82-100%) | 16/17 (73-99%) | 9/17 (31-74%) | 16/17 (73-99%) |
| All answerable through set 2: wrongly refused — tuned (chose 0.92) | 0/212 (0-2%) | 21/212 (7-15%) | 126/212 (53-66%) | 24/212 (8-16%) |

Correctness requires the answer to contain the expected fact after normalization.

Older unanswerable sets exclude questions covered by the added HIPAA, CCPA, and PCI DSS documents.

Among answered KNOWN, HELD_OUT, and FRESH questions, the first quote contained the expected fact on 67/77 in cross-encoder order and 56/77 in blend order.

### Quote selection: round 2 against round 3

| Question set (answer contains the fact) | Round 2 rule | Round 3, first rule | Round 3, final rule (app) | Used to choose the rule |
|---|---|---|---|---|
| KNOWN | 14/14 (78-100%) | 14/14 (78-100%) | 14/14 (78-100%) | yes (tuned) |
| HELD_OUT | 41/44 (82-98%) | 42/44 (85-99%) | 42/44 (85-99%) | yes (tuned) |
| FRESH + FRESH_2 | 38/44 (73-94%) | 38/44 (73-94%) | 38/44 (73-94%) | yes (tuned) |
| Set 1: answer contains the fact | 37/53 (56-80%) | 38/53 (58-82%) | 38/53 (58-82%) | yes (tuned) |
| Set 2: answer contains the fact | 38/57 (54-78%) | 41/57 (59-82%) | 41/57 (59-82%) | yes (tuned) |
| Set 3: answer contains the fact | 18/20 (70-97%) | 18/20 (70-97%) | 18/20 (70-97%) | no, but scored in earlier rounds (post-hoc re-run) |
| Set 4: answer contains the fact | 19/20 (76-99%) | 17/20 (64-95%) | 17/20 (64-95%) | no, but scored in earlier rounds (post-hoc re-run) |
| Set 5: answer contains the fact | 15/17 (66-97%) | 16/17 (73-99%) | 16/17 (73-99%) | frozen in round 3: first rule scored once, final rule post-hoc |
| Answers repeating part of another quote (all answered bundled questions) | 17/241 (4-11%) | 0/241 (0-2%) | 0/241 (0-2%) | yes (tuned) |
| First quote contains the fact (answered KNOWN, HELD_OUT, FRESH) | 67/77 (78-93%) | 67/77 (78-93%) | 67/77 (78-93%) | yes (tuned) |

Round 3 lets the cross-encoder order the five best sentences (it used to see three) and drops a sentence that overlapping passages repeat, whole or cut. The final rule also always keeps the quote the three-sentence pool would have led with; it was added after the first rule lost two set-4 answers, so set-4 and set-5 numbers for it are post-hoc. Refusals are unchanged. Every column is a fresh run of `python -m tests.evaluate` on the same questions (`tests/results_own_round2.json`, `tests/results_own_round3a.json`).

### Extractive and language-model answers

| Question set | Metric | Fast extractive (default) | Language model (opt-in) |
|---|---|---|---|
| Set 3 — in-house, held out for refusal; scored once in each mode; then used to choose the default mode | Correct | 18/20 (70-97%) | 17/20 (64-95%) |
| Set 3 — in-house, held out for refusal; scored once in each mode; then used to choose the default mode | Unanswerable refused | 18/20 (70-97%) | 18/20 (70-97%) |
| Set 3 — in-house, held out for refusal; scored once in each mode; then used to choose the default mode | Wrongly refused | 2/20 (3-30%) | 2/20 (3-30%) |
| Set 3 — in-house, held out for refusal; scored once in each mode; then used to choose the default mode | Self-refused | — | 0/40 (0-9%) |
| Set 3 — in-house, held out for refusal; scored once in each mode; then used to choose the default mode | Fallback | — | 4/20 (8-42%) |
| Set 3 — in-house, held out for refusal; scored once in each mode; then used to choose the default mode | Invented number | 0/20 (0-16%) | 0/20 (0-16%) |
| Set 3 — in-house, held out for refusal; scored once in each mode; then used to choose the default mode | Expected section cited | 18/18 (82-100%) | 18/18 (82-100%) |
| Set 4 — in-house, new facts, frozen before scoring; scored once; then used to choose the default mode | Correct | 19/20 (76-99%) | 19/20 (76-99%) |
| Set 4 — in-house, new facts, frozen before scoring; scored once; then used to choose the default mode | Unanswerable refused | 18/20 (70-97%) | 18/20 (70-97%) |
| Set 4 — in-house, new facts, frozen before scoring; scored once; then used to choose the default mode | Wrongly refused | 0/20 (0-16%) | 0/20 (0-16%) |
| Set 4 — in-house, new facts, frozen before scoring; scored once; then used to choose the default mode | Self-refused | — | 0/40 (0-9%) |
| Set 4 — in-house, new facts, frozen before scoring; scored once; then used to choose the default mode | Fallback | — | 5/22 (10-43%) |
| Set 4 — in-house, new facts, frozen before scoring; scored once; then used to choose the default mode | Invented number | 0/22 (0-15%) | 0/22 (0-15%) |
| Set 4 — in-house, new facts, frozen before scoring; scored once; then used to choose the default mode | Expected section cited | 18/19 (75-99%) | 19/19 (83-100%) |
| ObliQA test sample — public, 100 seeded test questions; retrieval on test seen before, answers scored once; then used to choose the default mode | Wrongly refused | 13/100 (8-21%) | 15/100 (9-23%) |
| ObliQA test sample — public, 100 seeded test questions; retrieval on test seen before, answers scored once; then used to choose the default mode | Self-refused | — | 2/100 (1-7%) |
| ObliQA test sample — public, 100 seeded test questions; retrieval on test seen before, answers scored once; then used to choose the default mode | Fallback | — | 11/87 (7-21%) |
| ObliQA test sample — public, 100 seeded test questions; retrieval on test seen before, answers scored once; then used to choose the default mode | Invented number | 0/87 (0-4%) | 7/87 (4-16%) |
| ObliQA test sample — public, 100 seeded test questions; retrieval on test seen before, answers scored once; then used to choose the default mode | Judge-rated correct | 60/100 (50-69%) | 65/100 (55-74%) |
| ObliQA test sample — public, 100 seeded test questions; retrieval on test seen before, answers scored once; then used to choose the default mode | Judge-rated partial | 25/100 (18-34%) | 13/100 (8-21%) |
| ObliQA test sample — public, 100 seeded test questions; retrieval on test seen before, answers scored once; then used to choose the default mode | Judge-rated incorrect | 2/100 (1-7%) | 7/100 (3-14%) |
| ObliQA hold-out (gold documents removed) — public, 40 seeded hold-out questions; scored once | Unanswerable refused | 23/40 (42-71%) | 24/40 (45-74%) |
| ObliQA hold-out (gold documents removed) — public, 40 seeded hold-out questions; scored once | Self-refused | — | 1/40 (0-13%) |
| ObliQA hold-out (gold documents removed) — public, 40 seeded hold-out questions; scored once | Fallback | — | 2/17 (3-34%) |
| ObliQA hold-out (gold documents removed) — public, 40 seeded hold-out questions; scored once | Invented number | 0/17 (0-18%) | 2/17 (3-34%) |

Judge checkpoint: microsoft/Phi-3.5-mini-instruct at revision 2fe192450127e6a83f7441aef6e3ca586c338b77.

Own-set judge check: agreement 73/74, accuracy 0.986, Cohen's kappa 0.793.

ObliQA RePASs partial metrics (extractive): Es 0.750 (95% CI 0.717–0.779, n=87), Cs 0.427 (95% CI 0.373–0.483, n=87).

ObliQA RePASs partial metrics (llm): Es 0.556 (95% CI 0.483–0.626, n=85), Cs 0.340 (95% CI 0.272–0.410, n=85).

Paired on the same 100 ObliQA questions, the judge rated 12 answers correct only in language-model mode and 7 only in extractive mode (exact McNemar p = 0.36): no significant difference. It rated 7 language-model answers and 2 extractive answers INCORRECT.

The two RePASs rows above are not paired (each mode is averaged over its own answered questions). On the 85 questions both modes answered: Es 0.757 extractive vs 0.556 language model, Cs 0.432 vs 0.340. Higher Es and lower Cs are better; both modes' Cs is far worse than the 0.123 published below. Quoting retrieved text verbatim raises Es by construction, so Es does not show the extractive answers are more correct.

RIRAG paper (arXiv 2409.05677, Table 5), BM25 + GPT-4 on the full ObliQA test split: Es 0.308, Cs 0.123 (different retrieval, all 2,786 questions).

Language-model latency on cpu-basic (2 vCPU, the free Space hardware) (the first 30 of the 58 KNOWN + HELD_OUT questions in tests/eval_set.py (tuned questions)): median 9.9 s, max 20.8 s, n=29 answered; fell back to the passage-based answer 9/29 (reasons: returned only a passage number).

Fallback reasons in the table rows: returned only a passage number; a fallback answer is the passage-based answer and is scored as shown.

Accuracy rows were generated on HF Jobs l4x1 (answer model on the GPU in float32, embedder and cross-encoder on the CPU) for the own sets and l4x1 (answer model, embedder and cross-encoder on the GPU) for ObliQA. The Space answers on CPU, so its fallback rate and latency are the CPU figures above. The job latencies in tests/llm_results.json are not comparable with each other: the extractive median was 1.5 s on set 4 (embedder and cross-encoder on the CPU) and 0.1 s on ObliQA (on the GPU).

The extractive answers in this table come from the round-2 quote selection; round 3 changed it (see the quote-selection table), so the extractive rows here are not the current app's answers.

### Outside benchmark: ObliQA retrieval

`RegNLP/ObliQA` test split, 2786 questions, dataset revision `53d87b5`; 40 financial-regulation documents (13012 passages), a different corpus from the six bundled documents. Published rows: Gokhan et al., arXiv 2409.05677 v2, Table 4 (passage-only, same test split); they are quoted, not rerun here, and this is not a shared-task submission. Run: `python -m tests.evaluate_obliqa --split test`.

| Passage retrieval, top 10 | Recall@10 | Hit@10 | MAP@10 |
|---|---|---|---|
| Plain BM25 (this repo) | 76.5% (75.0-77.9) | 84.9% (83.5-86.2) | 61.3% (59.8-62.8) |
| Dense only, MiniLM (this repo) | 68.5% (66.9-70.1) | 75.6% (74.0-77.1) | 50.3% (48.7-51.9) |
| This app's hybrid blend | 79.0% (77.6-80.3) | 87.3% (86.0-88.5) | 64.2% (62.7-65.7) |
| BM25 (paper) — published, RIRAG Table 4 | 76.1% | — | 62.4% |
| DRAGON+ — published, RIRAG Table 4 | 74.3% | — | 58.1% |
| SPLADEv2 — published, RIRAG Table 4 | 75.7% | — | 60.4% |
| ColBERTv2 — published, RIRAG Table 4 | 77.7% | — | 63.0% |
| NV-Embed-v2 — published, RIRAG Table 4 | 78.3% | — | 63.5% |
| BGE-EN-ICL, 3-shot — published, RIRAG Table 4 | 79.5% | — | 64.1% |
| BGE-EN-ICL, 5-shot — published, RIRAG Table 4 | 79.3% | — | 64.4% |

| Refusal at the app's threshold (0.92), ObliQA test hold-out | Result |
|---|---|
| Answerable questions answered (13 documents removed) | 1673/1844 (89-92%) |
| Questions whose gold passages were only in the removed documents: refused | 416/765 (51-58%) |
| AUROC of the answerability score | 0.838 (0.821-0.854) |

### Outside benchmark: refusal on ObliQA (hold-out)

Maximise balanced accuracy on ObliQA dev (mean of the answerable share answered and the unanswerable share refused). Candidates are midpoints between distinct consecutive dev scores plus 0 and 1. Ties use the lowest threshold.

| Rule | Threshold | Fitted on | Answerable answered (test) | Unanswerable refused (test) | Balanced accuracy |
|---|---|---|---|---|---|
| This app (answerability ≥ 0.92 + name check) | 0.92 | this Space's own question sets (tuned there) | 1673/1844 (89-92%) | 416/765 (51-58%) | 72.6% |
| Answerability threshold fitted on ObliQA dev (+ name check) | 0.987222 | ObliQA dev hold-out | 1393/1844 (74-77%) | 597/765 (75-81%) | 76.8% |
| Similarity ≥ 0.50 (the earlier rule) | 0.5 | earlier version of this app | 1835/1844 (99-100%) | 73/765 (8-12%) | 54.5% |
| Similarity cutoff fitted on ObliQA dev | 0.669876 | ObliQA dev hold-out | 1369/1844 (72-76%) | 543/765 (68-74%) | 72.6% |

Thresholds were fitted on the ObliQA dev hold-out (13 documents removed, same filters as test).

The test hold-out was scored once with them. The test what-if grid at 0.5–0.95 had been seen before.

The app's own threshold is not changed by this fit.

<!-- results:end -->

## Limits

- The six documents are short samples (about 5,000 words in all); this is not legal advice or current regulation
  text.
- The refusal rule was fitted on the bundled sets. On ObliQA's hold-out it refuses only about half of the questions
  whose documents were removed, so its behaviour on the bundled sets does not carry over to other corpora. Its
  balanced accuracy there (72.6%) is no better than a plain similarity cutoff fitted on ObliQA dev (72.6%); a
  threshold refitted on dev reaches 76.8%. The app keeps 0.92.
- In language-model mode the model often answers with only a passage number such as "[3]"; the app then shows the
  passage-based answer (9 of 29 measured CPU answers, 11 of 87 ObliQA answers).
- Language-model answers can contain numbers that are not in the quoted passages (7 of the 87 answered ObliQA questions; 85 were written answers and 2 were the model declining); the app lists
  them as unverified.
- The round-3 quote selection (five candidates, repeats dropped) fixed repeated fragments (17/241 answers to 0/241)
  and made the HIPAA sample question lead with the rule for individuals; the answer still quotes two further sentences from the Secretary and media notification rules after it. The selection gained
  on the tuned sets and on set 5 (15 to 16 of 17) but lost 2 answers on set 4 (19 to 17 of 20), which had been scored
  in an earlier round; keeping the earlier lead quote (the final rule) did not recover them, and no further rule was
  tried on set 4. See the quote-selection table.
- For "What is the CTR threshold?" the extractive answer leads with the red-flag list that mentions the "$10,000 CTR
  threshold" (as it did before round 3); the CTR filing rule is quoted second.
- For "What are the data subject rights under GDPR?" the answer leads with a SECTION 5 (Privacy by Design) sentence
  that contains the phrase "data subject rights are protected". SECTION 3 does enumerate the rights and is retrieved,
  but its rights are split across chunk boundaries, so only cut-off sentence fragments reach the candidate pool and
  the fragment filter drops them. A rephrasing such as "What rights do data subjects have?" cites SECTION 3 correctly.
- "Expected section cited" reads the citation markers, which name the top-level SECTION only, so a quote from the
  wrong subsection of the right section still counts as cited.
- The name check reads capital letters. In a question typed in Title Case it only looks at acronyms.
- One citation is listed per source section; every passage a quote came from is marked in the retrieved-passages list.
- Fast mode quotes sentences; it does not reason over them.
- The language model can still misread a passage. Check the cited sources.

## Architecture

```mermaid
flowchart LR
    A[Compliance question] --> B[Embed MiniLM-L6-v2]
    A --> C[BM25]
    B --> D[FAISS IndexFlatIP]
    C & D --> E["Hybrid 50/50 blend ranks passages"]
    E --> X["Cross-encoder scores question vs top sentences and passages"]
    X --> F{"Answerability >= 0.92 and no unknown names?"}
    F -->|no| G[Refuse]
    F -->|yes| H["Extractive quotes ordered by cross-encoder (default)<br/>or Qwen2.5-1.5B answer (opt-in)"]
    H --> I[Answer + cited passages]
```
