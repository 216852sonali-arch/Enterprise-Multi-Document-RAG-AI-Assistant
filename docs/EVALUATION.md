# Evaluation & calibration

## Golden set — `eval/golden_set.jsonl`
One JSON object per line (schema: `eval/golden_schema.json`, template: `eval/golden_set.template.jsonl`).

| field | meaning |
|---|---|
| `type` | `exact_lookup`, `table_math`, `multi_hop`, `unanswerable` |
| `must_refuse` | `true` only for `unanswerable` (the system must say it cannot find the answer) |
| `expected_terms` / `expected_answer` | phrases (or the number, with `numeric_tolerance`) a correct answer contains |
| `expected_docs`, `expected_pages` | evidence locations, e.g. `[{"doc": "report.pdf", "pages": [4]}]` — used for Recall@k / MRR |
| `requires` | `["reranker"]` → skipped when the cross-encoder is unavailable (offline runs) |

`python scripts/make_golden_set.py --sample` rebuilds the set for `sample_data/`; `--template` writes a blank one;
`--validate FILE` checks any file. **Always include year/entity-shift negatives** (e.g. "revenue in FY2022" for a report that covers FY2023-25).

## Retrieval only — `scripts/eval_retrieval.py`
Recall@k (share of a case's expected evidence found in the top k; multi-hop needs *all* of it) and MRR per mode
(vector, BM25, hybrid, hybrid+rerank), independent of generation. `--fail-under recall@5=0.85,mrr=0.70` gates the best mode.

## End-to-end gate — `scripts/evaluate.py`
Runs the real agent on every case and gates (override with `--fail-under k=v,...`):

| metric | default gate | RAGAS (`--metrics ragas`) | offline proxy (`--metrics heuristic`) |
|---|---|---|---|
| Faithfulness | ≥ 0.90 | `Faithfulness` (LLM judge) | share of answer claims supported by the retrieved passages |
| Context Precision | ≥ 0.70 | `LLMContextPrecisionWithReference` | rank-weighted precision of retrieved chunks vs `expected_pages` |
| Answer Relevancy | ≥ 0.80 | `ResponseRelevancy` | expected terms / numeric match |
| Refusal accuracy | = 1.00 | deterministic | refuse **exactly** the `must_refuse` questions |

The RAGAS path needs `pip install -r requirements-eval.txt` and `GEMINI_API_KEY` (judge + embeddings). The heuristic path needs no network and is what CI runs on every push; run RAGAS before releases.
Exit code is 1 when a gate fails; `eval/report.json` has per-case answers and failures; results are logged to MLflow.

## Calibration — `scripts/calibrate.py`
Scores answerable vs. unanswerable questions with the real cross-encoder, picks the threshold with the best balanced accuracy and
(`--apply`) stores it in the **live Chroma collection's metadata** (`calibration`). Every worker reads it (cached 60 s) — no `.env` edit, no restart.
Thresholds are per collection, i.e. per embedding model. Cached answers include the threshold in their key, so recalibrating invalidates them.
