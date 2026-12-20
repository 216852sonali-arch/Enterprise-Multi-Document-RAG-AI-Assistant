"""End-to-end quality gate (RAGAS) on ``eval/golden_set.jsonl``.

Runs the real pipeline for every golden question, then scores
  * Faithfulness            (default gate >= 0.90)
  * Context Precision       (default gate >= 0.70)
  * Answer Relevancy        (default gate >= 0.80)
  * Refusal accuracy        (default gate == 1.00: refuse exactly the must_refuse questions)

    python scripts/evaluate.py                                  # RAGAS with a Gemini judge (needs GEMINI_API_KEY)
    python scripts/evaluate.py --metrics heuristic              # offline proxies, no API (used for the CI regression check)
    python scripts/evaluate.py --fail-under faithfulness=0.95,refusal_accuracy=1.0
Exit code 1 when a gate fails.  Install the extras with: pip install -r requirements-eval.txt
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _evalenv  # noqa: E402

from enterprise_rag.evaluation import (  # noqa: E402
    DEFAULT_THRESHOLDS,
    answer_relevancy_heuristic,
    context_precision_ap,
    faithfulness_heuristic,
    gate,
    load_golden,
    parse_thresholds,
    refusal_accuracy,
)
from enterprise_rag.tracking.mlflow_tracker import log_eval_run  # noqa: E402


def ragas_scores(rows: list[dict], settings) -> dict[str, float]:  # type: ignore[no-untyped-def]
    """Faithfulness / answer relevancy / context precision with RAGAS (>=0.2) and a Gemini judge."""
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
        from ragas import EvaluationDataset, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, ResponseRelevancy
    except ImportError as exc:
        raise SystemExit(f"RAGAS metrics need: pip install -r requirements-eval.txt  ({exc})") from exc
    if not settings.gemini_api_key:
        raise SystemExit("RAGAS needs a judge model: set GEMINI_API_KEY (or use --metrics heuristic).")

    llm = LangchainLLMWrapper(ChatGoogleGenerativeAI(
        model=settings.gemini_model, google_api_key=settings.gemini_api_key, temperature=0))
    emb = LangchainEmbeddingsWrapper(GoogleGenerativeAIEmbeddings(
        model=f"models/{settings.gemini_embedding_model}", google_api_key=settings.gemini_api_key))
    ds = EvaluationDataset.from_list([
        {"user_input": r["question"], "response": r["answer"], "retrieved_contexts": r["contexts"],
         "reference": r["reference"]} for r in rows
    ])
    df = evaluate(ds, metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference()],
                  llm=llm, embeddings=emb).to_pandas()

    def col(substr: str) -> float:
        for c in df.columns:
            if substr in c:
                return float(df[c].mean())
        raise SystemExit(f"RAGAS result has no '{substr}' column: {list(df.columns)}")

    return {"faithfulness": col("faithfulness"), "answer_relevancy": col("relevancy"),
            "context_precision": col("context_precision")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", default="sample_data")
    ap.add_argument("--golden", default="eval/golden_set.jsonl")
    ap.add_argument("--metrics", choices=["ragas", "heuristic"], default="ragas")
    ap.add_argument("--fail-under", default="", help="override gates, e.g. faithfulness=0.95,refusal_accuracy=1")
    ap.add_argument("--report", default="eval/report.json")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    thresholds = parse_thresholds(args.fail_under, DEFAULT_THRESHOLDS)
    cases = load_golden(args.golden)
    svc, uid = _evalenv.build_env(args.docs)
    caps = {"reranker"} if svc.reranker.active else set()
    runnable = [c for c in cases if set(c.get("requires", [])) <= caps]
    skipped = [c["id"] for c in cases if c not in runnable]
    print(f"{len(runnable)} cases run, {len(skipped)} skipped (need: reranker) {skipped}; "
          f"llm={svc.llm.describe()}; metrics={args.metrics}")

    answers, rows, per_case = {}, [], []
    for c in runnable:
        t0 = time.perf_counter()
        r = svc.agent.chat(uid, c["question"], f"eval-{c['id']}", None, None, return_contexts=True)
        answers[c["id"]] = r["answer"]
        per_case.append({"id": c["id"], "type": c["type"], "must_refuse": bool(c.get("must_refuse")),
                         "answer": r["answer"][:300], "ms": round((time.perf_counter() - t0) * 1000)})
        if not c.get("must_refuse"):
            rows.append({"case": c, "question": c["question"], "answer": r["answer"], "contexts": r.get("contexts", []),
                         "context_meta": r.get("context_meta", []),
                         "reference": c.get("expected_answer") or "; ".join(c.get("expected_terms", []))})

    metrics: dict[str, float] = dict(refusal_accuracy(runnable, answers))
    errors = metrics.pop("refusal_errors", [])
    if args.metrics == "ragas" and rows:
        metrics.update(ragas_scores(rows, svc.settings))
    elif rows:
        n = len(rows)
        metrics["faithfulness"] = sum(faithfulness_heuristic(r["answer"], r["contexts"], svc.settings.min_claim_support) for r in rows) / n
        metrics["context_precision"] = sum(context_precision_ap(r["context_meta"], r["case"]) for r in rows) / n
        metrics["answer_relevancy"] = sum(answer_relevancy_heuristic(r["case"], r["answer"]) for r in rows) / n

    ok, failures = gate(metrics, thresholds)
    print("\n" + "\n".join(f"{k:<20}{v:>8.3f}   (gate {thresholds.get(k, float('nan')):.2f})" for k, v in metrics.items()))
    if errors:
        print("refusal errors:", errors)
    print("\nGATE:", "PASS" if ok else "FAIL - " + "; ".join(failures))

    report = {"metrics": metrics, "thresholds": thresholds, "passed": ok, "failures": failures,
              "refusal_errors": errors, "skipped": skipped, "metric_engine": args.metrics, "cases": per_case}
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not args.no_mlflow and os.getenv("MLFLOW_ENABLED", "true").lower() == "true":
        log_eval_run(svc.settings.with_overrides(mlflow_enabled=True), f"gate-{args.metrics}",
                     {"golden": args.golden, "n_cases": len(runnable), "engine": args.metrics}, metrics,
                     {"report.json": json.dumps(report, indent=2)})
    svc.close()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
