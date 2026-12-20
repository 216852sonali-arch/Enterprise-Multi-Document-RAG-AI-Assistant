"""Retrieval-only evaluation (Recall@k, MRR) against ``expected_pages`` - no generation involved.

    python scripts/eval_retrieval.py --docs sample_data --golden eval/golden_set.jsonl --k 1,3,5,10
    python scripts/eval_retrieval.py --fail-under recall@5=0.85,mrr=0.60 --json eval/retrieval_report.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _evalenv  # noqa: E402

from enterprise_rag.evaluation import gate, load_golden, parse_thresholds, retrieval_metrics  # noqa: E402

MODES = {
    "vector": dict(use_vector=True, use_bm25=False, use_rerank=False),
    "bm25": dict(use_vector=False, use_bm25=True, use_rerank=False),
    "hybrid": dict(use_vector=True, use_bm25=True, use_rerank=False),
    "hybrid+rerank": dict(use_vector=True, use_bm25=True, use_rerank=True),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", default="sample_data")
    ap.add_argument("--golden", default="eval/golden_set.jsonl")
    ap.add_argument("--k", default="1,3,5,10")
    ap.add_argument("--modes", default="vector,bm25,hybrid,hybrid+rerank")
    ap.add_argument("--fail-under", default="", help="e.g. recall@5=0.85,mrr=0.6 (applies to the best mode)")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    ks = tuple(int(x) for x in args.k.split(","))
    cases = [c for c in load_golden(args.golden) if not c.get("must_refuse")]
    svc, uid = _evalenv.build_env(args.docs)
    scope = svc.access.scope(uid)
    print(f"{len(cases)} answerable cases, {len(scope.docs)} documents indexed, embedder={svc.embedder.name}, "
          f"reranker={'on' if svc.reranker.active else 'off'}\n")

    results = {}
    header = f"{'mode':<16}" + "".join(f"{'R@' + str(k):>8}" for k in ks) + f"{'MRR':>8}"
    print(header)
    for mode in args.modes.split(","):
        flags = MODES[mode]
        if flags["use_rerank"] and not svc.reranker.active:
            print(f"{mode:<16}  (skipped: cross-encoder unavailable)")
            continue

        def fetch(q: str, flags=flags) -> list:  # type: ignore[no-untyped-def]
            res = svc.retriever.retrieve(scope, q, None, max(ks), **flags)
            return [h.metadata for h in res.hits]

        m = retrieval_metrics(cases, fetch, ks)
        results[mode] = m
        print(f"{mode:<16}" + "".join(f"{m[f'recall@{k}']:>8.2f}" for k in ks) + f"{m['mrr']:>8.2f}")

    failed: list[str] = []
    if args.fail_under and results:
        best = results.get("hybrid+rerank") or results.get("hybrid") or next(iter(results.values()))
        ok, failed = gate({k: v for k, v in best.items() if isinstance(v, float)},
                          parse_thresholds(args.fail_under, {}))
        print("\nGATE:", "PASS" if ok else "FAIL " + "; ".join(failed))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"modes": results, "failures": failed}, indent=2), encoding="utf-8")
    svc.close()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
