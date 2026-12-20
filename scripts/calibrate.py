"""Calibrate ``RERANK_MIN_SCORE`` per Chroma collection (stored in the collection metadata).

    python scripts/calibrate.py --docs my_docs --golden my_docs/golden.jsonl            # report only
    python scripts/calibrate.py --docs my_docs --golden eval/golden_set.jsonl --apply   # write to the live collection

Positive scores come from answerable golden questions, negatives from ``must_refuse`` questions
(plus optional extra off-topic lines in ``--negatives``). The threshold maximising balanced accuracy is
saved in the live collection's metadata (``calibration``), so every worker picks it up within a minute -
no ``.env`` edit or restart. Needs the real cross-encoder.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _evalenv  # noqa: E402

from enterprise_rag.calibration import ThresholdProvider, best_threshold  # noqa: E402
from enterprise_rag.config import Settings  # noqa: E402
from enterprise_rag.evaluation import load_golden  # noqa: E402
from enterprise_rag.retrieval.embeddings import make_embedder  # noqa: E402
from enterprise_rag.retrieval.vector_store import make_store  # noqa: E402
from enterprise_rag.tracking.mlflow_tracker import log_eval_run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", default="sample_data")
    ap.add_argument("--golden", default="eval/golden_set.jsonl")
    ap.add_argument("--negatives", default="eval/negatives.txt")
    ap.add_argument("--apply", action="store_true", help="store the result in the LIVE collection metadata")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    svc, uid = _evalenv.build_env(args.docs)
    if not svc.reranker.load():
        print("The cross-encoder could not be loaded (offline? RERANKER_ENABLED=false?). Nothing to calibrate.")
        return 1
    scope = svc.access.scope(uid)

    def top(q: str) -> float:
        res = svc.retriever.retrieve(scope, q, None, svc.settings.final_k)
        return max((h.score for h in res.hits), default=-20.0)

    cases = load_golden(args.golden)
    pos = [top(c["question"]) for c in cases if not c.get("must_refuse")]
    neg_q = [c["question"] for c in cases if c.get("must_refuse")]
    if Path(args.negatives).exists():
        neg_q += [x.strip() for x in Path(args.negatives).read_text(encoding="utf-8").splitlines() if x.strip()]
    neg = [top(q) for q in neg_q]
    print(f"answerable top scores   min {min(pos):.2f}  median {sorted(pos)[len(pos) // 2]:.2f}  max {max(pos):.2f}  (n={len(pos)})")
    print(f"unanswerable top scores min {min(neg):.2f}  median {sorted(neg)[len(neg) // 2]:.2f}  max {max(neg):.2f}  (n={len(neg)})")
    t, stats = best_threshold(pos, neg)
    stats.update(n_answerable=len(pos), n_unanswerable=len(neg), embedder=svc.embedder.name)
    print(f"\nRecommended threshold: {t}   (answers {stats['answer_rate']:.0%} of answerable, refuses {stats['refusal_rate']:.0%} of unanswerable)")

    if args.apply:
        live = Settings.from_env()
        store = make_store(live, make_embedder(live).name)
        ok = ThresholdProvider(store, live.rerank_min_score).set(t, stats)
        print(f"Stored in live collection '{getattr(store, 'collection_name', 'memory')}': {'OK' if ok else 'FAILED (kept .env value)'}")
        if not ok:
            return 1
    else:
        print("(dry run - add --apply to store it in the live collection metadata)")
    if not args.no_mlflow:
        log_eval_run(svc.settings.with_overrides(mlflow_enabled=True), "calibration", {"recommended": t, "apply": args.apply},
                     {**{k: v for k, v in stats.items() if isinstance(v, float)}, "threshold": t},
                     {"scores.json": json.dumps({"answerable": pos, "unanswerable": neg}, indent=2)})
    svc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
