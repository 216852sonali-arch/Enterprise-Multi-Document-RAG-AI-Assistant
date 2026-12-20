# Contributing

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt        # + Tesseract binary for the OCR tests
pre-commit install                          # ruff, mypy, gitleaks, private-key detection
make test lint                              # pytest + ruff
make eval-retrieval eval                    # golden-set gates (must stay green)
```
Rules
1. Every behaviour change needs a test. Real-service tests live in `tests/test_integration_real.py`, `tests/test_streamlit_ui.py`.
2. **Never answer without retrieved context**; any new generation path must go through `verify` (groundedness) and `_meter` (usage/quota).
3. New per-process state is a bug: rate limits, caches, queues, counters belong in `infra/kv.py` (Redis) or SQLite.
4. Anything that deletes data must be idempotent and wired into `lifecycle.DocumentLifecycle`.
5. Add a golden-set case (including a `must_refuse` one) for retrieval/answer changes; `python scripts/make_golden_set.py --validate eval/golden_set.jsonl`.
6. Dependencies: edit `requirements.in`, then `make lock`; keep `requirements.txt` pins in sync.
