.PHONY: install lock test lint typecheck eval eval-retrieval calibrate golden loadtest up down api worker ui
install:
	pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
	pip install -r requirements-dev.txt
lock:                       # regenerate hashes-pinned requirements.lock from requirements.in
	pip-compile --generate-hashes --output-file requirements.lock requirements.in
test:
	PYTHONPATH=. pytest -ra -q tests
lint:
	ruff check .
typecheck:
	mypy enterprise_rag
golden:
	python scripts/make_golden_set.py --sample
eval-retrieval:
	python scripts/eval_retrieval.py --fail-under recall@5=0.85,mrr=0.70
eval:
	python scripts/evaluate.py --metrics heuristic
calibrate:
	python scripts/calibrate.py --apply
loadtest:
	./scripts/loadtest.sh http://localhost:8000
up:
	docker compose up --build -d
down:
	docker compose down
api:
	uvicorn enterprise_rag.api.main:app --host 0.0.0.0 --port 8000
worker:
	arq enterprise_rag.worker.WorkerSettings
ui:
	streamlit run frontend/streamlit_app.py --server.port 8501
