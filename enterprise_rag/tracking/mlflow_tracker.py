"""MLflow tracking of retrieval / answer quality and ingestion performance.

Logging happens on a background thread and can never break or slow a request.
One long-lived run per server process receives step-indexed metrics, which keeps
the MLflow UI readable under heavy traffic."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any

from ..config import Settings

log = logging.getLogger(__name__)


class Tracker:
    def __init__(self, settings: Settings) -> None:
        self.enabled = settings.mlflow_enabled
        self._uri = settings.resolved_mlflow_uri
        self._experiment = settings.mlflow_experiment
        self._q: queue.Queue[tuple[str, dict[str, float], dict[str, str]] | None] = queue.Queue(maxsize=1000)
        self._thread: threading.Thread | None = None
        self._client: Any = None
        self._run_id: str | None = None
        self._steps = {"query": 0, "ingest": 0}
        if self.enabled:
            self._thread = threading.Thread(target=self._worker, name="mlflow-logger", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------ public API
    def log_query(self, metrics: dict[str, float], params: dict[str, str] | None = None) -> None:
        self._submit("query", metrics, params)

    def log_ingestion(self, metrics: dict[str, float], params: dict[str, str] | None = None) -> None:
        self._submit("ingest", metrics, params)

    def close(self) -> None:
        if self._thread and self.enabled:
            try:
                self._q.put_nowait(None)
            except queue.Full:
                pass
            self._thread.join(timeout=5)

    # --------------------------------------------------------------- internals
    def _submit(self, kind: str, metrics: dict[str, float], params: dict[str, str] | None) -> None:
        if not self.enabled:
            return
        try:
            self._q.put_nowait((kind, metrics, params or {}))
        except queue.Full:
            pass  # drop rather than block a request

    def _init_client(self) -> None:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=self._uri)
        exp = client.get_experiment_by_name(self._experiment)
        exp_id = exp.experiment_id if exp else client.create_experiment(self._experiment)
        run = client.create_run(exp_id, run_name=f"api-serving-{time.strftime('%Y%m%d-%H%M%S')}")
        self._client, self._run_id = client, run.info.run_id

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                break
            kind, metrics, params = item
            try:
                if self._client is None:
                    self._init_client()
                from mlflow.entities import Metric

                self._steps[kind] += 1
                step = self._steps[kind]
                ts = int(time.time() * 1000)
                batch = [Metric(f"{kind}.{k}", float(v), ts, step) for k, v in metrics.items()]
                self._client.log_batch(self._run_id, metrics=batch)
            except Exception as exc:  # never let tracking break the app
                log.warning("MLflow logging disabled after error: %s", exc)
                self.enabled = False
                break
        if self._client and self._run_id:
            try:
                self._client.set_terminated(self._run_id)
            except Exception:
                pass


def log_eval_run(
    settings: Settings, run_name: str, params: dict[str, Any], metrics: dict[str, float],
    artifacts: dict[str, str] | None = None,
) -> str | None:
    """Create a standalone MLflow run (used by ``scripts/evaluate.py``)."""
    try:
        import mlflow

        mlflow.set_tracking_uri(settings.resolved_mlflow_uri)
        mlflow.set_experiment(settings.mlflow_experiment + "-eval")
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            for fname, content in (artifacts or {}).items():
                mlflow.log_text(content, fname)
            return str(run.info.run_id)
    except Exception as exc:
        log.warning("Could not log eval run to MLflow: %s", exc)
        return None
