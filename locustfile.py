"""Load test for POST /chat/stream.

    pip install -r requirements-loadtest.txt
    ./scripts/loadtest.sh http://localhost:8000          # 10 -> 50 -> 100 concurrent users, CSV in loadtest/
    python scripts/loadtest_report.py --p95-ms-max 10000 --error-rate-max 0.01

Every simulated user registers its own account (so per-user rate limits and RBAC behave realistically),
uploads sample_data/policy.pdf once, waits until it is indexed, then asks questions in a loop.
Registration must be enabled (ALLOW_REGISTRATION=true) on the target. Metrics reported by Locust:
  POST /chat/stream      total time until the final 'done' event
  TTFT /chat/stream      time to the first streamed token   (the latency users actually feel)
"""

import json
import os
import random
import time
import uuid
from pathlib import Path

from locust import HttpUser, between, events, task

QUESTIONS = [
    "How many days per week can employees work remotely?",
    "What are the core hours for remote workers?",
    "How much are meals reimbursed during business travel?",
    "When are receipts required for expenses?",
    "How often must passwords be rotated?",
    "Compare the remote work policy and the expense policy",
    "What is the airspeed velocity of an unladen swallow?",  # must be refused quickly
]
DOC = Path(os.getenv("LOAD_DOC", Path(__file__).parent / "sample_data" / "policy.pdf"))
PASSWORD = "LoadTest-" + uuid.uuid4().hex[:8]


class RagUser(HttpUser):
    wait_time = between(1, 3)

    def on_start(self) -> None:
        self.name_ = f"lt_{uuid.uuid4().hex[:10]}"
        self.client.post("/auth/register", json={"username": self.name_, "password": PASSWORD}, name="/auth/register")
        r = self.client.post("/auth/token", data={"username": self.name_, "password": PASSWORD}, name="/auth/token")
        self.headers = {"Authorization": f"Bearer {r.json()['access_token']}"}
        with open(DOC, "rb") as fh:
            self.client.post("/documents", files=[("files", (DOC.name, fh))], headers=self.headers, name="/documents")
        deadline = time.time() + 300
        while time.time() < deadline:  # wait for indexing so the benchmark measures chat, not ingestion
            docs = self.client.get("/documents", headers=self.headers, name="/documents (poll)").json()
            if docs and docs[0]["status"] in ("ready", "failed"):
                break
            time.sleep(1)

    @task
    def ask(self) -> None:
        question = random.choice(QUESTIONS)
        started = time.perf_counter()
        first_token = None
        done = False
        error = ""
        with self.client.post("/chat/stream", json={"question": question, "session_id": self.name_},
                              headers=self.headers, stream=True, catch_response=True, name="/chat/stream") as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return
            for line in resp.iter_lines():
                if not line:
                    continue
                ev = json.loads(line)
                if ev["event"] == "token" and first_token is None:
                    first_token = time.perf_counter()
                elif ev["event"] == "done":
                    done = True
                elif ev["event"] == "error":
                    error = ev.get("detail", "error")
            if error or not done:
                resp.failure(error or "stream ended without a 'done' event")
            else:
                resp.success()
        if first_token is not None:
            events.request.fire(request_type="TTFT", name="/chat/stream first token",
                                response_time=(first_token - started) * 1000, response_length=0,
                                exception=None, context={})
