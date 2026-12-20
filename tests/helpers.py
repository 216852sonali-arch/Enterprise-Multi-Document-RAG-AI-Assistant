import tempfile
from pathlib import Path

from enterprise_rag.config import Settings
from enterprise_rag.services import Services


def make_settings(tmp: str | None = None, **kw) -> Settings:
    tmp = tmp or tempfile.mkdtemp()
    base = dict(
        data_dir=tmp, vector_backend="memory", embedding_backend="hash",
        reranker_enabled=False, llm_provider="extractive", pdf_ocr_enabled=False, redis_url="", ingest_mode="thread", log_json=False, verify_groundedness=True, mlflow_enabled=False,
        jwt_secret="test-secret-test-secret-test-secret", chunk_size=400, chunk_overlap=60,
        min_chunk_chars=60, chunk_min_tokens=50, chunk_max_tokens=100, embed_batch_size=16, ingest_workers=1,
    )
    base.update(kw)
    return Settings(**base)


def make_services(**kw) -> Services:
    return Services(make_settings(**kw))


def wait_ready(svc: Services, owner: int, doc_id: str, timeout: float = 60.0) -> dict:
    import time

    t = time.time()
    while time.time() - t < timeout:
        d = svc.db.get_document(doc_id, owner)
        if d and d["status"] in ("ready", "failed"):
            return d
        time.sleep(0.05)
    raise TimeoutError("ingestion did not finish")


def write_sample_files(dirpath: Path) -> dict[str, Path]:
    import csv

    from docx import Document
    from openpyxl import Workbook
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    out = {}
    pdf = dirpath / "policy.pdf"
    c = canvas.Canvas(str(pdf), pagesize=A4)
    pages = [
        "Remote Work Policy. Employees may work remotely up to three days per week with manager approval. "
        "Remote workers must be reachable during core hours from 10:00 to 16:00.",
        "Expense Policy. Meals during business travel are reimbursed up to 60 dollars per day. "
        "Receipts are required for every expense above 25 dollars.",
        "Security Policy. Laptops must use full disk encryption. Passwords must be rotated every 90 days "
        "and multi factor authentication is mandatory for all VPN access.",
    ]
    for text in pages:
        y = 780
        words = text.split()
        line = ""
        for w in words:
            if len(line) + len(w) > 80:
                c.drawString(50, y, line)
                y -= 16
                line = ""
            line += w + " "
        c.drawString(50, y, line)
        c.showPage()
    c.save()
    out["pdf"] = pdf

    docx = dirpath / "handbook.docx"
    d = Document()
    d.add_heading("Onboarding", level=1)
    d.add_paragraph("New hires receive a laptop and badge on their first day. The buddy program pairs each hire with a mentor for 90 days.")
    d.add_heading("Benefits", level=1)
    d.add_paragraph("Health insurance starts on day one. The company matches 401k contributions up to 4 percent.")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Plan", "Annual Leave"
    t.cell(1, 0).text, t.cell(1, 1).text = "Standard", "25 days"
    d.save(str(docx))
    out["docx"] = docx

    csvp = dirpath / "sales.csv"
    with open(csvp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["region", "product", "revenue", "units"])
        for i in range(300):
            w.writerow([["North", "South", "East", "West"][i % 4], f"Widget-{i % 7}", 100 + i, i % 13 + 1])
    out["csv"] = csvp

    xlsx = dirpath / "staff.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "Staff"
    ws.append(["name", "department", "salary"])
    for i in range(50):
        ws.append([f"Person {i}", ["Engineering", "Sales", "HR"][i % 3], 50000 + i * 100])
    wb.save(str(xlsx))
    out["xlsx"] = xlsx

    txt = dirpath / "notes.md"
    txt.write_text("# Roadmap\n\nQ1 focus is the mobile app launch.\n\n## Risks\n\nVendor delays could push the launch to Q2.\n", encoding="utf-8")
    out["md"] = txt
    return out


def ingest(svc, uid, path, name=None):
    """Upload + wait; returns the final document row."""
    import shutil
    import tempfile

    from enterprise_rag.ingestion.pipeline import sha256_of_file

    path = Path(path)
    work = Path(tempfile.mkdtemp()) / (name or path.name)
    shutil.copy(path, work)
    doc, _ = svc.ingestion.submit(uid, work, work.name, sha256_of_file(work), work.stat().st_size)
    return wait_ready(svc, uid, doc["id"])


SAMPLE = Path(__file__).resolve().parents[1] / "sample_data"


class FakeRedis:
    """The subset of redis-py used by RedisKV."""

    def __init__(self):
        self.d, self.ttl = {}, {}

    def get(self, k): return self.d.get(k) if not isinstance(self.d.get(k), set) else None
    def set(self, k, v, ex=None): self.d[k] = str(v); self.ttl[k] = ex
    def delete(self, *ks): [self.d.pop(k, None) for k in ks]
    def incrby(self, k, n): self.d[k] = str(int(self.d.get(k, 0)) + n); return int(self.d[k])
    def expire(self, k, s): self.ttl[k] = s
    def sadd(self, k, m): self.d.setdefault(k, set()).add(m)
    def smembers(self, k): return set(self.d.get(k, set()))
    def ping(self): return True


def ingest_path_with_dispatcher(tc):
    """Queue-mode semantics: submit() only enqueues; a worker later calls run_job()."""
    svc = make_services()
    try:
        queued = []

        class Recorder:
            kind = "queue"

            def dispatch(self, doc_id):
                queued.append(doc_id)

            def shutdown(self):
                pass

        svc.ingestion.dispatcher = Recorder()
        uid = svc.db.create_user("q", "x")
        import shutil
        import tempfile

        from enterprise_rag.ingestion.pipeline import sha256_of_file

        work = Path(tempfile.mkdtemp()) / "notes.md"
        shutil.copy(SAMPLE / "notes.md", work)
        doc, new = svc.ingestion.submit(uid, work, "notes.md", sha256_of_file(work), 50)
        tc.assertTrue(new)
        tc.assertEqual(queued, [doc["id"]])
        tc.assertEqual(svc.db.get_document(doc["id"])["status"], "queued")
        svc.ingestion.run_job(doc["id"])  # <- what the arq worker does
        tc.assertEqual(svc.db.get_document(doc["id"])["status"], "ready")
        svc.ingestion.run_job(doc["id"])  # idempotent: a duplicate job is a no-op
        tc.assertEqual(svc.db.get_document(doc["id"])["attempts"], 1)
    finally:
        svc.close()
