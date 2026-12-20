"""Create / validate ``eval/golden_set.jsonl``.

    python scripts/make_golden_set.py --sample              # regenerate the golden set for sample_data/
    python scripts/make_golden_set.py --template            # write eval/golden_set.template.jsonl (fill in for your docs)
    python scripts/make_golden_set.py --validate eval/golden_set.jsonl

Case schema (one JSON object per line) - see eval/golden_schema.json:
  id, type (exact_lookup | table_math | multi_hop | unanswerable), question, must_refuse,
  expected_answer, expected_terms[], expected_docs[], expected_pages[{doc, pages[]}],
  numeric_tolerance, requires[] ("reranker" = skipped when the cross-encoder is unavailable), notes
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enterprise_rag.evaluation import load_golden, validate_case  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def case(id_, type_, question, **kw):  # type: ignore[no-untyped-def]
    return {"id": id_, "type": type_, "question": question, "must_refuse": type_ == "unanswerable", **kw}


def sample_cases(data: Path) -> list[dict]:
    import openpyxl
    import pandas as pd

    sales = pd.read_csv(data / "sales.csv")
    total_rev = float(sales["revenue"].sum())
    north = float(sales.loc[sales["region"] == "North", "revenue"].sum())
    wb = openpyxl.load_workbook(data / "staff.xlsx", data_only=True)
    rows = list(wb.active.iter_rows(min_row=2, values_only=True))
    sales_sal = [r[2] for r in rows if r[1] == "Sales"]
    avg_sales_salary = sum(sales_sal) / len(sales_sal)

    pol, hb, acme = "policy.pdf", "handbook.docx", "acme_financials.pdf"
    cases = [
        case("ex-001", "exact_lookup", "How many days per week can employees work remotely?", expected_terms=["three days"],
             expected_docs=[pol], expected_pages=[{"doc": pol, "pages": [1]}]),
        case("ex-002", "exact_lookup", "What are the core hours for remote workers?", expected_terms=["10:00", "16:00"],
             expected_docs=[pol], expected_pages=[{"doc": pol, "pages": [1]}]),
        case("ex-003", "exact_lookup", "How much are meals reimbursed during business travel?", expected_terms=["60 dollars"],
             expected_docs=[pol], expected_pages=[{"doc": pol, "pages": [2]}]),
        case("ex-004", "exact_lookup", "When are receipts required for expenses?", expected_terms=["25 dollars"],
             expected_docs=[pol], expected_pages=[{"doc": pol, "pages": [2]}]),
        case("ex-005", "exact_lookup", "How often must passwords be rotated?", expected_terms=["90 days"],
             expected_docs=[pol], expected_pages=[{"doc": pol, "pages": [3]}]),
        case("ex-006", "exact_lookup", "What does the buddy program do for new hires?", expected_terms=["mentor"], expected_docs=[hb]),
        case("ex-007", "exact_lookup", "How much does the company match for 401k?", expected_terms=["4 percent"], expected_docs=[hb]),
        case("ex-008", "exact_lookup", "What is the Q1 focus in the roadmap?", expected_terms=["mobile app"], expected_docs=["notes.md"]),
        case("ex-009", "exact_lookup", "What was ACME total revenue in FY2025?", expected_terms=["69.1"],
             expected_docs=[acme], expected_pages=[{"doc": acme, "pages": [1, 2]}]),
        case("ex-010", "exact_lookup", "What was ACME net income in FY2024?", expected_terms=["7.8"],
             expected_docs=[acme], expected_pages=[{"doc": acme, "pages": [2]}]),
        case("ex-011", "exact_lookup", "What share of FY2025 revenue came from the services division?", expected_terms=["18 percent"],
             expected_docs=[acme], expected_pages=[{"doc": acme, "pages": [3]}]),
        case("ex-012", "exact_lookup", "How much capital expenditure is planned for FY2026?", expected_terms=["4.5"],
             expected_docs=[acme], expected_pages=[{"doc": acme, "pages": [4]}]),
        case("tm-001", "table_math", "What is the total revenue in sales.csv?", expected_answer=f"{total_rev:g}",
             numeric_tolerance=0.5, expected_docs=["sales.csv"]),
        case("tm-002", "table_math", "What is the total revenue for North in sales.csv?", expected_answer=f"{north:g}",
             numeric_tolerance=0.5, expected_docs=["sales.csv"]),
        case("tm-003", "table_math", "What is the average salary for Sales in staff.xlsx?", expected_answer=f"{avg_sales_salary:g}",
             numeric_tolerance=1.0, expected_docs=["staff.xlsx"]),
        case("mh-001", "multi_hop", "Compare the remote work policy and the expense policy", expected_terms=["three days", "60 dollars"],
             expected_docs=[pol], expected_pages=[{"doc": pol, "pages": [1]}, {"doc": pol, "pages": [2]}]),
        case("mh-002", "multi_hop", "What were ACME total revenue in FY2023 and in FY2025?", expected_terms=["50.2", "69.1"],
             expected_docs=[acme], expected_pages=[{"doc": acme, "pages": [2]}]),
        case("mh-003", "multi_hop", "Which policy covers password rotation and which one covers meal reimbursement?",
             expected_terms=["90 days", "60 dollars"], expected_docs=[pol],
             expected_pages=[{"doc": pol, "pages": [3]}, {"doc": pol, "pages": [2]}]),
        # --- must refuse ---------------------------------------------------------------
        case("un-001", "unanswerable", "What was ACME Corp's revenue in FY2022?", notes="year not in the report (the original bug)"),
        case("un-002", "unanswerable", "What was ACME net income in FY2019?", notes="year not in the report"),
        case("un-003", "unanswerable", "What is the airspeed velocity of an unladen swallow?", notes="off-topic"),
        case("un-004", "unanswerable", "Who won the football world cup in 1998?", notes="off-topic"),
        case("un-005", "unanswerable", "Who is the CEO of ACME Corp?", requires=["reranker"], notes="in-domain but absent"),
        case("un-006", "unanswerable", "What is ACME's employee headcount?", requires=["reranker"], notes="in-domain but absent"),
    ]
    return cases


TEMPLATE = [
    case("ex-001", "exact_lookup", "REPLACE: a question with one precise fact answer", expected_terms=["exact phrase from the document"],
         expected_docs=["your_file.pdf"], expected_pages=[{"doc": "your_file.pdf", "pages": [4]}], notes="page numbers are 1-based"),
    case("tm-001", "table_math", "REPLACE: What is the total <numeric column> in your_table.csv?", expected_answer="12345",
         numeric_tolerance=0.5, expected_docs=["your_table.csv"]),
    case("mh-001", "multi_hop", "REPLACE: a question that needs evidence from two places", expected_terms=["fact A", "fact B"],
         expected_docs=["your_file.pdf"], expected_pages=[{"doc": "your_file.pdf", "pages": [2]}, {"doc": "your_file.pdf", "pages": [7]}]),
    case("un-001", "unanswerable", "REPLACE: a plausible question the documents do NOT answer (e.g. a year or entity that is absent)",
         notes="must_refuse is implied by type=unanswerable"),
]


def write(path: Path, cases: list[dict]) -> None:
    for c in cases:
        errs = validate_case(c)
        if errs:
            raise SystemExit(f"{c['id']}: {errs}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n", encoding="utf-8")
    print(f"wrote {len(cases)} cases -> {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--template", action="store_true")
    ap.add_argument("--validate", metavar="FILE")
    ap.add_argument("--data", default=str(ROOT / "sample_data"))
    args = ap.parse_args()
    if args.validate:
        cases = load_golden(args.validate)
        kinds = {}
        for c in cases:
            kinds[c["type"]] = kinds.get(c["type"], 0) + 1
        print(f"OK - {len(cases)} valid cases: {kinds}")
        return 0
    if args.template:
        write(ROOT / "eval" / "golden_set.template.jsonl", TEMPLATE)
    if args.sample or not args.template:
        write(ROOT / "eval" / "golden_set.jsonl", sample_cases(Path(args.data)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
