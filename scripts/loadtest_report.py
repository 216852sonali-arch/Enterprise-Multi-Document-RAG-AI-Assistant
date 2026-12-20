"""Summarise loadtest/users_*_stats.csv: P50/P95/P99 and error rate for /chat/stream, optional gating."""

import argparse
import csv
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="loadtest")
    ap.add_argument("--p95-ms-max", type=float, default=0, help="fail if P95 of /chat/stream exceeds this (0 = report only)")
    ap.add_argument("--error-rate-max", type=float, default=0, help="fail if the failure share exceeds this (0 = report only)")
    args = ap.parse_args()

    rows, bad = [], []
    for f in sorted(Path(args.dir).glob("users_*_stats.csv"), key=lambda p: int(p.stem.split("_")[1])):
        users = int(f.stem.split("_")[1])
        by_name = {r["Name"]: r for r in csv.DictReader(f.open(encoding="utf-8"))}
        chat, ttft = by_name.get("/chat/stream"), by_name.get("/chat/stream first token")
        if not chat:
            continue
        n, fails = int(chat["Request Count"]), int(chat["Failure Count"])
        rate = fails / n if n else 0.0
        rows.append((users, n, rate, float(chat["50%"]), float(chat["95%"]), float(chat["99%"]),
                     float(ttft["95%"]) if ttft else float("nan"), float(chat["Requests/s"])))
        if args.p95_ms_max and rows[-1][4] > args.p95_ms_max:
            bad.append(f"{users} users: P95 {rows[-1][4]:.0f} ms > {args.p95_ms_max:.0f}")
        if args.error_rate_max and rate > args.error_rate_max:
            bad.append(f"{users} users: error rate {rate:.2%} > {args.error_rate_max:.2%}")
    print(f"{'users':>6}{'reqs':>8}{'err %':>8}{'P50 ms':>9}{'P95 ms':>9}{'P99 ms':>9}{'TTFT95':>9}{'req/s':>8}")
    for u, n, e, p50, p95, p99, t95, rps in rows:
        print(f"{u:>6}{n:>8}{e * 100:>8.2f}{p50:>9.0f}{p95:>9.0f}{p99:>9.0f}{t95:>9.0f}{rps:>8.2f}")
    if bad:
        print("\nFAIL:", "; ".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
