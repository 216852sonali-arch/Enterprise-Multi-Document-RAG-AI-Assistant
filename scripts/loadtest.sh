#!/usr/bin/env bash
# Runs the three load stages (10, 50, 100 concurrent users) against a running stack.
set -euo pipefail
HOST="${1:-http://localhost:8000}"
RUN_TIME="${RUN_TIME:-3m}"
mkdir -p loadtest
for USERS in 10 50 100; do
  echo "=== ${USERS} concurrent users, ${RUN_TIME} ==="
  locust -f locustfile.py --headless --host "$HOST" -u "$USERS" -r "$(( USERS > 20 ? 10 : USERS ))" \
         --run-time "$RUN_TIME" --csv "loadtest/users_${USERS}" --only-summary
done
python scripts/loadtest_report.py "$@" || true
