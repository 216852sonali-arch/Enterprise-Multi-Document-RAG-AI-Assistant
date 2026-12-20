#!/usr/bin/env bash
cd "$(dirname "$0")"
exec uvicorn enterprise_rag.api.main:app --host 0.0.0.0 --port 8000
