#!/usr/bin/env bash
cd "$(dirname "$0")"
exec arq enterprise_rag.worker.WorkerSettings
