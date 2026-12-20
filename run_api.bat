@echo off
cd /d "%~dp0"
uvicorn enterprise_rag.api.main:app --host 0.0.0.0 --port 8000
