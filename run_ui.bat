@echo off
cd /d "%~dp0"
streamlit run frontend/streamlit_app.py --server.port 8501
