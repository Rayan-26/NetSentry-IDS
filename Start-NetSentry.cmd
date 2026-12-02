@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m streamlit run streamlit_app.py --server.address 127.0.0.1
) else (
  set "PYTHONPATH=%~dp0vendor"
  python -m streamlit run streamlit_app.py --server.address 127.0.0.1
)
if errorlevel 1 pause

