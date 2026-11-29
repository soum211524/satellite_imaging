@echo off
REM Starts the API (port 8000) and the dashboard (port 8501) in two windows.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
start "GeoDiffusion API" cmd /k ".venv\Scripts\activate.bat && uvicorn backend.app.main:app --port 8000"
timeout /t 8 >nul
start "GeoDiffusion Dashboard" cmd /k ".venv\Scripts\activate.bat && streamlit run frontend\app.py"
echo API docs:  http://127.0.0.1:8000/docs
echo Dashboard: http://localhost:8501
