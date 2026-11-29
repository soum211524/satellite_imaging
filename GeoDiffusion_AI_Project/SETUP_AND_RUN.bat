@echo off
REM GeoDiffusion AI - one-time setup + full experiment (Windows).
REM Double-click this file, or run it from a terminal inside the project folder.
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
if not exist .venv (
  echo Creating virtual environment...
  %PY% -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt || goto :error
python -m pytest -q tests || echo Tests reported a problem - continuing.
python scripts\run_all.py %*
echo.
echo Finished. Results are in outputs\experiment and docs\figures
pause
exit /b 0
:error
echo Setup failed - see the message above.
pause
exit /b 1
