@echo off
setlocal
cd /d "%~dp0..\.."
set "PY=..\RAGAssets\runtime\venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Local environment missing. See course\DEPLOY.md. Starting preview only.
  python -X utf8 course\demo\local.py
) else (
  "%PY%" -X utf8 course\demo\local.py --live
)
if errorlevel 1 pause
