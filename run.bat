@echo off
cd /d %~dp0
set "UVICORN=uvicorn"
if exist ".venv\Scripts\uvicorn.exe" set "UVICORN=..\.venv\Scripts\uvicorn.exe"
start "SportIQ API" cmd /k "cd backend && %UVICORN% main:app --host 127.0.0.1 --port 8001"
start "SportIQ UI" cmd /k "cd frontend && npm run dev -- --host 127.0.0.1 --port 5174"
echo SportIQ AI running at http://127.0.0.1:5174/  (API: http://127.0.0.1:8001/docs)
