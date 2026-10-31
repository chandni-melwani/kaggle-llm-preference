@echo off
cd /d "%~dp0\.."
".venv\Scripts\python.exe" -u "scripts\run_phase3.py" >> "logs\train_phase3.log" 2>&1

