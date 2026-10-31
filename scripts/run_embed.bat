@echo off
cd /d "%~dp0\.."
".venv\Scripts\python.exe" -u "scripts\run_phase3_embeddings.py" >> "logs\embed.log" 2>&1

