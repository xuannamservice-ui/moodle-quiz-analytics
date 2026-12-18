@echo off
cd /d "%~dp0"
start "" http://127.0.0.1:8050
python dashboard\server.py --host 127.0.0.1 --port 8050
pause
