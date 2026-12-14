@echo off
cd /d "%~dp0"
echo ========================================================
echo  Starting SkinScan Agentic AI Medical Portal
echo  Access at: http://localhost:7860
echo ========================================================
start "" http://localhost:7860
python web_server.py
pause
