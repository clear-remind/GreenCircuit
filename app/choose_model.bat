@echo off
cd /d "%~dp0"
call python_env.bat
if errorlevel 1 goto failed
".gc312\Scripts\python.exe" -X utf8 choose_model.py
if not errorlevel 1 exit /b 0
:failed
pause
exit /b 1
