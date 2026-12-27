@echo off
cd /d "%~dp0"
if not exist ".gc312\Scripts\python.exe" (
 echo Run choose_model.bat and setup.bat first.
 pause
 exit /b 1
)
".gc312\Scripts\python.exe" -X utf8 server.py
if errorlevel 1 pause
