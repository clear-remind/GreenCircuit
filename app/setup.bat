@echo off
cd /d "%~dp0"
chcp 65001 >nul
echo Installing and testing. See setup-log.txt for progress.
call :run >setup-log.txt 2>&1
if errorlevel 1 goto fail
echo PASS - run start.bat
pause
exit /b 0
:fail
echo Check failed. See setup-log.txt
notepad setup-log.txt
pause
exit /b 1
:run
call python_env.bat
if errorlevel 1 exit /b 1
set "PY=.gc312\Scripts\python.exe"
"%PY%" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 exit /b 1
"%PY%" -m pip install -r requirements.txt -c constraints.txt
if errorlevel 1 exit /b 1
"%PY%" -X utf8 -u verify_local.py
exit /b %errorlevel%
