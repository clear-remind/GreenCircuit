@echo off
if exist ".gc312\Scripts\python.exe" exit /b 0
py -3.12 -m venv .gc312
if exist ".gc312\Scripts\python.exe" exit /b 0
python -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,12) else 1)"
if errorlevel 1 (
 echo Install 64-bit Python 3.12 with Tcl/Tk support first.
 exit /b 1
)
python -m venv .gc312
if errorlevel 1 exit /b 1
exit /b 0
