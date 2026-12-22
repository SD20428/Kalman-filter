@echo off
rem ASCII only: Korean text can break in cmd.
title Sensor Noise Lab
cd /d "%~dp0"
".venv\Scripts\python.exe" -c "import numpy" >nul 2>nul && goto run

echo First run: installing packages. This can take a few minutes.
py -3 -c "import sys; sys.exit(sys.version_info < (3, 11))" 2>nul || goto nopython
if not exist ".venv\Scripts\python.exe" py -3 -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r requirements.txt || goto failed

:run
".venv\Scripts\python.exe" server.py --open || goto failed
exit /b 0

:nopython
echo Python 3.11 or newer is required: https://www.python.org/downloads/
pause
exit /b 1

:failed
echo.
echo Something went wrong. Check the message above.
pause
exit /b 1
