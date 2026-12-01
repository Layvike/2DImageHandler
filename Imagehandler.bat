@echo off
rem 2D Animated Imagehandler - launcher
rem Double-click this file to start the app.
rem
rem It uses the project's own virtual environment when present, so nothing has
rem to be installed globally. If the environment is missing it says so instead
rem of failing with a cryptic import error.

setlocal
cd /d "%~dp0"

set "PYTHON=%~dp0.venv\Scripts\pythonw.exe"
set "PYTHON_ERRCHECK=%~dp0.venv\Scripts\python.exe"

if not exist "%PYTHON%" goto no_venv
if not exist "%~dp0imagehandler\__init__.py" goto wrong_place

rem Run detached, with no console window. pythonw.exe has no console of its
rem own, and "start" without /b returns immediately so this file exits at once.
rem stderr goes to a log; it is deleted first so an empty file never implies a
rem problem that has already been fixed.
rem
rem A file dropped onto this file arrives as %1 and is opened directly.
if exist "%~dp0imagehandler_error.log" del /q "%~dp0imagehandler_error.log"
if "%~1"=="" (
    start "" cmd /c """%PYTHON%"" -m imagehandler.app 2> "%~dp0imagehandler_error.log""
) else (
    start "" cmd /c """%PYTHON%"" -m imagehandler.app "%~1" 2> "%~dp0imagehandler_error.log""
)
goto :eof

:no_venv
echo.
echo Cannot start Imagehandler: the Python environment is missing.
echo.
echo Expected: "%PYTHON%"
echo.
echo Create it once, from this folder, with:
echo     python -m venv .venv
echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
pause
goto :eof

:wrong_place
echo.
echo This launcher must stay in the project folder next to "imagehandler".
echo.
pause
goto :eof
