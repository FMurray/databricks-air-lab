@echo off
rem airlab for Windows (cmd.exe, ConEmu, PowerShell): the same commands as the ./airlab bash launcher.
rem
rem   airlab init train --from my_notebook.py
rem   airlab deps train --index-url <mirror>
rem   airlab check train -p <profile>
rem   airlab run train -p <profile> --watch
rem
rem Needs Python >= 3.8 (the py launcher or python on PATH), git and the Databricks CLI (>= 1.18).
rem Runs from any directory; relative paths you pass are relative to where you are.
setlocal
set "REPO=%~dp0"
if "%REPO:~-1%"=="\" set "REPO=%REPO:~0,-1%"
if defined PYTHONPATH set "PYTHONPATH=%REPO%;%PYTHONPATH%"
if not defined PYTHONPATH set "PYTHONPATH=%REPO%"
rem Files airlab reads and writes are UTF-8 whatever the console code page is.
set "PYTHONUTF8=1"
where py >nul 2>nul
if errorlevel 1 goto use_python
py -3 -m utils.airlab %*
exit /b %ERRORLEVEL%
:use_python
where python >nul 2>nul
if errorlevel 1 goto no_python
python -m utils.airlab %*
exit /b %ERRORLEVEL%
:no_python
echo airlab: needs Python ^>= 3.8 on PATH 1>&2
exit /b 2
