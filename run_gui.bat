@echo off
setlocal
set "GUI_PYTHON=%USERPROFILE%\anaconda3\envs\moval\python.exe"
if exist "%GUI_PYTHON%" (
    "%GUI_PYTHON%" "%~dp0main.py"
) else (
    python "%~dp0main.py"
)
if errorlevel 1 pause
