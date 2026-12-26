@echo off
setlocal
set "BOT_PYTHON=%~dp0venv\Scripts\python.exe"
if not exist "%BOT_PYTHON%" set "BOT_PYTHON=python.exe"
"%BOT_PYTHON%" -X utf8 "%~dp0bot.py" %*
exit /b %errorlevel%
