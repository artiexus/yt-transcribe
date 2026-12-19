@echo off
py -3 "%~dp0transcribe.py" %*
if "%~1"=="" pause
