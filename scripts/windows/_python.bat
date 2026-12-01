@echo off
rem Used by the other .bat files (run from the repo root). Sets PY to the project's own
rem environment (.venv, made by setup.bat) if it exists, else to the system python.
set "PY=python"
if exist "%CD%\.venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
