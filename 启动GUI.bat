@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo 未找到项目虚拟环境，请先检查 .venv。
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 gui.py
if errorlevel 1 pause
