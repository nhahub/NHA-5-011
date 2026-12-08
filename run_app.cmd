@echo off
cd /d "%~dp0app"
if not exist node_modules call npm install
if errorlevel 1 exit /b 1
call npm run dev
