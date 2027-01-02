@echo off
rem Starts Strata in the background with its web UI. Data lives in the "my-data" folder. Stop it with "Stop Strata.cmd".
cd /d "%~dp0"
curl -s -o nul http://127.0.0.1:7070/api/stats && (echo Strata is already running. & start "" http://127.0.0.1:7070/ & exit /b 0)
if not exist target\release\strata.exe (
  echo Building Strata the first time, this takes a minute...
  cargo build --release || (pause & exit /b 1)
)
start "Strata" /min target\release\strata.exe serve my-data
timeout /t 2 /nobreak >nul
start "" http://127.0.0.1:7070/
echo Strata is running: http://127.0.0.1:7070/   (Stop Strata.cmd stops it)
timeout /t 3 >nul
