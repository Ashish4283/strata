@echo off
rem Stops Strata cleanly: it saves the key-value store and search graphs first.
set AUTH=
if defined STRATA_PASSWORD set AUTH=-H "Authorization: Bearer %STRATA_PASSWORD%"
curl -s -X POST -H "Content-Type: application/json" %AUTH% -d "{}" http://127.0.0.1:7070/api/shutdown >nul && (echo Strata saved and stopped.) || (echo Strata was not running.)
timeout /t 3 >nul
