@echo off
rem Scores every Creative4AI MiniLang model on real LawSap questions. Takes about 6 minutes.
cd /d "%~dp0"
if not exist target\release\strata.exe cargo build --release
python training\harness\harness.py --models models\creative4ai-minilang-legal.smod models\creative4ai-minilang.smod none --show
pause
