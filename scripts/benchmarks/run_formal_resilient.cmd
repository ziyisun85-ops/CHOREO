@echo off
cd /d G:\Code\Python\HumaSkill
:retry
"G:\App\Miniconda\envs\gmt\python.exe" scripts\benchmarks\run_guarded_formal.py
if "%errorlevel%"=="0" exit /b 0
timeout /t 30 /nobreak >nul
goto retry
