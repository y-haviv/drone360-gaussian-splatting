@echo off
rem drone360 full pipeline:  run.bat <stitched_360_video.mp4> <run_name> [--osv part1.OSV part2.OSV] [options]
rem Output in runs\<run_name>\ , summary in runs\<run_name>\report.md
setlocal
set "ROOT=%~dp0..\.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
set "PYTHONPATH=%ROOT%\src"
if not exist "%ROOT%\env\python.exe" (
  echo Not installed yet: run scripts\windows\setup.bat first.
  exit /b 1
)
"%ROOT%\env\python.exe" -m drone360.run_experiment %*
