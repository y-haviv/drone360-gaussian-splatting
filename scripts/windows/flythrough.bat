@echo off
rem Renders a fly-through video along the flight path:  flythrough.bat <run_name>  (runs\<run_name>\flythrough.mp4)
setlocal
set "ROOT=%~dp0..\.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
set "PYTHONPATH=%ROOT%\src"
if not exist "%ROOT%\env\python.exe" (
  echo Not installed yet: run scripts\windows\setup.bat first.
  exit /b 1
)
"%ROOT%\env\python.exe" -m drone360.flythrough %*
