@echo off
rem Opens a finished run in the nerfstudio web viewer:  view.bat <run_name>   then http://localhost:7007
setlocal
set "ROOT=%~dp0..\.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
set "PYTHONPATH=%ROOT%\src"
if not exist "%ROOT%\env\python.exe" (
  echo Not installed yet: run scripts\windows\setup.bat first.
  exit /b 1
)
"%ROOT%\env\python.exe" -m drone360.view %*
