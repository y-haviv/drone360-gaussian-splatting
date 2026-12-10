@echo off
rem Plans a route on a finished run's collision map (after web.bat):  route.bat <run_name> [--goals 4]
rem Output: runs\<run_name>\route\route.json and route.png; the route is added to the browser viewer.
setlocal
set "ROOT=%~dp0..\.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
set "PYTHONPATH=%ROOT%\src"
if not exist "%ROOT%\env\python.exe" (
  echo Not installed yet: run scripts\windows\setup.bat first.
  exit /b 1
)
"%ROOT%\env\python.exe" -m drone360.route %*
