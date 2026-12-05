@echo off
rem Fast flight track, no 3D model: the 3D path and the 360 view at every point.
rem   track.bat <flight.OSV> [more parts] [--fps 1] [--close-height]
rem Output: runs\<name>\track\ (opens track_standalone.html when done)
setlocal
set "ROOT=%~dp0..\.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
set "PYTHONPATH=%ROOT%\src"
if not exist "%ROOT%\env\python.exe" (
  echo Not installed yet: run scripts\windows\setup.bat first.
  exit /b 1
)
"%ROOT%\env\python.exe" -m drone360.track --open %*
