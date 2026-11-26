@echo off
rem Checks that the GPU, PyTorch, gsplat, nerfstudio, COLMAP and ffmpeg all work (about 1 minute).
setlocal
set "ROOT=%~dp0..\.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
set "PYTHONPATH=%ROOT%\src"
cd /d "%ROOT%"
if not exist "%ROOT%\env\python.exe" (
  echo Not installed yet: run scripts\windows\setup.bat first.
  pause
  exit /b 1
)
"%ROOT%\env\python.exe" -m drone360.check_env
pause
