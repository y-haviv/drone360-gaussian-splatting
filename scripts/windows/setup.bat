@echo off
rem drone360 setup: installs everything INSIDE this repository folder (env\, tools\, cache\; all git-ignored).
rem Safe to run again: it continues where it stopped. Nothing system-wide is changed.
setlocal
set "ROOT=%~dp0..\.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
cd /d "%ROOT%"
set "PYTHONPATH=%ROOT%\src"
if not exist "%ROOT%\logs" mkdir "%ROOT%\logs"
set "LOG=%ROOT%\logs\setup.log"
set "MAMBA_ROOT_PREFIX=%ROOT%\cache\mamba"
set "PYTHONNOUSERSITE=1"
echo.
echo ===== drone360 setup  (everything stays inside %ROOT%)
echo [%date% %time%] setup.bat start >> "%LOG%"

where nvidia-smi >nul 2>&1
if errorlevel 1 (
  echo [FAIL] nvidia-smi not found: this computer has no NVIDIA driver installed.
  goto fail
)
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

if exist "%ROOT%\env\python.exe" goto have_env
if exist "%ROOT%\bin\micromamba.exe" goto have_mamba
echo.
echo == Downloading micromamba (portable environment tool, ~15 MB)
if not exist "%ROOT%\bin" mkdir "%ROOT%\bin"
curl.exe -L --fail --retry 3 -o "%ROOT%\bin\micromamba.exe" "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-win-64"
if errorlevel 1 goto fail
:have_mamba
echo.
echo == Creating the Python environment in env\  (Python 3.10, conda-forge)
"%ROOT%\bin\micromamba.exe" create -y --no-rc -p "%ROOT%\env" -c conda-forge --override-channels python=3.10 pip >> "%LOG%" 2>&1
if errorlevel 1 goto fail
:have_env
"%ROOT%\env\python.exe" -m drone360.install
if errorlevel 1 goto fail
echo.
echo ===== Setup finished.
pause
exit /b 0
:fail
echo.
echo ===== SETUP FAILED - details in logs\setup.log
echo Running setup.bat again continues where it stopped.
pause
exit /b 1
