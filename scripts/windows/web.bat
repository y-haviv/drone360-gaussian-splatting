@echo off
rem Builds the browser viewer for a finished run and opens it:  web.bat <run_name>   (http://localhost:8080)
setlocal
set "ROOT=%~dp0..\.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
set "PYTHONPATH=%ROOT%\src"
if "%~1"=="" (
  echo Usage: web.bat ^<run_name^>
  exit /b 1
)
"%ROOT%\env\python.exe" -m drone360.web_export %1
if errorlevel 1 exit /b 1
echo.
echo Viewer: http://localhost:8080   (close this window to stop)
start "" http://localhost:8080
"%ROOT%\env\python.exe" -m http.server 8080 --bind 127.0.0.1 --directory "%ROOT%\runs\%~1\web"
