@echo off
rem Copies the installed pipeline to another place (USB drive / another computer) without results, caches or git data.
rem Usage:  pack.bat E:\drone360
setlocal
set "ROOT=%~dp0..\.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
if "%~1"=="" (
  echo Usage: pack.bat ^<target folder^>    e.g.  pack.bat E:\drone360
  exit /b 1
)
if exist "%~1\env\python.exe" (
  echo Target already contains an installation: %~1
  echo Choose an empty or new folder.
  exit /b 1
)
robocopy "%ROOT%" "%~1" /E /NFL /NDL /NJH /NP /XD "%ROOT%\runs" "%ROOT%\.git" "%ROOT%\cache\pip" "%ROOT%\cache\downloads" "%ROOT%\cache\mamba" "%ROOT%\logs" __pycache__
if %ERRORLEVEL% GEQ 8 (
  echo COPY FAILED, robocopy code %ERRORLEVEL%
  exit /b 1
)
echo.
echo Done. On the target computer run:  scripts\windows\check.bat   inside %~1
endlocal
