@echo off
rem Launch radiometry diagnostic with proper Python environment
setlocal

set "ROOT=%~dp0"
set "DIAGNOSTIC_SCRIPT=%ROOT%irdrone_wizard\radiometry_diagnostic.py"

if not exist "%DIAGNOSTIC_SCRIPT%" (
    echo ERROR: radiometry_diagnostic.py not found at "%DIAGNOSTIC_SCRIPT%"
    pause
    exit /b 1
)

call "%ROOT%bat_helpers\find_python.bat"
if errorlevel 1 (
    pause
    exit /b 1
)

echo Running diagnostic...
echo Mission: %1
echo Image number: %2
echo.

pushd "%ROOT%"
"%PYTHON%" "%DIAGNOSTIC_SCRIPT%" %1 %2
set "APP_EXIT_CODE=%ERRORLEVEL%"
popd

if not "%APP_EXIT_CODE%"=="0" (
    echo Diagnostic exited with code %APP_EXIT_CODE%.
)

pause
exit /b %APP_EXIT_CODE%
