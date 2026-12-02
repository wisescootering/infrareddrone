@echo off
rem Test DNG loading with detailed debug output
rem Uses the same Python environment as irdrone_wizard.bat

setlocal

set "ROOT=%~dp0"
set "TEST_SCRIPT=%ROOT%test_dng_loading_debug.py"

if not exist "%TEST_SCRIPT%" (
    echo ERROR: test_dng_loading_debug.py not found at "%TEST_SCRIPT%".
    pause
    exit /b 1
)

call "%ROOT%bat_helpers\find_python.bat"
if errorlevel 1 (
    echo ERROR: Could not find Python environment
    pause
    exit /b 1
)

echo.
echo ============================================================
echo DNG Loading Debug Test
echo ============================================================
echo Using Python: %PYTHON%
echo Script: %TEST_SCRIPT%
echo.
echo Running test with DEBUG logging enabled...
echo ============================================================
echo.

pushd "%ROOT%"
"%PYTHON%" "%TEST_SCRIPT%" %*
set "EXIT_CODE=%ERRORLEVEL%"
popd

echo.
echo ============================================================
if "%EXIT_CODE%"=="0" (
    echo ✓ Test completed successfully
) else (
    echo ✗ Test failed with exit code %EXIT_CODE%
)
echo ============================================================
echo.
pause

exit /b %EXIT_CODE%
