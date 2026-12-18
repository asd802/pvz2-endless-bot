@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -STA -File "%~dp0tools\env_check.ps1" -QuietIfReady
if errorlevel 1 (
    echo [ERROR] Environment not ready. Please run 0_env_check first.
    pause
    exit /b 1
)

call "%~dp0tools\.resolved_env.cmd"
call "%~dp0tools\select_profile.bat"

"%PVZ2_PYTHON%" "%~dp0endless_gui.py" --profile "%PROFILE_NAME%"
if errorlevel 1 (
    echo.
    echo [ERROR] Endless Control Center exited with error code %errorlevel%.
    pause
)
