@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -STA -File "%~dp0tools\env_check.ps1" -QuietIfReady
if errorlevel 1 (
    echo [提示] 运行环境尚未就绪，已取消校准。
    pause
    exit /b 1
)

call "%~dp0tools\.resolved_env.cmd"
echo ========================================================
echo   【脚本1：无尽挑战专用】画面布局校准（独立存于 endless 目录）
echo   说明：主世界与无尽画面不同，主世界请改用第 5 号脚本校准！
echo ========================================================
call "%~dp0tools\select_profile.bat"

"%PVZ2_PYTHON%" "%~dp0tools\calibrate.py" --profile "%PROFILE_NAME%" --scope endless --mode layout
echo.
pause
