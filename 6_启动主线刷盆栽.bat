@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -STA -File "%~dp0tools\env_check.ps1" -QuietIfReady
if errorlevel 1 (
    echo [提示] 运行环境尚未就绪，请先完成环境安装。
    pause
    exit /b 1
)

call "%~dp0tools\.resolved_env.cmd"
echo ========================================================
echo   【脚本2：主世界刷盆栽专用】循环刷【本周盆栽】（默认上限 15，可自定义上限与目标）
echo ========================================================
call "%~dp0tools\select_profile.bat"

echo.
echo 正在启动主世界困难关循环刷盆栽脚本（设备=%PROFILE_NAME%，独立配置目录 main_world）...
"%PVZ2_PYTHON%" "%~dp0zen_farm.py" --profile "%PROFILE_NAME%"
echo.
pause
