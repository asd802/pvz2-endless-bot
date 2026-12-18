@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ========================================================
echo   PVZ2 无尽挂机脚本 - 运行环境检测与一键安装
echo ========================================================
echo 正在扫描 Python、依赖包、ADB 与模拟器环境，请稍候...

powershell -NoProfile -ExecutionPolicy Bypass -STA -File "%~dp0tools\env_check.ps1"
if errorlevel 1 (
    echo.
    echo [提示] 仍有必需环境未就绪，可随时再次双击本脚本完成安装。
) else (
    echo.
    echo [就绪] 所有必需运行环境已准备完毕！
)
echo.
pause
