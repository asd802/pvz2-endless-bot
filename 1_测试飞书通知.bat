@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -STA -File "%~dp0tools\env_check.ps1" -QuietIfReady
if errorlevel 1 (
    echo [提示] 运行环境尚未就绪，已取消飞书测试。
    pause
    exit /b 1
)

call "%~dp0tools\.resolved_env.cmd"
echo 正在发送飞书纯文本测试消息...
"%PVZ2_PYTHON%" "%~dp0main.py" --test-feishu
echo.
pause
