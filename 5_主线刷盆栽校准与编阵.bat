@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -STA -File "%~dp0tools\env_check.ps1" -QuietIfReady
if errorlevel 1 (
    echo [提示] 运行环境尚未就绪，已取消配置。
    pause
    exit /b 1
)

call "%~dp0tools\.resolved_env.cmd"
echo ========================================================
echo   【脚本2：主世界刷盆栽专用】独立校准、编阵与截模板向导
echo   说明：全部独立存于 profiles\配置名\main_world\，与无尽彻底隔离！
echo ========================================================
call "%~dp0tools\select_profile.bat"

echo.
echo 请按顺序完成下面 3 步（每步均为纯中文弹窗引导）：
echo   [1] 校准主世界专属 5x9 草坪网格、左侧卡槽与能量豆槽（带当场对齐预览）
echo   [2] 配置主世界目标关卡点位（大地图 + 困难/开始/选牌确认）与 5x9 种植阵容
echo   [3] 截取主世界专用模板（继续、大地图标志、选牌标志、失败重开等；盆栽进度默认走 OCR 支持自定义上限）
set "CHOICE=1"
set /p "CHOICE=请输入序号（1 / 2 / 3，默认 1）: "

if "%CHOICE%"=="2" (
    "%PVZ2_PYTHON%" "%~dp0zen_farm.py" --profile "%PROFILE_NAME%" --setup-plan
) else if "%CHOICE%"=="3" (
    "%PVZ2_PYTHON%" "%~dp0zen_farm.py" --profile "%PROFILE_NAME%" --setup-templates
) else (
    "%PVZ2_PYTHON%" "%~dp0zen_farm.py" --profile "%PROFILE_NAME%" --setup-layout
)
echo.
pause
