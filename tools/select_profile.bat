@echo off
rem 公共设备配置名读取与持久化脚本：填写一次后自动记住，对全部脚本全局生效

set "PVZ2_PROFILE_FILE=%~dp0.current_profile.txt"
set "PVZ2_CFG_FILE=%~dp0..\config.yaml"
set "PROFILE_NAME="

rem 步骤 1：优先读取已记住的全局设备配置名（免去每次重复填写）
if not exist "%PVZ2_PROFILE_FILE%" goto :try_from_config
for /f "usebackq delims=" %%i in ("%PVZ2_PROFILE_FILE%") do (
    if not "%%i"=="" set "PROFILE_NAME=%%i"
)
if not "%PROFILE_NAME%"=="" goto :show_profile

:try_from_config
rem 步骤 2：若尚未生成记忆文件，且 config.yaml 已填有非默认 profile_name，则自动继承
if not exist "%PVZ2_CFG_FILE%" goto :ask_once
for /f "usebackq delims=" %%i in (`powershell -NoProfile -ExecutionPolicy Bypass -Command "$raw = Get-Content $env:PVZ2_CFG_FILE -Raw -Encoding UTF8; if ($raw -match '(?m)^\s*profile_name:\s*[\x22\x27]?([^\x22\x27#\r\n]+)[\x22\x27]?') { $v = $Matches[1].Trim(); if ($v -and $v -ne 'default_1280x720') { Write-Output $v } }"`) do set "PROFILE_NAME=%%i"
if not "%PROFILE_NAME%"=="" goto :persist_profile

:ask_once
rem 步骤 3：仅在首次未设置时询问一次，之后对全部脚本永久生效
echo.
echo [首次设置] 请输入默认设备配置名（填写一次后对全部脚本全局生效，无需每次重填）
set "PROFILE_NAME=mumu_720p"
set /p "PROFILE_NAME=设备配置名（如 小米pvz2无尽挂机，直接回车默认 mumu_720p）: "
if "%PROFILE_NAME%"=="" set "PROFILE_NAME=mumu_720p"

:persist_profile
rem 持久化到 tools\.current_profile.txt 并同步写回 config.yaml 的 profile_name
powershell -NoProfile -ExecutionPolicy Bypass -Command "$p = $env:PROFILE_NAME.Trim(); [System.IO.File]::WriteAllText($env:PVZ2_PROFILE_FILE, $p, [System.Text.UTF8Encoding]::new($false)); if ([System.IO.File]::Exists($env:PVZ2_CFG_FILE)) { $raw = Get-Content $env:PVZ2_CFG_FILE -Raw -Encoding UTF8; if ($raw -match '(?m)^(\s*profile_name:\s*)') { $updated = $raw -replace '(?m)^(\s*profile_name:\s*)[^\r\n]*', ('$1\"' + $p + '\"'); [System.IO.File]::WriteAllText($env:PVZ2_CFG_FILE, $updated, [System.Text.UTF8Encoding]::new($false)); } }" >nul 2>&1

:show_profile
echo [全局设备配置] %PROFILE_NAME%（已全局生效；如需更换设备，删掉 tools\.current_profile.txt 再双击任意脚本即可重选）
