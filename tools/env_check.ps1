<#
.SYNOPSIS
    植物大战僵尸2 无尽挂机脚本 - Windows 运行环境检测与弹窗自动安装工具。
.DESCRIPTION
    检测当前电脑的运行环境（Python 3.9+、Python 依赖包、ADB 工具、config.yaml、可选模拟器）。
    如检测到缺失项（或未指定 -QuietIfReady），弹出可视化勾选窗口告知缺失清单，
    用户确认勾选要安装的项目后自动完成下载安装并复检。
#>

param(
    # 开启后若所有必需环境已就绪则不弹窗，静默写出解析结果并返回退出码 0
    [switch]$QuietIfReady
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# 项目根目录与常用文件路径
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RequirementsFile = Join-Path $ProjectRoot "requirements.txt"
$ConfigExampleFile = Join-Path $ProjectRoot "config.example.yaml"
$ConfigFile = Join-Path $ProjectRoot "config.yaml"
$ResolvedEnvCmd = Join-Path $PSScriptRoot ".resolved_env.cmd"
$InstallRootRecordFile = Join-Path $PSScriptRoot ".install_root.txt"
$LocalAdbDir = Join-Path $PSScriptRoot "platform-tools"
$LocalAdbExe = Join-Path $LocalAdbDir "adb.exe"

# 启用 TLS 1.2，兼容旧版 Windows PowerShell 下载安装包；关闭控制台进度条避免下载变慢
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$ProgressPreference = "SilentlyContinue"

function Normalize-InstallRoot {
    <# 规范化用户输入的目录路径；兼容根目录如 D:\ 与普通子目录如 D:\pvz2-env。 #>
    param([string]$RawDir)
    if ([string]::IsNullOrWhiteSpace($RawDir)) { return "" }
    $s = $RawDir.Trim()
    if ($s -match '^[A-Za-z]:[\\/]*$') {
        return ($s.Substring(0, 2).ToUpper() + "\")
    }
    return $s.TrimEnd('\', '/')
}

function Get-SavedCustomInstallRoot {
    <# 读取上次用户保存的自定义安装根目录（若未设置则返回空字符串）。 #>
    if ([System.IO.File]::Exists($InstallRootRecordFile)) {
        try {
            $val = (Get-Content $InstallRootRecordFile -Raw -Encoding UTF8 -ErrorAction SilentlyContinue)
            if ($val) { return (Normalize-InstallRoot -RawDir $val) }
        } catch {
            return ""
        }
    }
    return ""
}

function Save-CustomInstallRoot {
    <# 持久化记录用户指定的自定义安装根目录，方便下次检测和启动自动识别。 #>
    param([string]$RootDir)
    $clean = Normalize-InstallRoot -RawDir $RootDir
    if ($clean) {
        [System.IO.File]::WriteAllText($InstallRootRecordFile, $clean, (New-Object System.Text.UTF8Encoding($false)))
    } elseif ([System.IO.File]::Exists($InstallRootRecordFile)) {
        Remove-Item $InstallRootRecordFile -Force -ErrorAction SilentlyContinue
    }
}

function Get-ReadyLocalDrives {
    <# 返回当前电脑实际存在且已就绪的本地磁盘根目录列表（如 C:\, D:\），避免扫描不存在的盘符报错。 #>
    try {
        return @(
            [System.IO.DriveInfo]::GetDrives() |
                Where-Object { $_.IsReady -and $_.DriveType -eq [System.IO.DriveType]::Fixed } |
                ForEach-Object { $_.Name }
        )
    } catch {
        return @("C:\")
    }
}

function Refresh-SessionPath {
    <# 刷新当前会话的 PATH 环境变量，使刚安装完成的 Python/工具立刻生效。 #>
    $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $combined = @($machinePath, $userPath) | Where-Object { $_ }
    $env:Path = ($combined -join ";")
}

function Find-Python39Plus {
    <# 查找本机可用的 Python 3.9+ 可执行文件，自动跳过 WindowsApps 应用商店占位桩。 #>
    $candidates = New-Object System.Collections.Generic.List[string]

    # 步骤 1：从当前 PATH 查找 python / python3
    foreach ($cmdName in @("python", "python3")) {
        $cmds = Get-Command $cmdName -All -ErrorAction SilentlyContinue
        foreach ($c in $cmds) {
            if ($c.Source -and ($c.Source -notlike "*WindowsApps*") -and (Test-Path $c.Source)) {
                $candidates.Add($c.Source)
            }
        }
    }

    # 步骤 2：扫描自定义安装目录、用户目录与本地存在盘符下的 Python 安装目录
    $searchPatterns = New-Object System.Collections.Generic.List[string]
    $savedRoot = Get-SavedCustomInstallRoot
    if ($savedRoot -and [System.IO.Directory]::Exists($savedRoot)) {
        $searchPatterns.Add([System.IO.Path]::Combine($savedRoot, "Python3*\python.exe"))
        $searchPatterns.Add([System.IO.Path]::Combine($savedRoot, "python.exe"))
    }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $searchPatterns.Add([System.IO.Path]::Combine($env:LOCALAPPDATA, "Programs\Python\Python3*\python.exe"))
    }
    foreach ($rootDrive in (Get-ReadyLocalDrives)) {
        $searchPatterns.Add([System.IO.Path]::Combine($rootDrive, "Python3*\python.exe"))
        $searchPatterns.Add([System.IO.Path]::Combine($rootDrive, "Program Files\Python3*\python.exe"))
    }
    foreach ($pat in $searchPatterns) {
        try {
            $hits = Get-Item $pat -ErrorAction SilentlyContinue
            foreach ($h in $hits) {
                if ($null -ne $h -and $h.FullName) {
                    $candidates.Add($h.FullName)
                }
            }
        } catch {
            continue
        }
    }

    # 步骤 3：逐一校验版本号 >= 3.9，优先返回版本号最高的一份
    $unique = @($candidates | Select-Object -Unique)
    $best = $null
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        foreach ($py in $unique) {
            try {
                $verText = & $py -c "import sys; print('{}.{}.{}'.format(sys.version_info[0], sys.version_info[1], sys.version_info[2]))" 2>$null
                if ($LASTEXITCODE -eq 0 -and $verText -match '^(\d+)\.(\d+)\.(\d+)$') {
                    $maj = [int]$Matches[1]
                    $min = [int]$Matches[2]
                    $vObj = [version]$verText.Trim()
                    if ($maj -eq 3 -and $min -ge 9) {
                        if ($null -eq $best -or $vObj -gt $best.Version) {
                            $best = [PSCustomObject]@{
                                Path    = $py
                                Version = $vObj
                                Text    = "Python $($verText.Trim())"
                            }
                        }
                    }
                }
            } catch {
                continue
            }
        }
    } finally {
        $ErrorActionPreference = $prevEap
    }
    return $best
}

function Test-PythonPackages {
    <# 使用 importlib.util.find_spec 轻量检测所需依赖是否齐全，避免加载 OpenBLAS/ONNX 触发内存分配错误。 #>
    param([string]$PythonExe)

    $required = @(
        @{ Import = "cv2";                   Pkg = "opencv-python" },
        @{ Import = "numpy";                 Pkg = "numpy" },
        @{ Import = "yaml";                  Pkg = "PyYAML" },
        @{ Import = "requests";              Pkg = "requests" },
        @{ Import = "rapidocr_onnxruntime";  Pkg = "rapidocr-onnxruntime" }
    )
    if (-not $PythonExe -or -not [System.IO.File]::Exists($PythonExe)) {
        return ($required | ForEach-Object { $_.Pkg })
    }

    # 一次性用 find_spec 检查全部包，不真正导入 C++ 扩展库，既快 10 倍又绝不触发 OpenBLAS 内存不足
    $code = "import importlib.util; mods=[('cv2','opencv-python'),('numpy','numpy'),('yaml','PyYAML'),('requests','requests'),('rapidocr_onnxruntime','rapidocr-onnxruntime')]; print('\n'.join(pkg for mod,pkg in mods if importlib.util.find_spec(mod) is None))"
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $outLines = & $PythonExe -c $code 2>$null
        if ($LASTEXITCODE -ne 0) {
            return ($required | ForEach-Object { $_.Pkg })
        }
        $missing = @($outLines | ForEach-Object { "$_".Trim() } | Where-Object { $_ })
        return $missing
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Find-EmulatorAndAdb {
    <# 扫描本机注册表与常见盘符，识别已安装的 MuMu/雷电模拟器与可用 adb.exe 路径。 #>
    $emulatorFound = $null
    $adbCandidates = New-Object System.Collections.Generic.List[string]

    # 优先检查 config.yaml 中显式配置的 adb_path
    if ([System.IO.File]::Exists($ConfigFile)) {
        $cfgText = Get-Content $ConfigFile -Raw -Encoding UTF8 -ErrorAction SilentlyContinue
        if ($cfgText -match '(?m)^\s*adb_path:\s*["'']?([^"'':#\r\n]+:[^"''#\r\n]+|[^"''#\r\n]+)["'']?') {
            $cfgAdb = $Matches[1].Trim()
            if ($cfgAdb -and $cfgAdb -ne "adb" -and [System.IO.File]::Exists($cfgAdb)) {
                $adbCandidates.Add($cfgAdb)
            }
        }
    }

    # 检查自定义安装目录下的 platform-tools\adb.exe
    $savedRoot = Get-SavedCustomInstallRoot
    if ($savedRoot) {
        $customAdb = [System.IO.Path]::Combine($savedRoot, "platform-tools\adb.exe")
        if ([System.IO.File]::Exists($customAdb)) {
            $adbCandidates.Add($customAdb)
        }
    }

    # 检查项目内置 tools\platform-tools\adb.exe
    if ([System.IO.File]::Exists($LocalAdbExe)) {
        $adbCandidates.Add($LocalAdbExe)
    }

    # 检查系统 PATH 中的 adb
    $adbCmd = Get-Command adb -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($adbCmd -and $adbCmd.Source -and [System.IO.File]::Exists($adbCmd.Source)) {
        $adbCandidates.Add($adbCmd.Source)
    }

    # 检查默认 Android SDK 路径
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $sdkAdb = [System.IO.Path]::Combine($env:LOCALAPPDATA, "Android\Sdk\platform-tools\adb.exe")
        if ([System.IO.File]::Exists($sdkAdb)) {
            $adbCandidates.Add($sdkAdb)
        }
    }

    # 扫描注册表查找 MuMu 12 / 雷电等模拟器安装目录
    $regPaths = @(
        "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*",
        "HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*",
        "HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*"
    )
    foreach ($rp in $regPaths) {
        $apps = Get-ItemProperty $rp -ErrorAction SilentlyContinue
        foreach ($app in $apps) {
            if ($null -eq $app) { continue }
            $dnProp = $app.PSObject.Properties["DisplayName"]
            $locProp = $app.PSObject.Properties["InstallLocation"]
            $dn = if ($dnProp -and $dnProp.Value) { "$($dnProp.Value)" } else { "" }
            $loc = if ($locProp -and $locProp.Value) { "$($locProp.Value)" } else { "" }
            if ($dn -match 'MuMu|LDPlayer|雷电') {
                if (-not $emulatorFound) {
                    $emulatorFound = [PSCustomObject]@{
                        Name = $dn.Trim()
                        Path = $loc.Trim()
                    }
                }
                if ($loc -and [System.IO.Directory]::Exists($loc)) {
                    foreach ($rel in @("shell\adb.exe", "nx_main\adb.exe", "adb.exe")) {
                        $p = [System.IO.Path]::Combine($loc, $rel)
                        if ([System.IO.File]::Exists($p)) { $adbCandidates.Add($p) }
                    }
                }
            }
        }
    }

    # 兜底扫描本机实际存在的盘符下的常见模拟器目录（避免对不存在盘符调用 Join-Path 报 DriveNotFoundException）
    $commonRelAdb = @(
        "Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
        "Program Files\Netease\MuMuPlayer-12.0\nx_main\adb.exe",
        "Program Files\Netease\MuMuPlayerGlobal-12.0\shell\adb.exe",
        "Program Files\Netease\MuMu\emulator\nemu\vmonitor\bin\adb_server.exe",
        "MuMuPlayer-12.0\shell\adb.exe",
        "MuMuPlayer-12.0\nx_main\adb.exe",
        "LDPlayer\LDPlayer9\adb.exe",
        "leidian\LDPlayer9\adb.exe",
        "Program Files\LDPlayer\LDPlayer9\adb.exe"
    )
    foreach ($rootDrive in (Get-ReadyLocalDrives)) {
        foreach ($rel in $commonRelAdb) {
            $full = [System.IO.Path]::Combine($rootDrive, $rel)
            if ([System.IO.File]::Exists($full)) {
                $adbCandidates.Add($full)
                if (-not $emulatorFound) {
                    $emuName = if ($rel -match 'MuMu') { "网易 MuMu 模拟器" } else { "雷电模拟器" }
                    $emulatorFound = [PSCustomObject]@{
                        Name = $emuName
                        Path = (Split-Path (Split-Path $full -Parent) -Parent)
                    }
                }
            }
        }
    }

    $adbHit = ($adbCandidates | Select-Object -Unique | Select-Object -First 1)
    return [PSCustomObject]@{
        AdbPath  = $adbHit
        Emulator = $emulatorFound
    }
}

function Sync-ConfigAdbPath {
    <# 当检测到非 PATH 中的可用 adb.exe 且 config.yaml 仍为默认 "adb" 时，自动回写路径。 #>
    param([string]$AdbPath)
    if (-not $AdbPath -or -not (Test-Path $AdbPath) -or -not (Test-Path $ConfigFile)) {
        return
    }
    $inPath = Get-Command adb -ErrorAction SilentlyContinue
    if ($inPath) {
        return
    }
    $raw = Get-Content $ConfigFile -Raw -Encoding UTF8
    $escaped = $AdbPath.Replace("\", "/")
    if ($raw -match '(?m)^(\s*adb_path:\s*)"adb"[ \t]*\r?$') {
        $updated = $raw -replace '(?m)^(\s*adb_path:\s*)"adb"[ \t]*\r?$', "`$1`"$escaped`""
        [System.IO.File]::WriteAllText($ConfigFile, $updated, (New-Object System.Text.UTF8Encoding($false)))
    }
}

function Write-ResolvedEnvFile {
    <# 将探测到的 Python/ADB 路径及 OpenBLAS 单线程省内存变量写入 tools\.resolved_env.cmd。 #>
    param([string]$PythonExe, [string]$AdbExe)
    $lines = @(
        "@echo off",
        "set `"PVZ2_PYTHON=$PythonExe`"",
        "set `"PVZ2_ADB=$AdbExe`"",
        "set `"OPENBLAS_NUM_THREADS=1`"",
        "set `"OMP_NUM_THREADS=1`"",
        "set `"MKL_NUM_THREADS=1`""
    )
    [System.IO.File]::WriteAllText($ResolvedEnvCmd, ($lines -join "`r`n") + "`r`n", (New-Object System.Text.UTF8Encoding($false)))
}

function Get-EnvironmentStatus {
    <# 执行一轮完整环境体检，返回各检查项状态对象。 #>
    Refresh-SessionPath
    $pyInfo = Find-Python39Plus
    $pyExe = if ($pyInfo) { $pyInfo.Path } else { "" }
    $missingPkgs = @(Test-PythonPackages -PythonExe $pyExe)
    $emuAdb = Find-EmulatorAndAdb
    $hasConfig = Test-Path $ConfigFile
    $hasWebhook = $false
    if ($hasConfig) {
        $cfgRaw = Get-Content $ConfigFile -Raw -Encoding UTF8 -ErrorAction SilentlyContinue
        if ($cfgRaw -match '(?m)^\s*webhook_url:\s*["'']?(https?://[^"''\s#]+)["'']?') {
            $hasWebhook = $true
        }
    }

    $requiredReady = ($null -ne $pyInfo) -and ($missingPkgs.Count -eq 0) -and (-not [string]::IsNullOrWhiteSpace($emuAdb.AdbPath)) -and $hasConfig

    return [PSCustomObject]@{
        Python        = $pyInfo
        PythonExe     = $pyExe
        MissingPkgs   = $missingPkgs
        AdbPath       = $emuAdb.AdbPath
        Emulator      = $emuAdb.Emulator
        HasConfig     = $hasConfig
        HasWebhook    = $hasWebhook
        RequiredReady = $requiredReady
    }
}

# 步骤 1：先执行一次快速检测；若调用方指定 -QuietIfReady 且所有必需项就绪，直接静默放行
$initialStatus = Get-EnvironmentStatus
if ($initialStatus.RequiredReady) {
    Sync-ConfigAdbPath -AdbPath $initialStatus.AdbPath
    Write-ResolvedEnvFile -PythonExe $initialStatus.PythonExe -AdbExe $initialStatus.AdbPath
    if ($QuietIfReady) {
        exit 0
    }
}

# 步骤 2：加载 Windows Forms 弹出可视化环境检测与自动安装窗口
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$form = New-Object System.Windows.Forms.Form
$form.Text = "PVZ2 无尽挂机脚本 - 运行环境检测与一键安装"
$form.Size = New-Object System.Drawing.Size(720, 645)
$form.StartPosition = "CenterScreen"
$form.FormBorderStyle = "FixedDialog"
$form.MaximizeBox = $false
$form.Font = New-Object System.Drawing.Font("Microsoft YaHei UI", 9.5)

$lblHeader = New-Object System.Windows.Forms.Label
$lblHeader.Location = New-Object System.Drawing.Point(20, 14)
$lblHeader.Size = New-Object System.Drawing.Size(665, 42)
$form.Controls.Add($lblHeader)

# 定义 5 项环境检查 UI 控件引用
$itemsPanel = New-Object System.Windows.Forms.Panel
$itemsPanel.Location = New-Object System.Drawing.Point(20, 62)
$itemsPanel.Size = New-Object System.Drawing.Size(665, 242)
$itemsPanel.BorderStyle = "FixedSingle"
$form.Controls.Add($itemsPanel)

$rowDefs = @(
    @{ Key = "python";   Title = "1. Python 3.9+ 运行环境（必需）" },
    @{ Key = "deps";     Title = "2. Python 依赖包：opencv / numpy / PyYAML / requests / rapidocr（必需）" },
    @{ Key = "adb";      Title = "3. ADB 调试工具（自动复用 MuMu/雷电，否则下载官方工具，必需）" },
    @{ Key = "config";   Title = "4. 全局配置文件 config.yaml（必需）" },
    @{ Key = "emulator"; Title = "5. 网易 MuMu 模拟器 12（可选：模拟器方案推荐，小米真机可不装）" }
)

$rowControls = @{}
for ($i = 0; $i -lt $rowDefs.Count; $i++) {
    $def = $rowDefs[$i]
    $y = 10 + $i * 46

    $chk = New-Object System.Windows.Forms.CheckBox
    $chk.Location = New-Object System.Drawing.Point(12, $y)
    $chk.Size = New-Object System.Drawing.Size(470, 22)
    $chk.Text = $def.Title
    $itemsPanel.Controls.Add($chk)

    $lblBadge = New-Object System.Windows.Forms.Label
    $lblBadge.Location = New-Object System.Drawing.Point(490, $y)
    $lblBadge.Size = New-Object System.Drawing.Size(160, 22)
    $lblBadge.TextAlign = "MiddleRight"
    $lblBadge.Font = New-Object System.Drawing.Font("Microsoft YaHei UI", 9, [System.Drawing.FontStyle]::Bold)
    $itemsPanel.Controls.Add($lblBadge)

    $detailY = $y + 22
    $lblDetail = New-Object System.Windows.Forms.Label
    $lblDetail.Location = New-Object System.Drawing.Point(32, $detailY)
    $lblDetail.Size = New-Object System.Drawing.Size(618, 18)
    $lblDetail.ForeColor = [System.Drawing.Color]::DimGray
    $lblDetail.Font = New-Object System.Drawing.Font("Microsoft YaHei UI", 8.5)
    $itemsPanel.Controls.Add($lblDetail)

    $rowControls[$def.Key] = @{
        Check  = $chk
        Badge  = $lblBadge
        Detail = $lblDetail
    }
}

# 自定义安装目录选择区（可选，留空走默认位置；填写如 D:\pvz2-env 可将 Python/依赖/ADB 装到指定目录）
$lblInstallDir = New-Object System.Windows.Forms.Label
$lblInstallDir.Location = New-Object System.Drawing.Point(20, 314)
$lblInstallDir.Size = New-Object System.Drawing.Size(665, 20)
$lblInstallDir.Text = "指定安装目录（可选，留空按默认位置；如填 D:\pvz2-env 则 Python、依赖包和 ADB 均装入此目录）："
$form.Controls.Add($lblInstallDir)

$txtInstallDir = New-Object System.Windows.Forms.TextBox
$txtInstallDir.Location = New-Object System.Drawing.Point(20, 338)
$txtInstallDir.Size = New-Object System.Drawing.Size(558, 26)
$txtInstallDir.Text = (Get-SavedCustomInstallRoot)
$form.Controls.Add($txtInstallDir)

$btnBrowseDir = New-Object System.Windows.Forms.Button
$btnBrowseDir.Location = New-Object System.Drawing.Point(588, 337)
$btnBrowseDir.Size = New-Object System.Drawing.Size(97, 28)
$btnBrowseDir.Text = "浏览目录..."
$form.Controls.Add($btnBrowseDir)

# 实时安装日志输出框
$lblLog = New-Object System.Windows.Forms.Label
$lblLog.Location = New-Object System.Drawing.Point(20, 374)
$lblLog.Size = New-Object System.Drawing.Size(260, 20)
$lblLog.Text = "检测与安装日志："
$form.Controls.Add($lblLog)

$txtLog = New-Object System.Windows.Forms.TextBox
$txtLog.Location = New-Object System.Drawing.Point(20, 396)
$txtLog.Size = New-Object System.Drawing.Size(665, 148)
$txtLog.Multiline = $true
$txtLog.ReadOnly = $true
$txtLog.ScrollBars = "Vertical"
$txtLog.BackColor = [System.Drawing.Color]::FromArgb(248, 249, 250)
$form.Controls.Add($txtLog)

# 底部操作按钮
$btnInstall = New-Object System.Windows.Forms.Button
$btnInstall.Location = New-Object System.Drawing.Point(20, 558)
$btnInstall.Size = New-Object System.Drawing.Size(180, 36)
$btnInstall.Text = "确认并自动安装所选项"
$btnInstall.BackColor = [System.Drawing.Color]::FromArgb(0, 120, 215)
$btnInstall.ForeColor = [System.Drawing.Color]::White
$btnInstall.FlatStyle = "Flat"
$form.Controls.Add($btnInstall)

$btnRecheck = New-Object System.Windows.Forms.Button
$btnRecheck.Location = New-Object System.Drawing.Point(214, 558)
$btnRecheck.Size = New-Object System.Drawing.Size(110, 36)
$btnRecheck.Text = "重新检测"
$form.Controls.Add($btnRecheck)

$btnOpenCfg = New-Object System.Windows.Forms.Button
$btnOpenCfg.Location = New-Object System.Drawing.Point(338, 558)
$btnOpenCfg.Size = New-Object System.Drawing.Size(160, 36)
$btnOpenCfg.Text = "打开 config.yaml"
$form.Controls.Add($btnOpenCfg)

$btnClose = New-Object System.Windows.Forms.Button
$btnClose.Location = New-Object System.Drawing.Point(555, 558)
$btnClose.Size = New-Object System.Drawing.Size(130, 36)
$btnClose.Text = "完成 / 关闭"
$form.Controls.Add($btnClose)

$script:LatestStatus = $initialStatus

function Append-UiLog {
    <# 向弹窗日志框追加一行带时间戳的中文日志并刷新界面防止假死。 #>
    param([string]$Message)
    $ts = (Get-Date).ToString("HH:mm:ss")
    $txtLog.AppendText("[$ts] $Message`r`n")
    $txtLog.SelectionStart = $txtLog.Text.Length
    $txtLog.ScrollToCaret()
    [System.Windows.Forms.Application]::DoEvents()
}

function Render-StatusToUi {
    <# 将最新环境体检结果同步渲染到各个勾选框、状态徽章与详情标签。 #>
    param($st)
    $script:LatestStatus = $st

    $missingRequiredCount = 0

    # 1. Python
    $cPy = $rowControls["python"]
    if ($st.Python) {
        $cPy.Badge.Text = "[已就绪]"
        $cPy.Badge.ForeColor = [System.Drawing.Color]::ForestGreen
        $cPy.Detail.Text = "$($st.Python.Text)  |  $($st.Python.Path)"
        $cPy.Check.Checked = $false
        $cPy.Check.Enabled = $false
    } else {
        $missingRequiredCount++
        $cPy.Badge.Text = "[缺失 - 必需]"
        $cPy.Badge.ForeColor = [System.Drawing.Color]::Crimson
        $cPy.Detail.Text = "未检测到 Python 3.9+（勾选后将自动通过 winget 或官网静默安装 Python 3.11）"
        $cPy.Check.Checked = $true
        $cPy.Check.Enabled = $true
    }

    # 2. Python 依赖包
    $cDeps = $rowControls["deps"]
    if ($st.Python -and $st.MissingPkgs.Count -eq 0) {
        $cDeps.Badge.Text = "[已就绪]"
        $cDeps.Badge.ForeColor = [System.Drawing.Color]::ForestGreen
        $cDeps.Detail.Text = "opencv-python / numpy / PyYAML / requests / rapidocr-onnxruntime 均已安装"
        $cDeps.Check.Checked = $false
        $cDeps.Check.Enabled = $false
    } else {
        $missingRequiredCount++
        $cDeps.Badge.Text = "[缺失 - 必需]"
        $cDeps.Badge.ForeColor = [System.Drawing.Color]::Crimson
        $missStr = ($st.MissingPkgs -join ", ")
        $cDeps.Detail.Text = "缺少依赖: $missStr（勾选后自动用清华镜像 pip 安装）"
        $cDeps.Check.Checked = $true
        $cDeps.Check.Enabled = $true
    }

    # 3. ADB 工具
    $cAdb = $rowControls["adb"]
    if ($st.AdbPath) {
        $cAdb.Badge.Text = "[已就绪]"
        $cAdb.Badge.ForeColor = [System.Drawing.Color]::ForestGreen
        $cAdb.Detail.Text = "自动识别可用路径: $($st.AdbPath)"
        $cAdb.Check.Checked = $false
        $cAdb.Check.Enabled = $false
    } else {
        $missingRequiredCount++
        $cAdb.Badge.Text = "[缺失 - 必需]"
        $cAdb.Badge.ForeColor = [System.Drawing.Color]::Crimson
        $cAdb.Detail.Text = "未找到 ADB（勾选后自动下载官方 Platform-Tools 到 tools\platform-tools\）"
        $cAdb.Check.Checked = $true
        $cAdb.Check.Enabled = $true
    }

    # 4. config.yaml
    $cCfg = $rowControls["config"]
    if ($st.HasConfig) {
        $cCfg.Badge.Text = if ($st.HasWebhook) { "[已就绪]" } else { "[待填飞书]" }
        $cCfg.Badge.ForeColor = if ($st.HasWebhook) { [System.Drawing.Color]::ForestGreen } else { [System.Drawing.Color]::DarkOrange }
        $cCfg.Detail.Text = if ($st.HasWebhook) {
            "已存在 config.yaml 且已配置飞书 webhook_url"
        } else {
            "已存在 config.yaml，但飞书 webhook_url 为空（可点下方按钮打开填写）"
        }
        $cCfg.Check.Checked = $false
        $cCfg.Check.Enabled = $false
    } else {
        $missingRequiredCount++
        $cCfg.Badge.Text = "[缺失 - 必需]"
        $cCfg.Badge.ForeColor = [System.Drawing.Color]::Crimson
        $cCfg.Detail.Text = "未找到 config.yaml（勾选后自动从 config.example.yaml 生成）"
        $cCfg.Check.Checked = $true
        $cCfg.Check.Enabled = $true
    }

    # 5. 模拟器（可选）
    $cEmu = $rowControls["emulator"]
    if ($st.Emulator) {
        $cEmu.Badge.Text = "[已就绪]"
        $cEmu.Badge.ForeColor = [System.Drawing.Color]::ForestGreen
        $cEmu.Detail.Text = "已检测到 $($st.Emulator.Name) ($($st.Emulator.Path))"
        $cEmu.Check.Checked = $false
        $cEmu.Check.Enabled = $false
    } else {
        $cEmu.Badge.Text = "[未安装 - 可选]"
        $cEmu.Badge.ForeColor = [System.Drawing.Color]::DarkOrange
        $cEmu.Detail.Text = "未检测到 MuMu/雷电模拟器（勾选后将打开 MuMu 12 官网下载页；用真机可不勾）"
        $cEmu.Check.Checked = $false
        $cEmu.Check.Enabled = $true
    }

    if ($missingRequiredCount -eq 0) {
        $lblHeader.Text = "所有必需运行环境已准备就绪！你可以直接点击【完成 / 关闭】开始使用。"
        $lblHeader.ForeColor = [System.Drawing.Color]::ForestGreen
        $btnClose.Text = "继续 / 关闭"
        Sync-ConfigAdbPath -AdbPath $st.AdbPath
        Write-ResolvedEnvFile -PythonExe $st.PythonExe -AdbExe $st.AdbPath
    } else {
        $lblHeader.Text = "检测到 $missingRequiredCount 项必需环境未就绪！请确认勾选下方需要安装的项目，点击【确认并自动安装所选项】。"
        $lblHeader.ForeColor = [System.Drawing.Color]::Firebrick
        $btnClose.Text = "稍后手动处理"
    }

    $btnOpenCfg.Enabled = $st.HasConfig
    $anyInstallable = @($rowControls.Values | Where-Object { $_.Check.Enabled })
    $btnInstall.Enabled = ($anyInstallable.Count -gt 0)
}

function Invoke-ProcessResponsive {
    <# 启动外部进程并保持 WinForms 界面不卡死，确保在 PowerShell 5.1 下准确获取退出码。 #>
    param(
        [string]$FilePath,
        [string[]]$ArgumentList,
        [switch]$NoNewWindow
    )
    $params = @{
        FilePath     = $FilePath
        ArgumentList = $ArgumentList
        PassThru     = $true
    }
    if ($NoNewWindow) { $params["NoNewWindow"] = $true }
    $proc = Start-Process @params
    # 在 .NET Framework 4.x 中提前读取 Handle，防止进程快速退出后 ExitCode 为空
    $null = $proc.Handle
    while (-not $proc.HasExited) {
        Start-Sleep -Milliseconds 300
        [System.Windows.Forms.Application]::DoEvents()
    }
    $proc.WaitForExit()
    return $proc.ExitCode
}

function Install-PythonAuto {
    <# 自动安装 Python 3.11；若指定自定义目录则直接通过官方安装包精确安装到 <目录>\Python311。 #>
    param([string]$CustomRoot = "")

    $cleanRoot = Normalize-InstallRoot -RawDir $CustomRoot
    Append-UiLog "开始安装 Python 3.11..."

    # 未指定自定义目录时优先尝试 winget；指定自定义目录时跳过 winget，改用官方安装包精确指定 TargetDir
    if (-not $cleanRoot) {
        $winget = Get-Command winget -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($winget) {
            Append-UiLog "检测到 winget，正在执行 winget 安装 Python.Python.3.11（请耐心等待 1~3 分钟）..."
            $exitCode = Invoke-ProcessResponsive -FilePath $winget.Source -ArgumentList @(
                "install", "-e", "--id", "Python.Python.3.11",
                "--scope", "user", "--silent",
                "--accept-package-agreements", "--accept-source-agreements"
            ) -NoNewWindow
            Refresh-SessionPath
            if ($exitCode -eq 0 -and (Find-Python39Plus)) {
                Append-UiLog "Python 3.11 通过 winget 安装成功！"
                return $true
            }
            Append-UiLog "winget 安装未完成 (code=$exitCode)，切换为官方安装包直链下载..."
        }
    }

    $installerUrl = "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe"
    $tmpInstaller = [System.IO.Path]::Combine($env:TEMP, "python-3.11.9-amd64.exe")
    try {
        Append-UiLog "正在下载官方安装包: $installerUrl"
        Invoke-WebRequest -Uri $installerUrl -OutFile $tmpInstaller -UseBasicParsing

        $installArgs = New-Object System.Collections.Generic.List[string]
        $installArgs.Add("/passive")
        $installArgs.Add("InstallAllUsers=0")
        $installArgs.Add("PrependPath=1")
        $installArgs.Add("Include_pip=1")
        $installArgs.Add("Include_test=0")

        if ($cleanRoot) {
            $pyTargetDir = [System.IO.Path]::Combine($cleanRoot, "Python311").TrimEnd('\', '/')
            $installArgs.Add("TargetDir=`"$pyTargetDir`"")
            Append-UiLog "下载完成，正在安装到指定目录: $pyTargetDir ..."
        } else {
            Append-UiLog "下载完成，正在执行默认目录自动安装（已勾选自动加入 PATH 与 pip）..."
        }

        $exitCode2 = Invoke-ProcessResponsive -FilePath $tmpInstaller -ArgumentList ($installArgs.ToArray())
        Refresh-SessionPath
        if ($exitCode2 -eq 0 -and (Find-Python39Plus)) {
            Append-UiLog "Python 3.11.9 安装成功！"
            return $true
        }
        Append-UiLog "Python 安装退出码异常: $exitCode2，请尝试手动安装。"
        return $false
    } catch {
        Append-UiLog "Python 下载或安装失败: $($_.Exception.Message)"
        return $false
    } finally {
        if ([System.IO.File]::Exists($tmpInstaller)) { Remove-Item $tmpInstaller -Force -ErrorAction SilentlyContinue }
    }
}

function Install-PythonDepsAuto {
    <# 使用清华大学 PyPI 镜像优先安装 requirements.txt，失败回退默认源。 #>
    Refresh-SessionPath
    $pyInfo = Find-Python39Plus
    if (-not $pyInfo) {
        Append-UiLog "跳过依赖安装：未找到可用的 Python 3.9+。"
        return $false
    }
    $pyExe = $pyInfo.Path
    Append-UiLog "开始安装 Python 依赖包（优先使用清华镜像源）..."
    $exitCode = Invoke-ProcessResponsive -FilePath $pyExe -ArgumentList @(
        "-m", "pip", "install", "-r", "`"$RequirementsFile`"",
        "-i", "https://pypi.tuna.tsinghua.edu.cn/simple",
        "--trusted-host", "pypi.tuna.tsinghua.edu.cn"
    ) -NoNewWindow
    if ($exitCode -ne 0) {
        Append-UiLog "清华源安装返回 code=$exitCode，正在回退官方 PyPI 源重试..."
        $exitCode2 = Invoke-ProcessResponsive -FilePath $pyExe -ArgumentList @(
            "-m", "pip", "install", "-r", "`"$RequirementsFile`""
        ) -NoNewWindow
        if ($exitCode2 -ne 0) {
            Append-UiLog "Python 依赖安装失败，请检查网络连接后重试。"
            return $false
        }
    }
    Append-UiLog "Python 依赖包安装完成！"
    return $true
}

function Install-AdbAuto {
    <# 下载 Google 官方 Android Platform-Tools 并解压到指定目录或默认 tools\platform-tools\。 #>
    param([string]$CustomRoot = "")

    $cleanRoot = Normalize-InstallRoot -RawDir $CustomRoot
    $destParent = if ($cleanRoot) { $cleanRoot } else { $PSScriptRoot }
    $targetAdbDir = [System.IO.Path]::Combine($destParent, "platform-tools")
    $targetAdbExe = [System.IO.Path]::Combine($targetAdbDir, "adb.exe")

    $zipUrl = "https://dl.google.com/android/repository/platform-tools-latest-windows.zip"
    $tmpZip = [System.IO.Path]::Combine($env:TEMP, "platform-tools-latest-windows.zip")
    try {
        if (-not [System.IO.Directory]::Exists($destParent)) {
            [System.IO.Directory]::CreateDirectory($destParent) | Out-Null
        }
        Append-UiLog "正在下载官方 Android Platform-Tools (ADB)..."
        Invoke-WebRequest -Uri $zipUrl -OutFile $tmpZip -UseBasicParsing
        Append-UiLog "下载完成，正在解压至 $targetAdbDir ..."
        if ([System.IO.Directory]::Exists($targetAdbDir)) {
            Remove-Item $targetAdbDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        Expand-Archive -Path $tmpZip -DestinationPath $destParent -Force
        if ([System.IO.File]::Exists($targetAdbExe)) {
            Append-UiLog "ADB 工具安装成功: $targetAdbExe"
            Sync-ConfigAdbPath -AdbPath $targetAdbExe
            return $true
        }
        Append-UiLog "解压完成但未找到 adb.exe，请手动检查 $destParent。"
        return $false
    } catch {
        Append-UiLog "ADB 下载或解压失败: $($_.Exception.Message)"
        return $false
    } finally {
        if ([System.IO.File]::Exists($tmpZip)) { Remove-Item $tmpZip -Force -ErrorAction SilentlyContinue }
    }
}

function Install-ConfigAuto {
    <# 从 config.example.yaml 复制生成 config.yaml，并自动填入已识别的 ADB 路径。 #>
    if (-not (Test-Path $ConfigExampleFile)) {
        Append-UiLog "未找到模板文件 config.example.yaml，无法生成 config.yaml。"
        return $false
    }
    Copy-Item -Path $ConfigExampleFile -Destination $ConfigFile -Force
    $emuAdb = Find-EmulatorAndAdb
    if ($emuAdb.AdbPath) {
        Sync-ConfigAdbPath -AdbPath $emuAdb.AdbPath
    }
    Append-UiLog "已生成配置文件 config.yaml（别忘了点击【打开 config.yaml】填入你的飞书 webhook_url）。"
    return $true
}

# 绑定目录浏览按钮事件
$btnBrowseDir.Add_Click({
    $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
    $dlg.Description = "请选择 Python、依赖包与 ADB 的统一安装根目录（建议选 D 盘空闲目录）"
    $dlg.ShowNewFolderButton = $true
    $curVal = $txtInstallDir.Text.Trim()
    if ($curVal -and [System.IO.Directory]::Exists($curVal)) {
        $dlg.SelectedPath = $curVal
    }
    if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
        $txtInstallDir.Text = $dlg.SelectedPath
    }
})

# 绑定按钮点击事件
$btnInstall.Add_Click({
    $selectedKeys = @()
    foreach ($k in @("python", "deps", "adb", "config", "emulator")) {
        if ($rowControls[$k].Check.Enabled -and $rowControls[$k].Check.Checked) {
            $selectedKeys += $k
        }
    }
    if ($selectedKeys.Count -eq 0) {
        [System.Windows.Forms.MessageBox]::Show(
            "请先至少勾选一项需要安装的项目。",
            "提示",
            [System.Windows.Forms.MessageBoxButtons]::OK,
            [System.Windows.Forms.MessageBoxIcon]::Information
        ) | Out-Null
        return
    }

    # 校验用户填写的自定义安装目录所在盘符是否存在并可创建
    $customDir = Normalize-InstallRoot -RawDir $txtInstallDir.Text
    if ($customDir) {
        try {
            $driveRoot = [System.IO.Path]::GetPathRoot($customDir)
            if (-not $driveRoot -or -not [System.IO.Directory]::Exists($driveRoot)) {
                [System.Windows.Forms.MessageBox]::Show(
                    "指定的安装目录无效或所在盘符不存在：$customDir`r`n请重新填写或点击【浏览目录...】选择有效路径。",
                    "路径无效",
                    [System.Windows.Forms.MessageBoxButtons]::OK,
                    [System.Windows.Forms.MessageBoxIcon]::Warning
                ) | Out-Null
                return
            }
            if (-not [System.IO.Directory]::Exists($customDir)) {
                [System.IO.Directory]::CreateDirectory($customDir) | Out-Null
            }
            Save-CustomInstallRoot -RootDir $customDir
            Append-UiLog "已锁定自定义安装目录: $customDir"
        } catch {
            [System.Windows.Forms.MessageBox]::Show(
                "无法创建指定安装目录：$customDir`r`n原因：$($_.Exception.Message)",
                "路径创建失败",
                [System.Windows.Forms.MessageBoxButtons]::OK,
                [System.Windows.Forms.MessageBoxIcon]::Error
            ) | Out-Null
            return
        }
    }

    # 执行安装期间禁用按钮与输入框防止重复触发
    $btnInstall.Enabled = $false
    $btnRecheck.Enabled = $false
    $btnClose.Enabled = $false
    $btnBrowseDir.Enabled = $false
    $txtInstallDir.Enabled = $false
    foreach ($ctrl in $rowControls.Values) { $ctrl.Check.Enabled = $false }

    try {
        if ($selectedKeys -contains "python") {
            [void](Install-PythonAuto -CustomRoot $customDir)
        }
        if ($selectedKeys -contains "deps") {
            [void](Install-PythonDepsAuto)
        }
        if ($selectedKeys -contains "adb") {
            [void](Install-AdbAuto -CustomRoot $customDir)
        }
        if ($selectedKeys -contains "config") {
            [void](Install-ConfigAuto)
        }
        if ($selectedKeys -contains "emulator") {
            Append-UiLog "正在打开网易 MuMu 模拟器 12 官网（https://mumu.163.com/），安装完成后点击【重新检测】即可自动识别其自带 ADB。"
            Start-Process "https://mumu.163.com/"
        }

        Append-UiLog "安装步骤执行完毕，正在重新复检运行环境..."
        $newStatus = Get-EnvironmentStatus
        Render-StatusToUi -st $newStatus

        if ($newStatus.RequiredReady) {
            Append-UiLog "全部必需运行环境已就绪！"
            [System.Windows.Forms.MessageBox]::Show(
                "所有必需运行环境已安装并验证通过！`r`n提示：如果尚未填写飞书 Webhook，可点击【打开 config.yaml】填入后再关闭本窗口。",
                "环境就绪",
                [System.Windows.Forms.MessageBoxButtons]::OK,
                [System.Windows.Forms.MessageBoxIcon]::Information
            ) | Out-Null
        } else {
            Append-UiLog "仍有部分必需项未就绪，请查看上方状态与日志。"
            [System.Windows.Forms.MessageBox]::Show(
                "所选安装步骤已结束，但仍有必需项未就绪，请查看窗口日志了解具体原因。",
                "安装提示",
                [System.Windows.Forms.MessageBoxButtons]::OK,
                [System.Windows.Forms.MessageBoxIcon]::Warning
            ) | Out-Null
        }
    } finally {
        $btnRecheck.Enabled = $true
        $btnClose.Enabled = $true
        $btnBrowseDir.Enabled = $true
        $txtInstallDir.Enabled = $true
    }
})

$btnRecheck.Add_Click({
    # 若用户手动填了新目录但未安装，先记录目录再扫描，便于立刻识别该目录内已有的 Python/ADB
    $manualDir = Normalize-InstallRoot -RawDir $txtInstallDir.Text
    if ($manualDir -and [System.IO.Directory]::Exists($manualDir)) {
        Save-CustomInstallRoot -RootDir $manualDir
    }
    Append-UiLog "正在重新扫描运行环境..."
    $st = Get-EnvironmentStatus
    Render-StatusToUi -st $st
    Append-UiLog "重新检测完成。"
})

$btnOpenCfg.Add_Click({
    if (Test-Path $ConfigFile) {
        Start-Process "notepad.exe" -ArgumentList "`"$ConfigFile`""
    }
})

$btnClose.Add_Click({
    $form.Close()
})

# 初始化渲染界面并弹出窗口
Render-StatusToUi -st $initialStatus
Append-UiLog "环境初始检测完成。工作目录: $ProjectRoot"
[void]$form.ShowDialog()

# 根据最终环境是否就绪返回明确退出码供 .bat 启动器判断
$finalStatus = Get-EnvironmentStatus
if ($finalStatus.RequiredReady) {
    Sync-ConfigAdbPath -AdbPath $finalStatus.AdbPath
    Write-ResolvedEnvFile -PythonExe $finalStatus.PythonExe -AdbExe $finalStatus.AdbPath
    exit 0
}
exit 1
