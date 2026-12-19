"""ADB 设备控制模块，同时兼容电脑安卓模拟器与安卓真机（USB / Wi-Fi 无线调试）。"""

from __future__ import annotations

import logging
import os
import random
import re
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.config import get_project_root

logger = logging.getLogger(__name__)


def discover_adb_executable(configured_path: str = "adb") -> str:
    """自动解析可用的 adb 可执行文件路径，优先支持配置路径、PATH、项目内置及 MuMu/雷电模拟器自带 adb。"""
    raw = (configured_path or "adb").strip()

    # 步骤 1：用户显式指定了存在的文件路径，或已在系统 PATH 中
    if raw and Path(raw).is_file():
        return str(Path(raw))
    which_hit = shutil.which(raw or "adb")
    if which_hit:
        return which_hit

    # 步骤 2：扫描自定义安装目录、项目内置 tools/platform-tools、Android SDK 及常见模拟器安装路径
    candidates: List[Path] = []
    install_root_file = get_project_root() / "tools" / ".install_root.txt"
    if install_root_file.is_file():
        try:
            custom_root = install_root_file.read_text(encoding="utf-8").strip()
            if custom_root:
                candidates.append(Path(custom_root) / "platform-tools" / "adb.exe")
        except OSError:
            pass

    candidates.extend(
        [
            get_project_root() / "tools" / "platform-tools" / "adb.exe",
            get_project_root() / "tools" / "platform-tools" / "adb",
        ]
    )

    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidates.append(Path(local_app) / "Android" / "Sdk" / "platform-tools" / "adb.exe")

    rel_paths = [
        r"Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
        r"Program Files\Netease\MuMuPlayer-12.0\nx_main\adb.exe",
        r"Program Files\Netease\MuMuPlayerGlobal-12.0\shell\adb.exe",
        r"Program Files\Netease\MuMu\emulator\nemu\vmonitor\bin\adb_server.exe",
        r"MuMuPlayer-12.0\shell\adb.exe",
        r"MuMuPlayer-12.0\nx_main\adb.exe",
        r"LDPlayer\LDPlayer9\adb.exe",
        r"leidian\LDPlayer9\adb.exe",
        r"Program Files\LDPlayer\LDPlayer9\adb.exe",
    ]
    for drive in ("C:", "D:", "E:", "F:"):
        for rel in rel_paths:
            candidates.append(Path(f"{drive}\\{rel}"))

    # Windows 注册表补充扫描 MuMu / 雷电自定义安装目录
    if os.name == "nt":
        try:
            import winreg  # type: ignore[import-not-found]

            reg_roots = [
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
                (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
            ]
            for hkey, subkey_path in reg_roots:
                try:
                    with winreg.OpenKey(hkey, subkey_path) as root_key:
                        sub_count = winreg.QueryInfoKey(root_key)[0]
                        for idx in range(sub_count):
                            try:
                                sub_name = winreg.EnumKey(root_key, idx)
                                with winreg.OpenKey(root_key, sub_name) as app_key:
                                    display_name = ""
                                    install_loc = ""
                                    try:
                                        display_name = str(winreg.QueryValueEx(app_key, "DisplayName")[0])
                                    except OSError:
                                        pass
                                    try:
                                        install_loc = str(winreg.QueryValueEx(app_key, "InstallLocation")[0])
                                    except OSError:
                                        pass
                                    lower_name = display_name.lower()
                                    if install_loc and any(k in lower_name for k in ("mumu", "ldplayer", "雷电")):
                                        base = Path(install_loc)
                                        candidates.extend(
                                            [
                                                base / "shell" / "adb.exe",
                                                base / "nx_main" / "adb.exe",
                                                base / "adb.exe",
                                            ]
                                        )
                            except OSError:
                                continue
                except OSError:
                    continue
        except Exception as exc:
            logger.debug("扫描注册表查找模拟器 ADB 跳过: %s", exc)

    for cand in candidates:
        try:
            if cand.is_file():
                logger.info("自动发现可用 ADB 路径: %s", cand)
                return str(cand)
        except OSError:
            continue

    return raw or "adb"


class AdbError(RuntimeError):
    """ADB 命令执行或设备连接异常。"""


class AdbClient:
    """封装常用 ADB 截屏、点击、滑动及设备状态查询能力。"""

    def __init__(
        self,
        adb_path: str = "adb",
        serial: str = "",
        mode: str = "auto",
        auto_connect_targets: Optional[List[str]] = None,
        tap_jitter_px: int = 4,
        action_delay_range: Tuple[float, float] = (0.25, 0.45),
        keep_screen_on: bool = True,
    ) -> None:
        """初始化 ADB 客户端配置。"""
        # adb 可执行文件路径（若未配置绝对路径或不在 PATH 中，自动探测模拟器/本地 ADB）
        self.adb_path = discover_adb_executable(adb_path)
        # 目标设备序列号或 ip:port，空字符串表示启动时自动探测
        self.serial = serial.strip()
        # 连接模式: auto | emulator | usb | wifi
        self.mode = mode.strip().lower()
        # 模拟器/无线真机自动尝试连接的地址列表
        self.auto_connect_targets = list(auto_connect_targets or [])
        # 每次点击叠加的随机像素偏移半径
        self.tap_jitter_px = max(0, int(tap_jitter_px))
        # 点击/滑动后的随机停顿区间（秒）
        self.action_delay_range = (
            float(action_delay_range[0]),
            float(action_delay_range[1]),
        )
        # 是否开启真机常亮
        self.keep_screen_on = bool(keep_screen_on)
        # 记录是否实际修改过 stayon 状态，退出时按需还原
        self._stay_on_applied = False
        # 是否尝试无压缩原始帧极速截屏（自动探测兼容性，不兼容时无缝回退 PNG 截屏）
        self._use_raw_screencap: bool = True
        # 缓存最近一次 PNG 标准截屏的图像尺寸 (h, w, c)，用于校验原始截屏方向一致性
        self._last_png_shape: Optional[Tuple[int, int, int]] = None

    def _run_raw(
        self,
        args: List[str],
        use_serial: bool = True,
        timeout_sec: float = 15.0,
    ) -> bytes:
        """执行底层 adb 命令并返回标准输出字节流。"""
        cmd = [self.adb_path]
        if use_serial and self.serial:
            cmd.extend(["-s", self.serial])
        cmd.extend(args)

        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_sec,
                check=False,
            )
        except FileNotFoundError as exc:
            raise AdbError(
                f"找不到 adb 可执行文件: {self.adb_path}。请安装 Android Platform-Tools 或在 config.yaml 中填写模拟器自带 adb.exe 的完整路径。"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise AdbError(f"ADB 命令执行超时 ({timeout_sec}s): {' '.join(cmd)}") from exc

        if proc.returncode != 0:
            err_msg = proc.stderr.decode("utf-8", errors="ignore").strip()
            raise AdbError(f"ADB 命令失败 (code={proc.returncode}): {' '.join(cmd)} | {err_msg}")
        return proc.stdout

    def list_devices(self) -> List[Tuple[str, str]]:
        """列出当前 ADB 识别到的全部设备，返回 [(serial, status), ...]。"""
        output = self._run_raw(["devices"], use_serial=False).decode("utf-8", errors="ignore")
        devices: List[Tuple[str, str]] = []
        for line in output.splitlines()[1:]:
            line = line.strip()
            if not line or line.startswith("*"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                devices.append((parts[0], parts[1]))
        return devices

    def connect_target(self, target: str) -> bool:
        """主动通过 adb connect 连接模拟器端口或 Wi-Fi 无线调试真机。"""
        try:
            out = self._run_raw(["connect", target], use_serial=False, timeout_sec=5.0).decode(
                "utf-8", errors="ignore"
            )
            ok = "connected" in out.lower() and "cannot" not in out.lower() and "failed" not in out.lower()
            logger.info("adb connect %s -> %s", target, out.strip())
            return ok
        except AdbError as exc:
            logger.debug("尝试连接 %s 失败: %s", target, exc)
            return False

    def connect_and_select(self, interactive: bool = True) -> str:
        """按配置自动连接并确定最终使用的设备（兼容模拟器与 USB/Wi-Fi 真机）。"""
        # 步骤 1：如果显式指定了 ip:port 形式的目标，先尝试 adb connect 确保在线
        if self.serial and ":" in self.serial:
            self.connect_target(self.serial)

        devices = self.list_devices()
        online = [d for d, s in devices if s == "device"]

        # 步骤 2：当尚无在线设备或显式要求 emulator 模式时，尝试预设常见模拟器端口
        if not online and self.mode in ("auto", "emulator", "wifi"):
            for target in self.auto_connect_targets:
                if self.connect_target(target):
                    break
            devices = self.list_devices()
            online = [d for d, s in devices if s == "device"]

        # 步骤 3：若发现未授权设备，给出明确排障提示
        unauthorized = [d for d, s in devices if s == "unauthorized"]
        if unauthorized and not online:
            raise AdbError(
                f"检测到未授权真机 {unauthorized}，请在手机屏幕上勾选“一律允许此计算机进行调试”并点击确定。"
            )

        if not online:
            raise AdbError(
                "未发现任何在线 ADB 设备。模拟器请先启动并确认端口；真机请插好 USB（或配对无线调试）并在开发者选项中开启 USB 调试。"
            )

        # 步骤 4：按 serial 指定值或在线数量选定目标设备
        if self.serial:
            if self.serial not in online:
                raise AdbError(f"指定设备 {self.serial} 未在线，当前在线设备: {online}")
            selected = self.serial
        elif len(online) == 1:
            selected = online[0]
        else:
            # 按 mode 优先过滤（usb 过滤掉带冒号或 emulator- 的设备；emulator 优先含 emulator- 或 127.0.0.1）
            filtered = online
            if self.mode == "usb":
                usb_only = [d for d in online if ":" not in d and not d.startswith("emulator-")]
                if usb_only:
                    filtered = usb_only
            elif self.mode == "emulator":
                emu_only = [d for d in online if d.startswith("emulator-") or d.startswith("127.0.0.1:")]
                if emu_only:
                    filtered = emu_only

            if len(filtered) == 1 or not interactive:
                selected = filtered[0]
            else:
                print("\n检测到多台在线 ADB 设备，请选择要控制的设备：")
                for idx, dev in enumerate(filtered, start=1):
                    dev_type = "模拟器/网络设备" if (":" in dev or dev.startswith("emulator-")) else "USB 真机"
                    print(f"  [{idx}] {dev} ({dev_type})")
                while True:
                    choice = input(f"请输入序号 (1-{len(filtered)}，默认 1): ").strip() or "1"
                    if choice.isdigit() and 1 <= int(choice) <= len(filtered):
                        selected = filtered[int(choice) - 1]
                        break
                    print("输入无效，请重新输入。")

        self.serial = selected
        logger.info("已选定 ADB 设备: %s (mode=%s)", self.serial, self.mode)

        # 步骤 5：仅对非模拟器真机开启防息屏（模拟器本身不会息屏且部分 Android 12 模拟器执行 svc stayon 会报 code=139）
        is_emulator = self.serial.startswith("127.0.0.1:") or self.serial.startswith("emulator-")
        if self.keep_screen_on and not is_emulator:
            self.set_stay_on(True)

        return self.serial

    def set_stay_on(self, enable: bool) -> None:
        """设置设备充电/连接期间保持亮屏，避免真机挂机时自动锁屏。"""
        val = "true" if enable else "false"
        try:
            self._run_raw(["shell", "svc", "power", "stayon", val], timeout_sec=5.0)
            self._stay_on_applied = enable
            logger.info("已设置设备常亮状态: stayon=%s", val)
        except AdbError as exc:
            logger.warning("设置设备常亮失败（可手动在手机开发者选项中开启“充电时不休眠”）: %s", exc)

    def cleanup(self) -> None:
        """退出脚本时清理会话状态（如还原真机常亮设置）。"""
        if self._stay_on_applied:
            self.set_stay_on(False)

    def screencap(self) -> np.ndarray:
        """通过 ADB 内存管道直接抓取当前屏幕并返回 OpenCV BGR 图像矩阵。"""
        raw = self._run_raw(["exec-out", "screencap", "-p"], timeout_sec=10.0)
        if not raw:
            raise AdbError("ADB 截屏返回空数据")

        # 兼容部分旧版 Windows ADB 输出把 \n 转换成 \r\n 导致 PNG 头损坏的情况
        if not raw.startswith(b"\x89PNG\r\n\x1a\n") and b"\r\n" in raw[:32]:
            raw = raw.replace(b"\r\n", b"\n")

        buf = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise AdbError("ADB 截屏 PNG 解码失败，请检查设备是否处于息屏或受保护界面")
        self._last_png_shape = tuple(img.shape)
        return img

    def screencap_fast(self) -> np.ndarray:
        """极速截屏（优先读取未压缩 RGBA 原始帧跳过 PNG 编码耗时，专用于追踪高速移动能量豆；不兼容时自动回退标准截屏）。"""
        if not self._use_raw_screencap:
            return self.screencap()
        try:
            raw = self._run_raw(["exec-out", "screencap"], timeout_sec=6.0)
            if len(raw) < 16:
                raise ValueError("原始截屏数据过短")
            width, height, pixel_format = struct.unpack("<III", raw[:12])
            expected_body = width * height * 4
            header_len = len(raw) - expected_body
            # Android 7~11 为 12 字节头，Android 12+ 新增 4 字节 colorspace 为 16 字节头；pixel_format=1 表示 RGBA_8888
            if width <= 0 or height <= 0 or pixel_format != 1 or header_len not in (12, 16):
                raise ValueError(
                    f"非标准原始帧格式 (w={width}, h={height}, fmt={pixel_format}, header={header_len})"
                )
            rgba = np.frombuffer(raw, dtype=np.uint8, offset=header_len, count=expected_body).reshape((height, width, 4))
            img = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
            # 校验方向尺寸与标准 PNG 截屏完全一致（防止个别设备原始帧未随横屏旋转）
            if self._last_png_shape is not None and tuple(img.shape) != self._last_png_shape:
                raise ValueError(f"原始帧方向尺寸 {img.shape} 与标准截屏 {self._last_png_shape} 不一致")
            return img
        except Exception as exc:
            logger.info("极速原始帧截屏不可用，已自动回退标准 PNG 截屏: %s", exc)
            self._use_raw_screencap = False
            return self.screencap()

    def get_screen_size(self) -> Tuple[int, int]:
        """获取当前画面实际宽高 (width, height)，以截屏像素为准避免横竖屏歧义。"""
        frame = self.screencap()
        h, w = frame.shape[:2]
        return int(w), int(h)

    def tap(self, x: int, y: int, jitter: Optional[int] = None, delay: bool = True) -> None:
        """向设备发送一次带微随机偏移的点击操作。"""
        j = self.tap_jitter_px if jitter is None else max(0, int(jitter))
        tx = max(0, int(x) + (random.randint(-j, j) if j > 0 else 0))
        ty = max(0, int(y) + (random.randint(-j, j) if j > 0 else 0))
        self._run_raw(["shell", "input", "tap", str(tx), str(ty)], timeout_sec=6.0)
        logger.debug("执行点击: (%d, %d) [目标=(%d, %d)]", tx, ty, x, y)
        if delay:
            time.sleep(random.uniform(*self.action_delay_range))

    def tap_batch(
        self,
        points: List[Tuple[int, int]],
        jitter: int = 2,
    ) -> None:
        """在单次 adb shell 会话中顺序极速点击多个坐标（消除 Windows 反复拉起 adb 进程延迟，专用于抢收移动中的能量豆）。"""
        if not points:
            return
        j = max(0, int(jitter))
        cmds: List[str] = []
        for x, y in points:
            tx = max(0, int(x) + (random.randint(-j, j) if j > 0 else 0))
            ty = max(0, int(y) + (random.randint(-j, j) if j > 0 else 0))
            cmds.append(f"input tap {tx} {ty}")
        joined = "; ".join(cmds)
        try:
            self._run_raw(["shell", joined], timeout_sec=8.0)
            logger.debug("执行极速批量点击 (%d 点): %s", len(points), points)
        except AdbError as exc:
            logger.warning("批量点击执行失败，降级为逐点点击: %s", exc)
            for x, y in points:
                self.tap(x, y, jitter=j, delay=False)

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 260,
        delay: bool = True,
    ) -> None:
        """向设备发送一次滑动/拖拽操作（可用于拖拽式喂能量豆）。"""
        self._run_raw(
            [
                "shell",
                "input",
                "swipe",
                str(int(x1)),
                str(int(y1)),
                str(int(x2)),
                str(int(y2)),
                str(max(50, int(duration_ms))),
            ],
            timeout_sec=6.0,
        )
        logger.debug("执行滑动: (%d,%d) -> (%d,%d) [%dms]", x1, y1, x2, y2, duration_ms)
        if delay:
            time.sleep(random.uniform(*self.action_delay_range))

    def swipe_batch(
        self,
        segments: List[Tuple[int, int, int, int, int]],
    ) -> None:
        """在单次 adb shell 会话中顺序执行多段滑动（零额外进程拉起开销，专用于能量豆双线交叉拦网捕豆）。"""
        if not segments:
            return
        cmds = [
            f"input swipe {int(x1)} {int(y1)} {int(x2)} {int(y2)} {max(60, int(dur))}"
            for x1, y1, x2, y2, dur in segments
        ]
        joined = "; ".join(cmds)
        try:
            self._run_raw(["shell", joined], timeout_sec=8.0)
            logger.debug("执行极速交叉连扫 (%d 段): %s", len(segments), segments)
        except AdbError as exc:
            logger.warning("交叉连扫执行失败，降级为逐段滑动: %s", exc)
            for x1, y1, x2, y2, dur in segments:
                self.swipe(x1, y1, x2, y2, duration_ms=dur, delay=False)

    def get_foreground_package(self) -> str:
        """读取当前前台应用包名，用于判断游戏是否闪退或切回桌面。"""
        # 优先使用 dumpsys window，兼容 Android 7 ~ Android 14
        for cmd in (
            ["shell", "dumpsys", "window", "windows"],
            ["shell", "dumpsys", "activity", "activities"],
        ):
            try:
                out = self._run_raw(cmd, timeout_sec=6.0).decode("utf-8", errors="ignore")
            except AdbError:
                continue

            for pattern in (
                r"mCurrentFocus=Window\{[^\s]+\s+\w+\s+([A-Za-z0-9_.]+)/",
                r"mFocusedApp=ActivityRecord\{[^\s]+\s+\w+\s+([A-Za-z0-9_.]+)/",
                r"topResumedActivity=ActivityRecord\{[^\s]+\s+\w+\s+([A-Za-z0-9_.]+)/",
            ):
                match = re.search(pattern, out)
                if match:
                    return match.group(1)
        return ""

    def force_stop_and_relaunch(self, package_name: str) -> bool:
        """强制结束并重新拉起指定游戏包（供 force_stop 重开模式使用）。"""
        pkg = (package_name or "").strip()
        if not pkg:
            logger.warning("未提供游戏包名，无法执行 force_stop 重启。")
            return False
        try:
            logger.warning("正在强退并重新启动游戏包: %s", pkg)
            self._run_raw(["shell", "am", "force-stop", pkg], timeout_sec=8.0)
            time.sleep(1.5)
            self._run_raw(
                ["shell", "monkey", "-p", pkg, "-c", "android.intent.category.LAUNCHER", "1"],
                timeout_sec=10.0,
            )
            return True
        except AdbError as exc:
            logger.error("强退重开游戏失败: %s", exc)
            return False
