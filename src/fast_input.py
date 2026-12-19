"""极速连种开局双引擎输入模块（方案 A：ADB 持久化底层触摸注入 / 方案 B：Win32 原生 SendInput 窗口连点）。

设计目标：
1. 在 1 秒内（实测约 0.5 ~ 0.75 秒）完成指定列的 5 棵植物连续种植 + 点击「开始游戏」，
   彻底规避常规 `adb shell input tap` 每次拉起进程导致 11 次点击耗时 2.5~3.5 秒的问题；
2. 零额外第三方依赖（仅复用项目已有 ADB 与标准库 ctypes / subprocess / json）；
3. 完全独立于现有无尽挂机（endless）与主世界刷盆栽（zen_farm），共享已校准的设备 Profile 坐标。
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import logging
import os
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.adb_client import AdbClient, AdbError
from src.config import DeviceProfile, Point, Rect, get_project_root

logger = logging.getLogger(__name__)

# Linux input 子系统事件常量（对应 <linux/input-event-codes.h>）
EV_SYN = 0
EV_KEY = 1
EV_ABS = 3
SYN_REPORT = 0
SYN_MT_REPORT = 2
BTN_TOUCH = 330
ABS_X = 0
ABS_Y = 1
ABS_MT_SLOT = 47
ABS_MT_TOUCH_MAJOR = 48
ABS_MT_POSITION_X = 53
ABS_MT_POSITION_Y = 54
ABS_MT_TRACKING_ID = 57

# 支持的全局触发快捷键（Windows 虚拟键码）
HOTKEY_VK_MAP: Dict[str, int] = {
    "F6": 0x75,
    "F7": 0x76,
    "F8": 0x77,
    "F9": 0x78,
    "F10": 0x79,
}


@dataclass
class FastPlantConfig:
    """极速连种开局独立参数配置（按设备 Profile 持久化，不污染无尽与刷盆栽配置）。"""

    # 执行引擎: "adb"(方案 A 底层触摸注入，后台不抢鼠标) | "win32"(方案 B 原生窗口连点，免 Root)
    mode: str = "win32"
    # 目标植物卡槽编号（1 ~ seed_slot_count）
    slot_index: int = 1
    # 目标种植列号（1 ~ 9）
    column_index: int = 4
    # 本次连种覆盖的行号列表（1 ~ 5，默认整列 5 棵）
    rows: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])
    # 是否从下往上种植（False=1->5行，True=5->1行）
    reverse_order: bool = False
    # 种完后是否立刻点击「开始游戏」按钮
    click_start_after: bool = True
    # 自定义「开始游戏」按钮逻辑坐标（0,0 表示自动复用 Profile 的 lets_rock / start_battle）
    start_button_x: int = 0
    start_button_y: int = 0
    # 单次点击按下保持时长（毫秒）
    hold_ms: int = 16
    # 两次点击之间的间隔（毫秒）
    gap_ms: int = 28
    # 种完最后 1 棵到点击「开始游戏」之间的额外缓冲（毫秒）
    start_delay_ms: int = 40
    # 全局触发快捷键（F6 ~ F10）
    hotkey: str = "F8"
    # 悬浮窗是否保持置顶
    always_on_top: bool = True
    # 方案 A 坐标方向映射: "auto" | "0" | "90" | "180" | "270"
    adb_rotation: str = "auto"
    # 方案 B 锁定的模拟器窗口标题关键词（空字符串表示自动识别 MuMu/植物大战僵尸/雷电窗口）
    win32_window_keyword: str = ""
    # 方案 B 可选手动覆盖的游戏画面物理屏幕矩形 [left, top, right, bottom]（空列表=自动探测 16:9 渲染区）
    custom_render_rect: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        """序列化为可持久化 JSON 字典。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "FastPlantConfig":
        """从 JSON 字典安全还原配置对象，自动做合法范围裁剪。"""
        raw_rows = data.get("rows", [1, 2, 3, 4, 5])
        clean_rows: List[int] = []
        if isinstance(raw_rows, list):
            for r in raw_rows:
                try:
                    rv = int(r)
                except (TypeError, ValueError):
                    continue
                if 1 <= rv <= 5 and rv not in clean_rows:
                    clean_rows.append(rv)
        if not clean_rows:
            clean_rows = [1, 2, 3, 4, 5]

        raw_rect = data.get("custom_render_rect", [])
        clean_rect: List[int] = []
        if isinstance(raw_rect, list) and len(raw_rect) == 4:
            try:
                rr = [int(v) for v in raw_rect]
                if rr[2] > rr[0] and rr[3] > rr[1]:
                    clean_rect = rr
            except (TypeError, ValueError):
                clean_rect = []

        mode = str(data.get("mode", "win32")).strip().lower()
        if mode not in ("adb", "win32"):
            mode = "win32"
        hotkey = str(data.get("hotkey", "F8")).strip().upper()
        if hotkey not in HOTKEY_VK_MAP:
            hotkey = "F8"
        adb_rot = str(data.get("adb_rotation", "auto")).strip().lower()
        if adb_rot not in ("auto", "0", "90", "180", "270"):
            adb_rot = "auto"

        return cls(
            mode=mode,
            slot_index=max(1, min(12, int(data.get("slot_index", 1)))),
            column_index=max(1, min(9, int(data.get("column_index", 4)))),
            rows=sorted(clean_rows),
            reverse_order=bool(data.get("reverse_order", False)),
            click_start_after=bool(data.get("click_start_after", True)),
            start_button_x=max(0, int(data.get("start_button_x", 0))),
            start_button_y=max(0, int(data.get("start_button_y", 0))),
            hold_ms=max(5, min(120, int(data.get("hold_ms", 16)))),
            gap_ms=max(5, min(200, int(data.get("gap_ms", 28)))),
            start_delay_ms=max(0, min(500, int(data.get("start_delay_ms", 40)))),
            hotkey=hotkey,
            always_on_top=bool(data.get("always_on_top", True)),
            adb_rotation=adb_rot,
            win32_window_keyword=str(data.get("win32_window_keyword", "")).strip(),
            custom_render_rect=clean_rect,
        )


def get_fast_plant_config_path(profile_name: str, root: Optional[Path] = None) -> Path:
    """返回指定设备 Profile 的极速连种配置文件路径。"""
    base = root or get_project_root()
    return base / "profiles" / profile_name / "fast_plant_config.json"


def load_fast_plant_config(profile_name: str, root: Optional[Path] = None) -> FastPlantConfig:
    """加载指定设备的极速连种配置；不存在或损坏时返回默认配置。"""
    cfg_path = get_fast_plant_config_path(profile_name, root=root)
    if not cfg_path.is_file():
        return FastPlantConfig()
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return FastPlantConfig.from_dict(raw)
    except Exception as exc:
        logger.warning("读取极速连种配置失败，使用默认值: %s (%s)", cfg_path, exc)
    return FastPlantConfig()


def save_fast_plant_config(
    profile_name: str,
    cfg: FastPlantConfig,
    root: Optional[Path] = None,
) -> Path:
    """原子落盘保存极速连种配置至 profiles/<profile>/fast_plant_config.json。"""
    cfg_path = get_fast_plant_config_path(profile_name, root=root)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cfg_path.with_suffix(".json.tmp")
    payload = json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2)
    with tmp_path.open("w", encoding="utf-8") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, cfg_path)
    return cfg_path


@dataclass
class TapAction:
    """单步高速点击指令（Android 逻辑分辨率坐标）。"""

    x: int
    y: int
    label: str
    pre_delay_ms: int = 0


@dataclass
class TouchDeviceInfo:
    """解析自 `getevent -pl` 的安卓底层触摸输入设备元数据。"""

    device_path: str
    name: str
    min_x: int
    max_x: int
    min_y: int
    max_y: int
    protocol: str  # "mt_b" | "mt_a" | "single"
    surface_rotation: int = 0  # 0=0°, 1=90°, 2=180°, 3=270°
    use_su: bool = False
    su_enter_cmd: str = "su 0"


@dataclass
class ExecutionResult:
    """一次极速连种操作的实测结果与耗时统计。"""

    ok: bool
    mode: str
    tap_count: int
    elapsed_ms: float
    detail: str


def resolve_start_button_point(
    profile: DeviceProfile,
    cfg: FastPlantConfig,
) -> Optional[Tuple[int, int, str]]:
    """解析「开始游戏」按钮的逻辑坐标，优先使用自定义坐标，其次复用 Profile 的 lets_rock / start_battle。"""
    if cfg.start_button_x > 0 and cfg.start_button_y > 0:
        return cfg.start_button_x, cfg.start_button_y, "自定义开始按钮"
    for key, cn in (("lets_rock", "Profile:一起摇滚吧"), ("start_battle", "Profile:开始战斗")):
        pt = profile.buttons.get(key)
        if pt is not None:
            return int(pt.x), int(pt.y), cn
    return None


def build_fast_plant_sequence(
    profile: DeviceProfile,
    cfg: FastPlantConfig,
) -> Tuple[List[TapAction], Optional[str]]:
    """根据当前 Profile 网格/卡槽校准结果生成「5 连种 + 开始游戏」完整点击序列。

    返回 (点击指令列表, 错误提示或 None)。
    """
    if cfg.slot_index < 1 or cfg.slot_index > profile.seed_slot_count:
        return [], f"卡槽编号 #{cfg.slot_index} 超出当前设备卡槽数 (1~{profile.seed_slot_count})"
    if cfg.column_index < 1 or cfg.column_index > 9:
        return [], f"目标列号 {cfg.column_index} 越界，有效范围为 1~9"

    target_rows = [r for r in cfg.rows if 1 <= r <= 5]
    if not target_rows:
        return [], "请至少勾选 1 行要种植的位置"
    target_rows = sorted(set(target_rows), reverse=bool(cfg.reverse_order))

    slot_cx, slot_cy = profile.get_seed_slot_rect(cfg.slot_index).center
    col_0 = cfg.column_index - 1

    actions: List[TapAction] = []
    for row_1b in target_rows:
        cell_cx, cell_cy = profile.get_cell_rect(row_1b - 1, col_0).center
        actions.append(TapAction(x=slot_cx, y=slot_cy, label=f"选卡槽#{cfg.slot_index}"))
        actions.append(TapAction(x=cell_cx, y=cell_cy, label=f"种({row_1b}行{cfg.column_index}列)"))

    if cfg.click_start_after:
        start_resolved = resolve_start_button_point(profile, cfg)
        if start_resolved is None:
            return [], "未找到【开始游戏】按钮坐标：请先点击【🎯 标定开始按钮】或在无尽校准中标定 lets_rock"
        sx, sy, src_label = start_resolved
        actions.append(
            TapAction(
                x=sx,
                y=sy,
                label=f"开始游戏({src_label})",
                pre_delay_ms=max(0, int(cfg.start_delay_ms)),
            )
        )
    return actions, None


def estimate_sequence_ms(actions: List[TapAction], hold_ms: int, gap_ms: int, mode: str) -> float:
    """估算当前点击序列的预计总耗时（毫秒），用于界面实时预览是否满足 < 1 秒。"""
    if not actions:
        return 0.0
    # 方案 A 单次持久管道 sendevent 约附加 ~12ms 通信开销；方案 B SendInput 附加 ~4ms 悬停缓冲
    overhead_per_tap = 12.0 if mode == "adb" else 4.0
    total = 0.0
    for idx, act in enumerate(actions):
        total += float(max(0, act.pre_delay_ms))
        total += overhead_per_tap + float(max(1, hold_ms))
        if idx < len(actions) - 1:
            total += float(max(1, gap_ms))
    return total


def parse_getevent_touch_device(getevent_output: str) -> Optional[TouchDeviceInfo]:
    """解析 `adb shell getevent -pl` 输出，自动挑选主触摸屏设备及其原始坐标上下限与协议类型。"""
    blocks: List[Tuple[str, str]] = []
    cur_path = ""
    cur_lines: List[str] = []

    for raw_line in (getevent_output or "").splitlines():
        m_dev = re.match(r"^\s*add device\s+\d+:\s*(/dev/input/\S+)", raw_line)
        if m_dev:
            if cur_path:
                blocks.append((cur_path, "\n".join(cur_lines)))
            cur_path = m_dev.group(1).strip()
            cur_lines = [raw_line]
        elif cur_path:
            cur_lines.append(raw_line)
    if cur_path:
        blocks.append((cur_path, "\n".join(cur_lines)))

    candidates: List[Tuple[int, TouchDeviceInfo]] = []
    re_name = re.compile(r'name:\s*"([^"]*)"')
    re_abs_x_mt = re.compile(r"(?:ABS_MT_POSITION_X|0035)\s*:.*?min\s+(-?\d+),\s*max\s+(-?\d+)")
    re_abs_y_mt = re.compile(r"(?:ABS_MT_POSITION_Y|0036)\s*:.*?min\s+(-?\d+),\s*max\s+(-?\d+)")
    re_abs_x_st = re.compile(r"\b(?:ABS_X|0000)\s*:.*?min\s+(-?\d+),\s*max\s+(-?\d+)")
    re_abs_y_st = re.compile(r"\b(?:ABS_Y|0001)\s*:.*?min\s+(-?\d+),\s*max\s+(-?\d+)")

    for dev_path, body in blocks:
        m_name = re_name.search(body)
        dev_name = m_name.group(1) if m_name else ""
        lower_name = dev_name.lower()

        mx = re_abs_x_mt.search(body)
        my = re_abs_y_mt.search(body)
        protocol = ""
        if mx and my:
            min_x, max_x = int(mx.group(1)), int(mx.group(2))
            min_y, max_y = int(my.group(1)), int(my.group(2))
            has_tracking = ("ABS_MT_TRACKING_ID" in body) or ("0039" in body)
            protocol = "mt_b" if has_tracking else "mt_a"
        else:
            sx = re_abs_x_st.search(body)
            sy = re_abs_y_st.search(body)
            has_btn_touch = ("BTN_TOUCH" in body) or ("014a" in body)
            if sx and sy and has_btn_touch:
                min_x, max_x = int(sx.group(1)), int(sx.group(2))
                min_y, max_y = int(sy.group(1)), int(sy.group(2))
                protocol = "single"
            else:
                continue

        if max_x <= min_x or max_y <= min_y:
            continue

        # 评分优先选择真正的触屏/模拟器虚拟触控节点，避开键盘、鼠标、电源键
        score = 100 if protocol.startswith("mt_") else 50
        if any(k in lower_name for k in ("touch", "nemu", "mumu", "vinput", "screen", "fts", "goodix")):
            score += 40
        if any(k in lower_name for k in ("mouse", "keyboard", "kbd", "power", "button")):
            score -= 60
        candidates.append(
            (
                score,
                TouchDeviceInfo(
                    device_path=dev_path,
                    name=dev_name or dev_path,
                    min_x=min_x,
                    max_x=max_x,
                    min_y=min_y,
                    max_y=max_y,
                    protocol=protocol,
                ),
            )
        )

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def parse_surface_orientation(dumpsys_output: str) -> int:
    """从 `dumpsys input` 或 `dumpsys display` 输出解析 SurfaceOrientation (0/1/2/3)。"""
    for pat in (
        r"SurfaceOrientation:\s*(\d)",
        r"mCurrentRotation\s*=\s*ROTATION_(\d+)",
        r"orientation\s*=\s*(\d)",
    ):
        m = re.search(pat, dumpsys_output or "")
        if m:
            val = int(m.group(1))
            if val in (0, 1, 2, 3):
                return val
            if val in (90, 180, 270):
                return val // 90
    return 0


def map_logical_to_raw_touch(
    x: int,
    y: int,
    screen_w: int,
    screen_h: int,
    info: TouchDeviceInfo,
    rotation_override: str = "auto",
) -> Tuple[int, int]:
    """将 Android 逻辑屏幕坐标 (x, y) 映射为 `/dev/input/eventX` 原始触控坐标 (raw_x, raw_y)。"""
    rot_map = {"0": 0, "90": 1, "180": 2, "270": 3}
    rot = rot_map.get(rotation_override, info.surface_rotation)

    u = max(0.0, min(1.0, float(x) / max(1.0, float(screen_w - 1))))
    v = max(0.0, min(1.0, float(y) / max(1.0, float(screen_h - 1))))

    if rot == 1:
        nx, ny = 1.0 - v, u
    elif rot == 2:
        nx, ny = 1.0 - u, 1.0 - v
    elif rot == 3:
        nx, ny = v, 1.0 - u
    else:
        nx, ny = u, v

    raw_x = int(round(info.min_x + nx * (info.max_x - info.min_x)))
    raw_y = int(round(info.min_y + ny * (info.max_y - info.min_y)))
    return raw_x, raw_y


def _precise_sleep_ms(ms: float) -> None:
    """高精度毫秒休眠（配合 Windows timeBeginPeriod(1) 与末尾短自旋，消除 15.6ms 系统节拍抖动）。"""
    if ms <= 0:
        return
    deadline = time.perf_counter() + (ms / 1000.0)
    # 剩余超过 3ms 时让出时间片，最后 2ms 使用 perf_counter 精准对齐
    while True:
        rem = deadline - time.perf_counter()
        if rem <= 0:
            break
        if rem > 0.003:
            time.sleep(rem - 0.002)


class _HighResTimerScope:
    """Windows 下临时将系统多媒体时钟精度提升至 1ms 的上下文管理器（非 Windows 自动空操作）。"""

    def __enter__(self) -> "_HighResTimerScope":
        self._active = False
        if os.name == "nt":
            try:
                ctypes.windll.winmm.timeBeginPeriod(1)
                self._active = True
            except Exception:
                self._active = False
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._active and os.name == "nt":
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass


# ==============================================================================
# 方案 A：ADB 持久化底层触摸注入（后台运行不抢电脑鼠标）
# ==============================================================================


class AdbFastTouchInjector:
    """基于持久化 `adb shell` + `/dev/input/eventX` 的极速触摸注入引擎（方案 A）。"""

    def __init__(self, adb: AdbClient, profile: DeviceProfile) -> None:
        """初始化 ADB 高速触摸注入器。"""
        self.adb = adb
        self.profile = profile
        self.device_info: Optional[TouchDeviceInfo] = None
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._tracking_id: int = 100

    def probe_and_prepare(self) -> Tuple[bool, str]:
        """自动探测触屏设备节点、坐标范围、屏幕方向与写入权限，并预热持久化 `adb shell` 通道。"""
        with self._lock:
            self.close()
            try:
                out = self.adb._run_raw(["shell", "getevent", "-pl"], timeout_sec=8.0).decode(
                    "utf-8", errors="ignore"
                )
            except AdbError as exc:
                return False, f"读取安卓输入设备失败：{exc}"

            info = parse_getevent_touch_device(out)
            if info is None:
                return False, "未在 getevent -pl 中发现可用触摸屏节点（可改用方案 B：Win32 窗口连点）"

            # 读取当前屏幕旋转方向（MuMu 平板模式通常为 0，竖屏转横屏模拟器可能为 1 或 3）
            try:
                rot_out = self.adb._run_raw(
                    ["shell", "dumpsys input | grep SurfaceOrientation"],
                    timeout_sec=5.0,
                ).decode("utf-8", errors="ignore")
                info.surface_rotation = parse_surface_orientation(rot_out)
            except AdbError:
                info.surface_rotation = 0

            # 校验 `/dev/input/eventX` 写入权限（优先普通 shell，无权限时依次探测 su 0 / su -c）
            can_write = self._check_writable(info.device_path, su_mode="")
            if not can_write:
                for su_mode, enter_cmd in (("su0", "su 0"), ("su", "su")):
                    if self._check_writable(info.device_path, su_mode=su_mode):
                        info.use_su = True
                        info.su_enter_cmd = enter_cmd
                        can_write = True
                        break

            if not can_write:
                self.device_info = info
                return (
                    False,
                    f"已发现触摸节点 {info.device_path} ({info.name})，但当前模拟器无写入权限（未开 Root）。"
                    f"可在 MuMu 设置开启 Root，或直接切换【方案 B：Win32 窗口极速连点】免 Root 同样 <0.6 秒！",
                )

            self.device_info = info
            if not self._ensure_shell_open():
                return False, "启动持久化 adb shell 通道失败，请检查 ADB 连接状态"

            perm_note = "su Root" if info.use_su else "shell 直写"
            return (
                True,
                f"ADB 底层就绪：{info.device_path} ({info.name}) | 范围={info.max_x}×{info.max_y} | "
                f"协议={info.protocol} | 方向={info.surface_rotation * 90}° | 权限={perm_note}",
            )

    def _check_writable(self, dev_path: str, su_mode: str = "") -> bool:
        """检查目标输入节点是否具有写权限（兼容直写、su 0 与 su -c）。"""
        if su_mode == "su0":
            cmd_str = f"su 0 sh -c 'test -w {dev_path} && echo OK'"
        elif su_mode == "su":
            cmd_str = f"su -c 'test -w {dev_path} && echo OK'"
        else:
            cmd_str = f"test -w {dev_path} && echo OK"
        try:
            out = self.adb._run_raw(["shell", cmd_str], timeout_sec=4.0).decode("utf-8", errors="ignore")
            return "OK" in out
        except AdbError:
            return False

    def _ensure_shell_open(self) -> bool:
        """确保后台持久化 `adb shell` 进程存活，保证触发瞬间零进程拉起延迟。"""
        if self._proc is not None and self._proc.poll() is None and self._proc.stdin is not None:
            return True
        self.close()
        if self.device_info is None:
            return False
        cmd = [self.adb.adb_path]
        if self.adb.serial:
            cmd.extend(["-s", self.adb.serial])
        cmd.append("shell")
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creation_flags,
            )
            if self.device_info.use_su and self._proc.stdin is not None:
                self._proc.stdin.write(f"{self.device_info.su_enter_cmd}\n".encode("ascii"))
                self._proc.stdin.flush()
                time.sleep(0.08)
            return self._proc.poll() is None
        except Exception as exc:
            logger.warning("启动持久化 adb shell 异常: %s", exc)
            self.close()
            return False

    def _build_tap_shell_commands(self, raw_x: int, raw_y: int) -> Tuple[bytes, bytes]:
        """构造单次触摸按下 (DOWN) 与抬起 (UP) 的 `sendevent` 批处理命令。"""
        assert self.device_info is not None
        dev = self.device_info.device_path
        proto = self.device_info.protocol
        self._tracking_id = (self._tracking_id + 1) % 60000 + 10
        tid = self._tracking_id

        if proto == "mt_b":
            down = (
                f"sendevent {dev} {EV_ABS} {ABS_MT_SLOT} 0;"
                f"sendevent {dev} {EV_ABS} {ABS_MT_TRACKING_ID} {tid};"
                f"sendevent {dev} {EV_ABS} {ABS_MT_POSITION_X} {raw_x};"
                f"sendevent {dev} {EV_ABS} {ABS_MT_POSITION_Y} {raw_y};"
                f"sendevent {dev} {EV_ABS} {ABS_MT_TOUCH_MAJOR} 6;"
                f"sendevent {dev} {EV_KEY} {BTN_TOUCH} 1;"
                f"sendevent {dev} {EV_SYN} {SYN_REPORT} 0\n"
            )
            up = (
                f"sendevent {dev} {EV_ABS} {ABS_MT_TRACKING_ID} -1;"
                f"sendevent {dev} {EV_KEY} {BTN_TOUCH} 0;"
                f"sendevent {dev} {EV_SYN} {SYN_REPORT} 0\n"
            )
        elif proto == "mt_a":
            down = (
                f"sendevent {dev} {EV_ABS} {ABS_MT_POSITION_X} {raw_x};"
                f"sendevent {dev} {EV_ABS} {ABS_MT_POSITION_Y} {raw_y};"
                f"sendevent {dev} {EV_KEY} {BTN_TOUCH} 1;"
                f"sendevent {dev} {EV_SYN} {SYN_MT_REPORT} 0;"
                f"sendevent {dev} {EV_SYN} {SYN_REPORT} 0\n"
            )
            up = (
                f"sendevent {dev} {EV_KEY} {BTN_TOUCH} 0;"
                f"sendevent {dev} {EV_SYN} {SYN_MT_REPORT} 0;"
                f"sendevent {dev} {EV_SYN} {SYN_REPORT} 0\n"
            )
        else:
            down = (
                f"sendevent {dev} {EV_ABS} {ABS_X} {raw_x};"
                f"sendevent {dev} {EV_ABS} {ABS_Y} {raw_y};"
                f"sendevent {dev} {EV_KEY} {BTN_TOUCH} 1;"
                f"sendevent {dev} {EV_SYN} {SYN_REPORT} 0\n"
            )
            up = (
                f"sendevent {dev} {EV_KEY} {BTN_TOUCH} 0;"
                f"sendevent {dev} {EV_SYN} {SYN_REPORT} 0\n"
            )
        return down.encode("ascii"), up.encode("ascii")

    def execute_sequence(
        self,
        actions: List[TapAction],
        hold_ms: int = 16,
        gap_ms: int = 28,
        rotation_override: str = "auto",
    ) -> ExecutionResult:
        """通过持久化 `adb shell` 连续注入整套点击序列并精确计时。"""
        with self._lock:
            if self.device_info is None:
                ok, msg = self.probe_and_prepare()
                if not ok:
                    return ExecutionResult(ok=False, mode="adb", tap_count=0, elapsed_ms=0.0, detail=msg)
            if not self._ensure_shell_open() or self._proc is None or self._proc.stdin is None:
                return ExecutionResult(
                    ok=False, mode="adb", tap_count=0, elapsed_ms=0.0, detail="ADB 持久化通道未就绪"
                )

            # 步骤 1：提前预计算全部原始触控坐标与命令字节，避免触发循环内做多余字符串拼装
            assert self.device_info is not None
            compiled: List[Tuple[TapAction, bytes, bytes]] = []
            for act in actions:
                rx, ry = map_logical_to_raw_touch(
                    act.x,
                    act.y,
                    self.profile.screen_width,
                    self.profile.screen_height,
                    self.device_info,
                    rotation_override=rotation_override,
                )
                down_cmd, up_cmd = self._build_tap_shell_commands(rx, ry)
                compiled.append((act, down_cmd, up_cmd))

            # 步骤 2：高精度计时器驱动整组 DOWN -> hold -> UP -> gap 极速注入
            t0 = time.perf_counter()
            try:
                with _HighResTimerScope():
                    stdin = self._proc.stdin
                    for idx, (act, down_cmd, up_cmd) in enumerate(compiled):
                        if act.pre_delay_ms > 0:
                            _precise_sleep_ms(float(act.pre_delay_ms))
                        stdin.write(down_cmd)
                        stdin.flush()
                        _precise_sleep_ms(float(max(4, hold_ms)))
                        stdin.write(up_cmd)
                        stdin.flush()
                        if idx < len(compiled) - 1:
                            _precise_sleep_ms(float(max(4, gap_ms)))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return ExecutionResult(
                    ok=True,
                    mode="adb",
                    tap_count=len(compiled),
                    elapsed_ms=elapsed_ms,
                    detail=f"节点 {self.device_info.device_path} 注入成功",
                )
            except Exception as exc:
                self.close()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return ExecutionResult(
                    ok=False,
                    mode="adb",
                    tap_count=0,
                    elapsed_ms=elapsed_ms,
                    detail=f"ADB 注入异常（已断开通道，可重试或改用方案 B）：{exc}",
                )

    def close(self) -> None:
        """安全关闭后台持久化 `adb shell` 进程。"""
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(b"exit\n")
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


# ==============================================================================
# 方案 B：Windows 原生 SendInput 窗口极速连点（免 Root，任意模拟器必通）
# ==============================================================================


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]


INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000


def enable_windows_dpi_awareness() -> None:
    """启用 Windows Per-Monitor V2 DPI 感知，彻底消除 125%/150% 系统缩放造成的点击坐标漂移。"""
    if os.name != "nt":
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def is_vk_pressed(vk_code: int) -> bool:
    """检查指定 Windows 虚拟键当前是否处于按下状态（用于零依赖全局快捷键监听）。"""
    if os.name != "nt":
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(int(vk_code)) & 0x8000)
    except Exception:
        return False


def map_logical_to_screen(
    ax: int,
    ay: int,
    screen_w: int,
    screen_h: int,
    render_rect: Rect,
) -> Tuple[int, int]:
    """将 Android 逻辑坐标 (ax, ay) 线性映射到模拟器渲染区的 Windows 物理屏幕坐标 (sx, sy)。"""
    sx = int(round(render_rect.x1 + (float(ax) / max(1.0, float(screen_w))) * float(render_rect.width)))
    sy = int(round(render_rect.y1 + (float(ay) / max(1.0, float(screen_h))) * float(render_rect.height)))
    return sx, sy


def list_candidate_windows(preferred_keyword: str = "") -> List[Tuple[int, str, Rect]]:
    """枚举当前可见顶层窗口，按模拟器相关度排序返回 [(hwnd, title, rect), ...]。"""
    if os.name != "nt":
        return []
    user32 = ctypes.windll.user32
    results: List[Tuple[int, int, str, Rect]] = []
    pref_l = (preferred_keyword or "").strip().lower()
    emu_keywords = ("mumu", "植物大战僵尸", "pvz", "小米pvz", "雷电", "ldplayer", "夜神", "bluestacks")

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title:
            return True
        # 过滤掉极速连种工具自身的窗口，避免自己点自己
        if "极速连种" in title or "无尽挂机控制中心" in title:
            return True
        rc = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rc)):
            return True
        w, h = rc.right - rc.left, rc.bottom - rc.top
        if w < 300 or h < 200:
            return True

        tl = title.lower()
        score = 0
        if pref_l and pref_l in tl:
            score += 200
        if any(k in tl for k in emu_keywords):
            score += 100
        results.append((score, hwnd, title, Rect(rc.left, rc.top, rc.right, rc.bottom)))
        return True

    user32.EnumWindows(_enum_cb, 0)
    results.sort(key=lambda item: (-item[0], -(item[3].width * item[3].height)))
    return [(hwnd, title, rect) for _, hwnd, title, rect in results]


def resolve_emulator_render_rect(
    hwnd: int,
    expected_aspect: float = 16.0 / 9.0,
) -> Optional[Rect]:
    """自动定位模拟器窗口内部真正的游戏画面渲染区域（跳过顶部标签栏与右侧工具栏）。"""
    if os.name != "nt" or not hwnd:
        return None
    user32 = ctypes.windll.user32

    def _get_client_screen_rect(target_hwnd: int) -> Optional[Rect]:
        crc = wintypes.RECT()
        if not user32.GetClientRect(target_hwnd, ctypes.byref(crc)):
            return None
        w, h = crc.right - crc.left, crc.bottom - crc.top
        if w < 260 or h < 180:
            return None
        pt_tl = wintypes.POINT(crc.left, crc.top)
        pt_br = wintypes.POINT(crc.right, crc.bottom)
        user32.ClientToScreen(target_hwnd, ctypes.byref(pt_tl))
        user32.ClientToScreen(target_hwnd, ctypes.byref(pt_br))
        if pt_br.x <= pt_tl.x or pt_br.y <= pt_tl.y:
            return None
        return Rect(pt_tl.x, pt_tl.y, pt_br.x, pt_br.y)

    # 步骤 1：扫描全部可见子窗口，优先找最贴合目标宽高比（如 16:9）且面积最大的游戏渲染画布
    child_candidates: List[Tuple[float, int, Rect]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _child_cb(ch_hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(ch_hwnd):
            return True
        r = _get_client_screen_rect(ch_hwnd)
        if r is None or r.width < 320 or r.height < 180:
            return True
        ratio = r.width / float(max(1, r.height))
        diff = abs(ratio - expected_aspect) / max(0.1, expected_aspect)
        if diff <= 0.045:
            child_candidates.append((diff, -(r.width * r.height), r))
        return True

    user32.EnumChildWindows(hwnd, _child_cb, 0)
    if child_candidates:
        child_candidates.sort(key=lambda item: (item[0] > 0.015, item[1], item[0]))
        return child_candidates[0][2]

    # 步骤 2：若模拟器无独立子渲染句柄，则回退到顶层客户区；若顶部明显带标题栏且整体略偏高，按底对齐裁出 16:9
    top_rect = _get_client_screen_rect(hwnd)
    if top_rect is None:
        return None
    cur_ratio = top_rect.width / float(max(1, top_rect.height))
    if abs(cur_ratio - expected_aspect) / max(0.1, expected_aspect) <= 0.045:
        return top_rect
    # MuMu 12 无独立子窗时常见顶栏 36~44px（整体略高、宽恰等于画布宽），优先从底部向上取精确 16:9
    est_h = int(round(top_rect.width / max(0.1, expected_aspect)))
    if 0 < (top_rect.height - est_h) <= 72:
        return Rect(top_rect.x1, top_rect.y2 - est_h, top_rect.x2, top_rect.y2)
    return top_rect


class Win32FastClickInjector:
    """基于 Windows 原生 `SendInput` 的窗口极速连点引擎（方案 B，免 Root、支持多显示器与 DPI 缩放）。"""

    def __init__(self, profile: DeviceProfile) -> None:
        """初始化 Win32 高速连点引擎。"""
        self.profile = profile
        self.target_hwnd: int = 0
        self.target_title: str = ""
        self.render_rect: Optional[Rect] = None
        self._lock = threading.Lock()

    def lock_window(
        self,
        hwnd: Optional[int] = None,
        keyword: str = "",
        custom_rect: Optional[List[int]] = None,
    ) -> Tuple[bool, str]:
        """定位并锁定目标模拟器窗口与游戏画面物理像素区域。"""
        if os.name != "nt":
            return False, "方案 B 仅支持 Windows 系统"

        with self._lock:
            expected_aspect = self.profile.screen_width / float(max(1, self.profile.screen_height))
            if custom_rect and len(custom_rect) == 4 and custom_rect[2] > custom_rect[0] and custom_rect[3] > custom_rect[1]:
                self.render_rect = Rect(custom_rect[0], custom_rect[1], custom_rect[2], custom_rect[3])
                if hwnd:
                    self.target_hwnd = int(hwnd)
                return (
                    True,
                    f"已使用自定义游戏区域：{self.render_rect.width}×{self.render_rect.height} "
                    f"@({self.render_rect.x1}, {self.render_rect.y1})",
                )

            cands = list_candidate_windows(preferred_keyword=keyword)
            chosen: Optional[Tuple[int, str, Rect]] = None
            if hwnd:
                for h, t, r in cands:
                    if h == int(hwnd):
                        chosen = (h, t, r)
                        break
            if chosen is None and cands:
                chosen = cands[0]
            if chosen is None:
                return False, "未找到可见的 MuMu/模拟器窗口，请确认模拟器未最小化"

            ch_hwnd, ch_title, _ = chosen
            r_rect = resolve_emulator_render_rect(ch_hwnd, expected_aspect=expected_aspect)
            if r_rect is None:
                return False, f"无法读取窗口 [{ch_title}] 的画面区域，请确认窗口未最小化"

            self.target_hwnd = ch_hwnd
            self.target_title = ch_title
            self.render_rect = r_rect
            return (
                True,
                f"已锁定窗口 [{ch_title}] 渲染区：{r_rect.width}×{r_rect.height} @({r_rect.x1}, {r_rect.y1})",
            )

    @staticmethod
    def _send_mouse_event(flags: int, abs_x: int = 0, abs_y: int = 0) -> None:
        """发送单条 Win32 SendInput 鼠标事件。"""
        inp = _INPUT()
        inp.type = INPUT_MOUSE
        inp.union.mi = _MOUSEINPUT(
            dx=abs_x,
            dy=abs_y,
            mouseData=0,
            dwFlags=flags,
            time=0,
            dwExtraInfo=0,
        )
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

    def execute_sequence(
        self,
        actions: List[TapAction],
        hold_ms: int = 16,
        gap_ms: int = 28,
        hwnd: Optional[int] = None,
        keyword: str = "",
        custom_rect: Optional[List[int]] = None,
    ) -> ExecutionResult:
        """执行全套高速连点并在完成后自动把鼠标归位到原位置。"""
        if os.name != "nt":
            return ExecutionResult(ok=False, mode="win32", tap_count=0, elapsed_ms=0.0, detail="仅支持 Windows")

        # 每次执行前实时刷新窗口位置（防止用户拖动了模拟器窗口导致偏移）
        ok_lock, lock_msg = self.lock_window(
            hwnd=hwnd or (self.target_hwnd or None),
            keyword=keyword,
            custom_rect=custom_rect,
        )
        if not ok_lock or self.render_rect is None:
            return ExecutionResult(ok=False, mode="win32", tap_count=0, elapsed_ms=0.0, detail=lock_msg)

        with self._lock:
            user32 = ctypes.windll.user32
            # 读取多显示器虚拟桌面范围，确保双屏/副屏也能精准点击
            v_left = int(user32.GetSystemMetrics(76))  # SM_XVIRTUALSCREEN
            v_top = int(user32.GetSystemMetrics(77))  # SM_YVIRTUALSCREEN
            v_width = max(1, int(user32.GetSystemMetrics(78)))  # SM_CXVIRTUALSCREEN
            v_height = max(1, int(user32.GetSystemMetrics(79)))  # SM_CYVIRTUALSCREEN

            # 预计算全部绝对坐标（0~65535）
            mapped_pts: List[Tuple[TapAction, int, int]] = []
            for act in actions:
                sx, sy = map_logical_to_screen(
                    act.x,
                    act.y,
                    self.profile.screen_width,
                    self.profile.screen_height,
                    self.render_rect,
                )
                abs_x = int(round((sx - v_left) * 65535.0 / max(1, v_width - 1)))
                abs_y = int(round((sy - v_top) * 65535.0 / max(1, v_height - 1)))
                mapped_pts.append((act, max(0, min(65535, abs_x)), max(0, min(65535, abs_y))))

            # 记录执行前鼠标位置，执行结束后原样归位
            orig_pt = wintypes.POINT()
            has_orig = bool(user32.GetCursorPos(ctypes.byref(orig_pt)))

            # 若模拟器窗口未置前，先轻柔激活以便立刻接收点击
            if self.target_hwnd:
                try:
                    if user32.IsIconic(self.target_hwnd):
                        user32.ShowWindow(self.target_hwnd, 9)  # SW_RESTORE
                    if user32.GetForegroundWindow() != self.target_hwnd:
                        user32.SetForegroundWindow(self.target_hwnd)
                        _precise_sleep_ms(18.0)
                except Exception:
                    pass

            t0 = time.perf_counter()
            move_flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
            try:
                with _HighResTimerScope():
                    for idx, (act, ax, ay) in enumerate(mapped_pts):
                        if act.pre_delay_ms > 0:
                            _precise_sleep_ms(float(act.pre_delay_ms))
                        self._send_mouse_event(move_flags, ax, ay)
                        _precise_sleep_ms(4.0)
                        self._send_mouse_event(MOUSEEVENTF_LEFTDOWN)
                        _precise_sleep_ms(float(max(4, hold_ms)))
                        self._send_mouse_event(MOUSEEVENTF_LEFTUP)
                        if idx < len(mapped_pts) - 1:
                            _precise_sleep_ms(float(max(4, gap_ms)))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return ExecutionResult(
                    ok=True,
                    mode="win32",
                    tap_count=len(mapped_pts),
                    elapsed_ms=elapsed_ms,
                    detail=f"窗口 [{self.target_title or '自定义区'}] {self.render_rect.width}×{self.render_rect.height}",
                )
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return ExecutionResult(
                    ok=False,
                    mode="win32",
                    tap_count=0,
                    elapsed_ms=elapsed_ms,
                    detail=f"Win32 连点异常：{exc}",
                )
            finally:
                if has_orig:
                    try:
                        user32.SetCursorPos(orig_pt.x, orig_pt.y)
                    except Exception:
                        pass
