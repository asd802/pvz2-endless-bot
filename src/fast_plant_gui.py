"""《植物大战僵尸2》极速连种开局悬浮控制窗（脚本 3，独立模块，不影响无尽与刷盆栽）。

核心能力：
1. 复用已校准的设备 Profile（5×9 草坪网格、左侧/顶部卡槽、开始战斗按钮坐标）；
2. 同时内置双引擎供实时切换对比：
   - 方案 A：ADB 持久化底层触摸注入（/dev/input/eventX，后台不抢鼠标，需 Root）
   - 方案 B：Win32 原生 SendInput 窗口极速连点（免 Root，自动锁定 MuMu 16:9 画面，点完鼠标自动归位）
3. 支持 1 秒内完成指定列 5 棵植物连种 + 立刻点击「开始游戏」，全局快捷键（默认 F8）一键触发并精确播报实测耗时（ms）。
"""

from __future__ import annotations

import logging
import queue
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Dict, List, Optional, Tuple

from src.adb_client import AdbClient, AdbError
from src.config import (
    DeviceProfile,
    get_project_root,
    list_endless_profiles,
    load_app_config,
    load_device_profile,
)
from src.fast_input import (
    HOTKEY_VK_MAP,
    AdbFastTouchInjector,
    ExecutionResult,
    FastPlantConfig,
    TapAction,
    Win32FastClickInjector,
    build_fast_plant_sequence,
    enable_windows_dpi_awareness,
    estimate_sequence_ms,
    is_vk_pressed,
    list_candidate_windows,
    load_fast_plant_config,
    resolve_start_button_point,
    save_fast_plant_config,
)
from src.ui_helpers import select_point_chinese

logger = logging.getLogger(__name__)


class FastPlantApp:
    """极速连种开局可视化悬浮窗（支持双方案热切、毫秒级参数调节与全局快捷键触发）。"""

    def __init__(self, config_path: Path, initial_profile: str = "") -> None:
        """初始化配置、设备 Profile、双引擎实例并构建精简悬浮界面。"""
        enable_windows_dpi_awareness()

        self.root_dir: Path = get_project_root()
        self.config_path: Path = config_path
        self.app_cfg: Dict[str, object] = load_app_config(config_path) if config_path.is_file() else {}
        self.profile_name: str = self._resolve_initial_profile(initial_profile)
        self.profile: DeviceProfile = load_device_profile(self.profile_name, scope="endless", root=self.root_dir)
        self.cfg: FastPlantConfig = load_fast_plant_config(self.profile_name, root=self.root_dir)

        # 运行期对象：按需连接 ADB 客户端、方案 A 注入器、方案 B 窗口连点器
        self._adb: Optional[AdbClient] = None
        self._adb_injector: Optional[AdbFastTouchInjector] = None
        self._win32_injector: Win32FastClickInjector = Win32FastClickInjector(self.profile)
        self._window_choices: List[Tuple[int, str]] = []

        # 防重入执行标志与主线程日志/状态队列
        self._busy_lock = threading.Lock()
        self._is_running_burst: bool = False
        self._ui_queue: "queue.Queue[Tuple[str, object]]" = queue.Queue()
        self._hotkey_was_down: bool = False
        self._loading_ui: bool = True

        self.root = tk.Tk()
        self.root.title(f"植物大战僵尸2 极速连种开局 [{self.profile_name}]")
        self.root.configure(bg="#1A1F26")
        self.root.geometry("560x690")
        self.root.minsize(520, 620)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._init_styles()
        self._build_ui()
        self._apply_cfg_to_ui()
        self._loading_ui = False

        self._refresh_window_list(quiet=True)
        self._refresh_estimate_banner()
        self._append_log(
            f"已加载设备 Profile [{self.profile_name}] ({self.profile.screen_width}×{self.profile.screen_height}, "
            f"{self.profile.seed_slot_count}卡槽) | 默认快捷键 [{self.cfg.hotkey}]"
        )

        # 启动界面队列轮询与 25ms 全局快捷键监听
        self.root.after(40, self._poll_ui_queue)
        self.root.after(25, self._poll_global_hotkey)

    def _resolve_initial_profile(self, initial_profile: str) -> str:
        """按命令行参数 > config.yaml > 已校准 Profile 列表优先级确定默认设备名。"""
        if initial_profile and initial_profile.strip():
            return initial_profile.strip()
        bot_cfg = self.app_cfg.get("bot", {}) if isinstance(self.app_cfg, dict) else {}
        if isinstance(bot_cfg, dict):
            pn = str(bot_cfg.get("profile_name", "")).strip()
            if pn and pn != "default_1280x720":
                return pn
        profiles = list_endless_profiles(self.root_dir)
        if profiles:
            return profiles[0]
        return "default_1280x720"

    def _init_styles(self) -> None:
        """配置暗色 ttk 主题样式，与无尽控制中心视觉一致。"""
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Dark.TLabelframe", background="#222831", foreground="#90CAF9", bordercolor="#37474F")
        style.configure("Dark.TLabelframe.Label", background="#222831", foreground="#90CAF9", font=("Microsoft YaHei UI", 9, "bold"))
        style.configure("TCombobox", fieldbackground="#2B323C", background="#37474F", foreground="#ECEFF1")

    def _build_ui(self) -> None:
        """构建极速连种开局可视化窗口。"""
        # 顶栏：标题、Profile 提示与置顶开关
        top = tk.Frame(self.root, bg="#14181E", padx=10, pady=8)
        top.pack(fill="x")
        tk.Label(
            top,
            text=f"⚡ 极速连种开局工具  |  设备: {self.profile_name}",
            bg="#14181E",
            fg="#80CBC4",
            font=("Microsoft YaHei UI", 10, "bold"),
        ).pack(side="left")

        self.var_topmost = tk.BooleanVar(value=True)
        tk.Checkbutton(
            top,
            text="窗口置顶",
            variable=self.var_topmost,
            command=self._on_topmost_changed,
            bg="#14181E",
            fg="#FFD54F",
            selectcolor="#1A1F26",
            activebackground="#14181E",
            font=("Microsoft YaHei UI", 9),
        ).pack(side="right")

        body = tk.Frame(self.root, bg="#1A1F26", padx=10, pady=8)
        body.pack(fill="both", expand=True)

        # 1. 双引擎方案切换区
        grp_eng = ttk.LabelFrame(body, text="1. 点击引擎方案（双方案实时切换对比）", style="Dark.TLabelframe", padding=8)
        grp_eng.pack(fill="x", pady=(0, 8))

        self.var_mode = tk.StringVar(value="win32")
        r1 = tk.Frame(grp_eng, bg="#222831")
        r1.pack(fill="x", pady=1)
        tk.Radiobutton(
            r1,
            text="方案 A：ADB 持久化底层触摸注入（/dev/input/eventX，后台不抢鼠标，需模拟器 Root）",
            variable=self.var_mode,
            value="adb",
            command=self._on_param_changed,
            bg="#222831",
            fg="#81D4FA",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8, "bold"),
        ).pack(side="left", anchor="w")

        r2 = tk.Frame(grp_eng, bg="#222831")
        r2.pack(fill="x", pady=1)
        tk.Radiobutton(
            r2,
            text="方案 B：Win32 原生窗口极速连点（SendInput，免 Root，点完自动归位鼠标，最稳）",
            variable=self.var_mode,
            value="win32",
            command=self._on_param_changed,
            bg="#222831",
            fg="#A5D6A7",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8, "bold"),
        ).pack(side="left", anchor="w")

        # 方案 A 参数行（方向映射 + 检测连接）
        adb_row = tk.Frame(grp_eng, bg="#222831")
        adb_row.pack(fill="x", pady=(4, 2))
        tk.Label(adb_row, text="方案A方向:", bg="#222831", fg="#B0BEC5", font=("Microsoft YaHei UI", 8)).pack(side="left")
        self.var_adb_rot = tk.StringVar(value="auto")
        cmb_rot = ttk.Combobox(
            adb_row,
            textvariable=self.var_adb_rot,
            state="readonly",
            width=7,
            values=["auto", "0", "90", "180", "270"],
        )
        cmb_rot.pack(side="left", padx=(4, 8))
        cmb_rot.bind("<<ComboboxSelected>>", lambda _e: self._on_param_changed())
        self._btn(adb_row, "🔌 探测/预热 ADB 通道", self._cmd_probe_adb, "#0277BD").pack(side="left", padx=2)

        # 方案 B 参数行（模拟器窗口选择 + 刷新 + 锁定检测）
        win_row = tk.Frame(grp_eng, bg="#222831")
        win_row.pack(fill="x", pady=(2, 2))
        tk.Label(win_row, text="方案B窗口:", bg="#222831", fg="#B0BEC5", font=("Microsoft YaHei UI", 8)).pack(side="left")
        self.var_win_choice = tk.StringVar(value="")
        self.cmb_win = ttk.Combobox(win_row, textvariable=self.var_win_choice, state="readonly", width=34)
        self.cmb_win.pack(side="left", padx=(4, 4), fill="x", expand=True)
        self.cmb_win.bind("<<ComboboxSelected>>", lambda _e: self._on_window_selected())
        self._btn(win_row, "🔄 刷新", self._refresh_window_list, "#455A64").pack(side="left", padx=2)
        self._btn(win_row, "🔍 检测画面区", self._cmd_probe_win32, "#2E7D32").pack(side="left", padx=2)

        self.lbl_engine_status = tk.Label(
            grp_eng,
            text="引擎状态：尚未检测（首次触发会自动初始化，也可先点上方按钮预热验证）",
            bg="#222831",
            fg="#FFE082",
            font=("Microsoft YaHei UI", 8),
            wraplength=510,
            justify="left",
        )
        self.lbl_engine_status.pack(anchor="w", pady=(4, 0))

        # 2. 植物卡槽与目标列选择区
        grp_target = ttk.LabelFrame(body, text="2. 选定植物卡槽、目标列与开始按钮", style="Dark.TLabelframe", padding=8)
        grp_target.pack(fill="x", pady=(0, 8))

        # 卡槽快捷按钮组（#1 ~ #N）
        slot_row = tk.Frame(grp_target, bg="#222831")
        slot_row.pack(fill="x", pady=(0, 4))
        tk.Label(slot_row, text="植物卡槽:", bg="#222831", fg="#ECEFF1", font=("Microsoft YaHei UI", 8, "bold")).pack(side="left", padx=(0, 6))
        self.var_slot = tk.IntVar(value=1)
        self._slot_btns: Dict[int, tk.Button] = {}
        for s in range(1, self.profile.seed_slot_count + 1):
            b = tk.Button(
                slot_row,
                text=f"#{s}",
                width=3,
                relief="flat",
                cursor="hand2",
                font=("Microsoft YaHei UI", 8, "bold"),
                command=lambda sn=s: self._select_slot(sn),
            )
            b.pack(side="left", padx=2)
            self._slot_btns[s] = b

        # 目标列快捷按钮组（1列 ~ 9列）
        col_row = tk.Frame(grp_target, bg="#222831")
        col_row.pack(fill="x", pady=(0, 4))
        tk.Label(col_row, text="目标列号:", bg="#222831", fg="#ECEFF1", font=("Microsoft YaHei UI", 8, "bold")).pack(side="left", padx=(0, 6))
        self.var_col = tk.IntVar(value=4)
        self._col_btns: Dict[int, tk.Button] = {}
        for c in range(1, 10):
            b = tk.Button(
                col_row,
                text=f"{c}列",
                width=3,
                relief="flat",
                cursor="hand2",
                font=("Microsoft YaHei UI", 8, "bold"),
                command=lambda cn=c: self._select_col(cn),
            )
            b.pack(side="left", padx=2)
            self._col_btns[c] = b

        # 行勾选与方向
        rows_row = tk.Frame(grp_target, bg="#222831")
        rows_row.pack(fill="x", pady=(2, 4))
        tk.Label(rows_row, text="种植行:", bg="#222831", fg="#ECEFF1", font=("Microsoft YaHei UI", 8)).pack(side="left", padx=(0, 6))
        self.var_rows: Dict[int, tk.BooleanVar] = {}
        for r in range(1, 6):
            v = tk.BooleanVar(value=True)
            self.var_rows[r] = v
            tk.Checkbutton(
                rows_row,
                text=f"{r}行",
                variable=v,
                command=self._on_param_changed,
                bg="#222831",
                fg="#CFD8DC",
                selectcolor="#1A1F26",
                activebackground="#222831",
                font=("Microsoft YaHei UI", 8),
            ).pack(side="left", padx=2)
        self.var_reverse = tk.BooleanVar(value=False)
        tk.Checkbutton(
            rows_row,
            text="5→1从下往上种",
            variable=self.var_reverse,
            command=self._on_param_changed,
            bg="#222831",
            fg="#FFCC80",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8),
        ).pack(side="right")

        # 开始游戏按钮设置
        start_row = tk.Frame(grp_target, bg="#222831")
        start_row.pack(fill="x", pady=(2, 0))
        self.var_click_start = tk.BooleanVar(value=True)
        tk.Checkbutton(
            start_row,
            text="种完立刻点【开始游戏】",
            variable=self.var_click_start,
            command=self._on_param_changed,
            bg="#222831",
            fg="#A5D6A7",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8, "bold"),
        ).pack(side="left")
        self._btn(start_row, "🎯 截屏点选开始按钮", self._cmd_pick_start_button, "#6A1B9A").pack(side="right", padx=2)
        self._btn(start_row, "恢复默认", self._cmd_clear_custom_start_button, "#546E7A").pack(side="right", padx=2)

        self.lbl_start_pt = tk.Label(
            grp_target,
            text="",
            bg="#222831",
            fg="#B0BEC5",
            font=("Microsoft YaHei UI", 8),
        )
        self.lbl_start_pt.pack(anchor="w", pady=(2, 0))

        # 3. 毫秒节奏与全局快捷键
        grp_speed = ttk.LabelFrame(body, text="3. 极速节奏与全局快捷键（控制总耗时 < 1 秒）", style="Dark.TLabelframe", padding=8)
        grp_speed.pack(fill="x", pady=(0, 8))

        sp_row = tk.Frame(grp_speed, bg="#222831")
        sp_row.pack(fill="x", pady=2)

        self.var_hold_ms = tk.IntVar(value=16)
        self.var_gap_ms = tk.IntVar(value=28)
        self.var_start_delay_ms = tk.IntVar(value=40)
        self.var_hotkey = tk.StringVar(value="F8")

        for lbl_t, var, lo, hi in (
            ("按下(ms):", self.var_hold_ms, 5, 120),
            ("间隔(ms):", self.var_gap_ms, 5, 200),
            ("开始前缓冲(ms):", self.var_start_delay_ms, 0, 500),
        ):
            tk.Label(sp_row, text=lbl_t, bg="#222831", fg="#ECEFF1", font=("Microsoft YaHei UI", 8)).pack(side="left", padx=(0, 2))
            sb = tk.Spinbox(sp_row, from_=lo, to=hi, width=4, textvariable=var, command=self._on_param_changed)
            sb.pack(side="left", padx=(0, 10))
            var.trace_add("write", lambda *_a: (not self._loading_ui) and self._on_param_changed())

        tk.Label(sp_row, text="快捷键:", bg="#222831", fg="#FFD54F", font=("Microsoft YaHei UI", 8, "bold")).pack(side="left")
        cmb_hk = ttk.Combobox(
            sp_row,
            textvariable=self.var_hotkey,
            state="readonly",
            width=5,
            values=list(HOTKEY_VK_MAP.keys()),
        )
        cmb_hk.pack(side="left", padx=(4, 0))
        cmb_hk.bind("<<ComboboxSelected>>", lambda _e: self._on_param_changed())

        self.lbl_estimate = tk.Label(
            grp_speed,
            text="",
            bg="#222831",
            fg="#80CBC4",
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        self.lbl_estimate.pack(anchor="w", pady=(4, 0))

        # 4. 主执行操作按钮区
        act_row = tk.Frame(body, bg="#1A1F26")
        act_row.pack(fill="x", pady=(0, 8))
        self.btn_fire = tk.Button(
            act_row,
            text="⚡ 立即极速连种 + 开始 [F8]",
            command=self._cmd_trigger_fast_plant,
            bg="#00897B",
            fg="#FFFFFF",
            activebackground="#00695C",
            relief="flat",
            cursor="hand2",
            font=("Microsoft YaHei UI", 11, "bold"),
            pady=8,
        )
        self.btn_fire.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self._btn(act_row, "🧪 单点测试(中心格)", self._cmd_test_single_tap, "#1565C0", pady=8).pack(side="left", padx=2)
        self._btn(act_row, "♻ 恢复默认", self._cmd_reset_defaults, "#546E7A", pady=8).pack(side="left", padx=2)

        # 5. 实测毫秒耗时日志区
        grp_log = ttk.LabelFrame(body, text="实测耗时与诊断日志（方便对比方案 A / 方案 B 速度与稳定性）", style="Dark.TLabelframe", padding=6)
        grp_log.pack(fill="both", expand=True)

        log_scroll = tk.Scrollbar(grp_log)
        log_scroll.pack(side="right", fill="y")
        self.txt_log = tk.Text(
            grp_log,
            height=9,
            bg="#11161C",
            fg="#CFD8DC",
            insertbackground="#FFFFFF",
            font=("Consolas", 9),
            yscrollcommand=log_scroll.set,
            state="disabled",
            wrap="word",
        )
        self.txt_log.pack(fill="both", expand=True)
        log_scroll.config(command=self.txt_log.yview)

    def _btn(
        self,
        parent: tk.Widget,
        text: str,
        cmd: object,
        bg: str,
        pady: int = 3,
    ) -> tk.Button:
        """创建统一风格的暗色按钮。"""
        return tk.Button(
            parent,
            text=text,
            command=cmd,  # type: ignore[arg-type]
            bg=bg,
            fg="#FFFFFF",
            relief="flat",
            cursor="hand2",
            font=("Microsoft YaHei UI", 8, "bold"),
            padx=8,
            pady=pady,
        )

    def _apply_cfg_to_ui(self) -> None:
        """将持久化配置回显到全部界面控件。"""
        self.var_mode.set(self.cfg.mode)
        self.var_adb_rot.set(self.cfg.adb_rotation)
        self.var_slot.set(min(self.cfg.slot_index, self.profile.seed_slot_count))
        self.var_col.set(self.cfg.column_index)
        for r, var in self.var_rows.items():
            var.set(r in self.cfg.rows)
        self.var_reverse.set(self.cfg.reverse_order)
        self.var_click_start.set(self.cfg.click_start_after)
        self.var_hold_ms.set(self.cfg.hold_ms)
        self.var_gap_ms.set(self.cfg.gap_ms)
        self.var_start_delay_ms.set(self.cfg.start_delay_ms)
        self.var_hotkey.set(self.cfg.hotkey)
        self.var_topmost.set(self.cfg.always_on_top)
        self._on_topmost_changed()
        self._refresh_toggle_button_styles()
        self._refresh_start_point_label()

    def _collect_ui_to_cfg(self) -> None:
        """读取界面表单写回 FastPlantConfig 并原子落盘。"""
        try:
            hold_ms = max(5, min(120, int(self.var_hold_ms.get())))
            gap_ms = max(5, min(200, int(self.var_gap_ms.get())))
            start_delay_ms = max(0, min(500, int(self.var_start_delay_ms.get())))
        except (tk.TclError, ValueError):
            return

        self.cfg.mode = self.var_mode.get()
        self.cfg.adb_rotation = self.var_adb_rot.get()
        self.cfg.slot_index = int(self.var_slot.get())
        self.cfg.column_index = int(self.var_col.get())
        self.cfg.rows = [r for r, v in sorted(self.var_rows.items()) if v.get()]
        self.cfg.reverse_order = bool(self.var_reverse.get())
        self.cfg.click_start_after = bool(self.var_click_start.get())
        self.cfg.hold_ms = hold_ms
        self.cfg.gap_ms = gap_ms
        self.cfg.start_delay_ms = start_delay_ms
        self.cfg.hotkey = self.var_hotkey.get()
        self.cfg.always_on_top = bool(self.var_topmost.get())
        try:
            save_fast_plant_config(self.profile_name, self.cfg, root=self.root_dir)
        except Exception as exc:
            logger.warning("保存极速连种配置失败: %s", exc)

    def _refresh_toggle_button_styles(self) -> None:
        """刷新卡槽按钮和目标列按钮的高亮选中色。"""
        sel_slot = int(self.var_slot.get())
        for s, btn in self._slot_btns.items():
            btn.config(
                bg="#00897B" if s == sel_slot else "#37474F",
                fg="#FFFFFF" if s == sel_slot else "#CFD8DC",
            )
        sel_col = int(self.var_col.get())
        for c, btn in self._col_btns.items():
            btn.config(
                bg="#1976D2" if c == sel_col else "#37474F",
                fg="#FFFFFF" if c == sel_col else "#CFD8DC",
            )

    def _refresh_start_point_label(self) -> None:
        """刷新开始游戏按钮坐标来源提示。"""
        resolved = resolve_start_button_point(self.profile, self.cfg)
        if resolved is None:
            self.lbl_start_pt.config(
                text="开始按钮坐标：未配置（请点右侧【🎯 截屏点选开始按钮】标定一次）",
                fg="#FF8A80",
            )
        else:
            sx, sy, src = resolved
            self.lbl_start_pt.config(text=f"开始按钮坐标：({sx}, {sy})  [来源: {src}]", fg="#B0BEC5")

    def _refresh_estimate_banner(self) -> None:
        """实时计算预计总耗时与总点击次数，并在超过 1 秒时给出橙色提示。"""
        actions, err = build_fast_plant_sequence(self.profile, self.cfg)
        hk = self.cfg.hotkey
        if err:
            self.lbl_estimate.config(text=f"⚠ {err}", fg="#FF8A80")
            self.btn_fire.config(text=f"⚡ 立即极速连种 + 开始 [{hk}]")
            return
        est_ms = estimate_sequence_ms(actions, self.cfg.hold_ms, self.cfg.gap_ms, self.cfg.mode)
        mode_cn = "方案A·ADB底层" if self.cfg.mode == "adb" else "方案B·Win32窗口"
        plant_cnt = len(self.cfg.rows)
        ok_sub_sec = est_ms < 1000.0
        tag = "✅ 满足 < 1 秒" if ok_sub_sec else "⚠ 预计超过 1 秒（可调小按下/间隔毫秒）"
        self.lbl_estimate.config(
            text=f"[{mode_cn}] 预计总耗时约 {est_ms / 1000.0:.2f} 秒 ({est_ms:.0f} ms) | 种 {plant_cnt} 棵"
            f"{' + 开始' if self.cfg.click_start_after else ''} (共 {len(actions)} 次点击) | {tag}",
            fg="#80CBC4" if ok_sub_sec else "#FFB74D",
        )
        self.btn_fire.config(
            text=f"⚡ 极速种 #{self.cfg.slot_index} → 第{self.cfg.column_index}列({plant_cnt}棵)"
            f"{'+开始' if self.cfg.click_start_after else ''} [{hk}]"
        )

    def _select_slot(self, slot_num: int) -> None:
        """切换目标植物卡槽并即时保存。"""
        self.var_slot.set(slot_num)
        self._refresh_toggle_button_styles()
        self._on_param_changed()

    def _select_col(self, col_num: int) -> None:
        """切换目标种植列并即时保存。"""
        self.var_col.set(col_num)
        self._refresh_toggle_button_styles()
        self._on_param_changed()

    def _on_topmost_changed(self) -> None:
        """切换窗口是否置顶并即时保存。"""
        try:
            self.root.attributes("-topmost", bool(self.var_topmost.get()))
        except Exception:
            pass
        if not self._loading_ui:
            self._collect_ui_to_cfg()

    def _on_param_changed(self) -> None:
        """任意参数修改后立即保存并刷新预计总耗时。"""
        if self._loading_ui:
            return
        self._collect_ui_to_cfg()
        self._refresh_start_point_label()
        self._refresh_estimate_banner()

    def _get_or_connect_adb(self) -> AdbClient:
        """懒加载并连接 ADB 设备（复用 config.yaml 中的 ADB 路径与设备序列号）。"""
        if self._adb is not None:
            return self._adb
        adb_cfg = self.app_cfg.get("adb", {}) if isinstance(self.app_cfg, dict) else {}
        if not isinstance(adb_cfg, dict):
            adb_cfg = {}
        client = AdbClient(
            adb_path=str(adb_cfg.get("adb_path", "adb")),
            serial=str(adb_cfg.get("serial", "")),
            mode=str(adb_cfg.get("mode", "auto")),
            auto_connect_targets=list(adb_cfg.get("auto_connect_targets", ["127.0.0.1:16384", "127.0.0.1:7555"])),
            tap_jitter_px=0,
            action_delay_range=(0.0, 0.0),
            keep_screen_on=False,
        )
        client.connect_and_select(interactive=False)
        self._adb = client
        self._adb_injector = AdbFastTouchInjector(client, self.profile)
        return client

    def _refresh_window_list(self, quiet: bool = False) -> None:
        """刷新方案 B 可选的 Windows 模拟器窗口列表。"""
        cands = list_candidate_windows(preferred_keyword=self.cfg.win32_window_keyword)
        self._window_choices = [(hwnd, f"{title}  [{rect.width}×{rect.height}]") for hwnd, title, rect in cands]
        labels = [label for _, label in self._window_choices]
        self.cmb_win["values"] = labels
        if labels:
            self.var_win_choice.set(labels[0])
            if not quiet:
                self._append_log(f"[方案B] 已刷新窗口列表（共 {len(labels)} 个），默认选中: {labels[0]}")
        elif not quiet:
            self._append_log("[方案B] 未发现可见模拟器窗口，请确认 MuMu 模拟器已打开且未最小化")

    def _get_selected_hwnd(self) -> Optional[int]:
        """返回方案 B 下拉框当前选中的窗口句柄。"""
        cur = self.var_win_choice.get()
        for hwnd, label in self._window_choices:
            if label == cur:
                return hwnd
        return self._window_choices[0][0] if self._window_choices else None

    def _on_window_selected(self) -> None:
        """用户手动切换目标窗口时记住关键词并即时检测渲染区。"""
        cur = self.var_win_choice.get()
        if cur:
            self.cfg.win32_window_keyword = cur.split("  [")[0].strip()
            self._collect_ui_to_cfg()
        self._cmd_probe_win32()

    def _cmd_probe_adb(self) -> None:
        """后台探测方案 A（ADB 底层触摸设备与 Root/写入权限）并预热持久通道。"""
        self._append_log("[方案A] 正在探测 ADB 触摸设备与写入权限...")

        def _worker() -> None:
            try:
                self._get_or_connect_adb()
                assert self._adb_injector is not None
                ok, msg = self._adb_injector.probe_and_prepare()
                self._ui_queue.put(("status", (ok, f"方案 A：{msg}")))
                self._ui_queue.put(("log", f"[方案A] {'✅ ' if ok else '⚠ '}{msg}"))
            except Exception as exc:
                self._ui_queue.put(("status", (False, f"方案 A 连接失败：{exc}")))
                self._ui_queue.put(("log", f"[方案A] ❌ 连接/探测失败：{exc}"))

        threading.Thread(target=_worker, daemon=True).start()

    def _cmd_probe_win32(self) -> None:
        """检测方案 B 当前锁定模拟器窗口的游戏渲染区域。"""
        hwnd = self._get_selected_hwnd()
        ok, msg = self._win32_injector.lock_window(
            hwnd=hwnd,
            keyword=self.cfg.win32_window_keyword,
            custom_rect=self.cfg.custom_render_rect or None,
        )
        self._set_engine_status(ok, f"方案 B：{msg}")
        self._append_log(f"[方案B] {'✅ ' if ok else '⚠ '}{msg}")

    def _cmd_pick_start_button(self) -> None:
        """通过 ADB 抓取当前游戏画面，弹出中文单点窗口自定义「开始游戏」按钮坐标。"""
        try:
            adb = self._get_or_connect_adb()
            frame = adb.screencap()
        except Exception as exc:
            messagebox.showerror("截屏失败", f"连接 ADB 截取游戏画面失败：{exc}", parent=self.root)
            return

        pt = select_point_chinese(
            frame=frame,
            window_title="标定【开始游戏】按钮位置",
            step_hint="请用鼠标左键点击游戏画面中的【开始战斗 / 一起摇滚吧 / 开始游戏】按钮中心，然后点确认保存",
            allow_skip=True,
        )
        if pt is None:
            return
        self.cfg.start_button_x = int(pt.x)
        self.cfg.start_button_y = int(pt.y)
        self._collect_ui_to_cfg()
        self._refresh_start_point_label()
        self._refresh_estimate_banner()
        self._append_log(f"已标定自定义【开始游戏】按钮坐标 -> ({pt.x}, {pt.y})")

    def _cmd_clear_custom_start_button(self) -> None:
        """清除自定义开始按钮坐标，恢复复用 Profile 默认坐标（带二次确认）。"""
        if self.cfg.start_button_x <= 0 and self.cfg.start_button_y <= 0:
            messagebox.showinfo("提示", "当前已在使用 Profile 默认开始按钮坐标，无需恢复。", parent=self.root)
            return
        ok = messagebox.askyesno(
            "确认恢复默认开始按钮",
            "是否确认清除自定义【开始游戏】按钮坐标，恢复为复用设备 Profile 的默认 lets_rock / start_battle 坐标？",
            parent=self.root,
        )
        if not ok:
            return
        self.cfg.start_button_x = 0
        self.cfg.start_button_y = 0
        self._collect_ui_to_cfg()
        self._refresh_start_point_label()
        self._refresh_estimate_banner()
        self._append_log("已清除自定义开始按钮坐标，恢复使用 Profile 默认坐标")

    def _cmd_reset_defaults(self) -> None:
        """恢复极速连种默认节奏与勾选设置（带二次确认）。"""
        ok = messagebox.askyesno(
            "确认恢复默认参数",
            "是否确认将极速连种的按下时长、间隔毫秒、行勾选与开始缓冲恢复为推荐默认值？\n"
            "影响：将重置为 按下 16ms / 间隔 28ms / 开始前缓冲 40ms / 全部 1~5 行（保留当前方案选择）。",
            parent=self.root,
        )
        if not ok:
            return
        cur_mode = self.cfg.mode
        cur_win_kw = self.cfg.win32_window_keyword
        self.cfg = FastPlantConfig(mode=cur_mode, win32_window_keyword=cur_win_kw)
        self._loading_ui = True
        self._apply_cfg_to_ui()
        self._loading_ui = False
        self._collect_ui_to_cfg()
        self._refresh_estimate_banner()
        self._append_log("已恢复默认极速参数（按下 16ms / 间隔 28ms / 开始前缓冲 40ms）")

    def _cmd_test_single_tap(self) -> None:
        """用当前选中引擎向草坪中心 (3行5列) 发送 1 次测试点击，核验坐标映射是否精准。"""
        cx, cy = self.profile.get_cell_rect(2, 4).center
        test_actions = [TapAction(x=cx, y=cy, label="测试点(3行5列)")]
        self._launch_burst(test_actions, summary_title=f"单点测试 (3行5列 @{cx},{cy})")

    def _cmd_trigger_fast_plant(self) -> None:
        """一键执行「指定列极速连种 + 点击开始游戏」。"""
        self._collect_ui_to_cfg()
        actions, err = build_fast_plant_sequence(self.profile, self.cfg)
        if err:
            self._append_log(f"❌ 无法执行：{err}")
            messagebox.showwarning("参数未就绪", err, parent=self.root)
            return
        title = (
            f"卡槽#{self.cfg.slot_index} -> 第{self.cfg.column_index}列({len(self.cfg.rows)}棵)"
            f"{' + 开始游戏' if self.cfg.click_start_after else ''}"
        )
        self._launch_burst(actions, summary_title=title)

    def _launch_burst(self, actions: List[TapAction], summary_title: str) -> None:
        """在独立后台线程执行点击序列（防重入），执行完立即把精确耗时回报主线程。"""
        with self._busy_lock:
            if self._is_running_burst:
                return
            self._is_running_burst = True

        mode = self.cfg.mode
        hold_ms = self.cfg.hold_ms
        gap_ms = self.cfg.gap_ms
        adb_rot = self.cfg.adb_rotation
        hwnd = self._get_selected_hwnd()
        win_kw = self.cfg.win32_window_keyword
        custom_rect = list(self.cfg.custom_render_rect)

        self.btn_fire.config(state="disabled")

        def _worker() -> None:
            try:
                if mode == "adb":
                    self._get_or_connect_adb()
                    assert self._adb_injector is not None
                    res = self._adb_injector.execute_sequence(
                        actions,
                        hold_ms=hold_ms,
                        gap_ms=gap_ms,
                        rotation_override=adb_rot,
                    )
                else:
                    res = self._win32_injector.execute_sequence(
                        actions,
                        hold_ms=hold_ms,
                        gap_ms=gap_ms,
                        hwnd=hwnd,
                        keyword=win_kw,
                        custom_rect=custom_rect or None,
                    )
            except Exception as exc:
                res = ExecutionResult(ok=False, mode=mode, tap_count=0, elapsed_ms=0.0, detail=str(exc))
            finally:
                with self._busy_lock:
                    self._is_running_burst = False
            self._ui_queue.put(("burst_done", (res, summary_title)))

        threading.Thread(target=_worker, name="FastPlantBurst", daemon=True).start()

    def _poll_global_hotkey(self) -> None:
        """25ms 周期轮询全局快捷键边沿触发（即使焦点在 MuMu 模拟器窗口内也能一键极速连种）。"""
        vk = HOTKEY_VK_MAP.get(self.cfg.hotkey, HOTKEY_VK_MAP["F8"])
        down = is_vk_pressed(vk)
        if down and not self._hotkey_was_down:
            self._hotkey_was_down = True
            self._append_log(f"⌨ 捕获全局快捷键 [{self.cfg.hotkey}]，立刻触发极速连种！")
            self._cmd_trigger_fast_plant()
        elif not down:
            self._hotkey_was_down = False
        self.root.after(25, self._poll_global_hotkey)

    def _poll_ui_queue(self) -> None:
        """消费后台线程回传的状态与实测耗时日志。"""
        while True:
            try:
                kind, payload = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self._append_log(str(payload))
            elif kind == "status":
                ok, msg = payload  # type: ignore[misc]
                self._set_engine_status(bool(ok), str(msg))
            elif kind == "burst_done":
                res, title = payload  # type: ignore[misc]
                self.btn_fire.config(state="normal")
                mode_tag = "方案A·ADB" if res.mode == "adb" else "方案B·Win32"
                if res.ok:
                    sec = res.elapsed_ms / 1000.0
                    pace = "✅ <1秒" if res.elapsed_ms < 1000.0 else "⚠ >=1秒"
                    msg = (
                        f"[{mode_tag}] 完成！{title} | 共 {res.tap_count} 次点击 | "
                        f"实测耗时 {res.elapsed_ms:.0f} ms ({sec:.2f}s) {pace} | {res.detail}"
                    )
                    self._set_engine_status(True, msg)
                    self._append_log(f"✅ {msg}")
                else:
                    self._set_engine_status(False, f"[{mode_tag}] 失败：{res.detail}")
                    self._append_log(f"❌ [{mode_tag}] {title} 失败：{res.detail}")
        self.root.after(40, self._poll_ui_queue)

    def _set_engine_status(self, ok: bool, text: str) -> None:
        """更新引擎状态提示栏文字与颜色。"""
        self.lbl_engine_status.config(text=text, fg="#80CBC4" if ok else "#FF8A80")

    def _append_log(self, text: str) -> None:
        """向底部日志文本框追加带时间戳的中文记录。"""
        ts = datetime.now().strftime("%H:%M:%S")
        self.txt_log.config(state="normal")
        self.txt_log.insert("end", f"[{ts}] {text}\n")
        self.txt_log.see("end")
        self.txt_log.config(state="disabled")

    def _on_close(self) -> None:
        """关闭窗口前清理持久化 ADB 通道与配置落盘。"""
        try:
            self._collect_ui_to_cfg()
        except Exception:
            pass
        if self._adb_injector is not None:
            self._adb_injector.close()
        self.root.destroy()

    def run(self) -> None:
        """启动 tkinter 主事件循环。"""
        self.root.mainloop()
