"""《植物大战僵尸2》无尽挑战可视化控制中心（纯中文 tkinter 界面，零额外依赖）。

核心能力：
1. 三层数据管理：设备 Profile（共享布局/模板/卡片库/世界底图）→ 多存档（大号/小号）→ 多世界（埃及/海盗/未来…）；
2. 每个世界仅需一张共享底图（未截新世界时自动复用通用底图），直接在 5×9 图上点选/框选修改：
   - 植物卡槽绑定（#1~#8、叠种、空地）
   - Boss 喂豆格 / 普通关喂豆格
   - 场上自动换植物任务（开局铲旧种新）
   - 能量花卡槽与忽略补种卡槽
3. 界面化实时修改全部无尽参数（喂豆开关与区间、能量花策略、自动补阵、小推车与后排安全监控、选卡自动换卡、飞书与 ADB）；
4. 内嵌挂机启停控制、实时状态条、中文运行日志与一键实时识别诊断。
"""

from __future__ import annotations

import logging
import queue
import shutil
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from src.adb_client import AdbClient
from src.bot import EndlessBot
from src.config import (
    PRESET_ENDLESS_WORLDS,
    CardSwapRule,
    CellLineupSpec,
    CellSwapTask,
    DeviceProfile,
    EndlessWorldConfig,
    Point,
    Rect,
    create_default_world_config,
    create_save,
    delete_save,
    delete_world,
    duplicate_save,
    duplicate_world,
    get_card_bank_dir,
    get_last_endless_selection,
    get_profile_dir,
    get_project_root,
    get_shared_default_map_path,
    get_world_map_path,
    get_world_patches_dir,
    list_card_bank,
    list_endless_profiles,
    list_saves,
    list_worlds,
    load_app_config,
    load_device_profile,
    load_world_config,
    merge_world_app_config,
    rename_save,
    rename_world,
    resolve_world_map_path,
    sanitize_lineup_name,
    save_app_config,
    save_last_endless_selection,
    save_world_config,
)
from src.feishu import FeishuNotifier
from src.lineup import LineupManager
from src.ui_helpers import _bgr_to_tk_photo, select_point_chinese, select_roi_chinese
from src.vision import crop_rect, imread_unicode, imwrite_unicode
from tools.calibrate import (
    ENDLESS_TEMPLATES,
    run_buff_slots_calibration,
    run_layout_calibration,
    run_plant_food_calibration,
    run_progress_bar_calibration,
    run_right_flag_calibration,
    run_shovel_calibration,
)

logger = logging.getLogger(__name__)

# 换植物触发时机英文编码与中文展示映射
CELL_SWAP_TRIGGER_LABELS: Dict[str, str] = {
    "once": "下关执行一次",
    "boss": "Boss关换·普关恢复",
    "normal": "普通关开局",
    "always": "每关开局",
}
CELL_SWAP_TRIGGER_REV: Dict[str, str] = {v: k for k, v in CELL_SWAP_TRIGGER_LABELS.items()}

# 选卡换卡适用关卡英文编码与中文展示映射
CARD_SWAP_SCOPE_LABELS: Dict[str, str] = {
    "boss": "仅Boss关",
    "normal": "仅普通关",
    "always": "全部关卡",
}
CARD_SWAP_SCOPE_REV: Dict[str, str] = {v: k for k, v in CARD_SWAP_SCOPE_LABELS.items()}

# 重开本关方式英文编码与中文展示映射（避免英文选项导致误选强退游戏 APP）
RESTART_METHOD_LABELS: Dict[str, str] = {
    "pause_restart": "局内重开本关（暂停→重新开始，推荐）",
    "force_stop": "强退重启APP（慎用：会退出游戏重新登录）",
}
RESTART_METHOD_REV: Dict[str, str] = {v: k for k, v in RESTART_METHOD_LABELS.items()}


class _GuiLogHandler(logging.Handler):
    """线程安全日志处理器：将后台挂机线程日志推送至主线程队列供界面实时滚动展示。"""

    def __init__(self, log_queue: "queue.Queue[Tuple[str, str]]") -> None:
        super().__init__()
        self._queue = log_queue

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._queue.put_nowait((record.levelname, msg))
        except Exception:
            pass


def _build_fallback_profile(profile_name: str) -> DeviceProfile:
    """在尚未完成首次校准时构造 1280×720 默认占位布局，保证界面可正常打开并引导校准。"""
    return DeviceProfile(
        name=profile_name,
        screen_width=1280,
        screen_height=720,
        lawn_rect=Rect(x1=240, y1=110, x2=1180, y2=620),
        seed_bar_rect=Rect(x1=12, y1=80, x2=132, y2=650),
        seed_slot_count=8,
        seed_bar_orientation="vertical",
        plant_food_rects=[],
        lawnmower_rects=[],
        buff_slot_rects=[],
        progress_bar_rect=None,
        buttons={},
    )


def _synthesize_schematic_map(profile: DeviceProfile) -> np.ndarray:
    """在尚未抓取任何世界截图时，按设备校准坐标生成清晰 5×9 标准棋盘底图以便离线指定位置。"""
    w = max(640, int(profile.screen_width))
    h = max(360, int(profile.screen_height))
    img = np.full((h, w, 3), (38, 46, 42), dtype=np.uint8)

    # 绘制 5×9 深浅交替草坪示意格
    for r in range(5):
        for c in range(9):
            rect = profile.get_cell_rect(r, c)
            fill = (62, 118, 66) if (r + c) % 2 == 0 else (52, 102, 56)
            cv2.rectangle(img, (rect.x1, rect.y1), (rect.x2, rect.y2), fill, -1)
            cv2.rectangle(img, (rect.x1, rect.y1), (rect.x2, rect.y2), (88, 150, 92), 1)

    # 绘制植物卡槽示意条
    for s in range(1, profile.seed_slot_count + 1):
        sr = profile.get_seed_slot_rect(s)
        cv2.rectangle(img, (sr.x1, sr.y1), (sr.x2, sr.y2), (72, 66, 56), -1)
        cv2.rectangle(img, (sr.x1, sr.y1), (sr.x2, sr.y2), (160, 145, 110), 1)

    # 绘制小推车、豆槽与进度条占位框
    for mr in profile.lawnmower_rects:
        cv2.rectangle(img, (mr.x1, mr.y1), (mr.x2, mr.y2), (75, 85, 115), -1)
    for pr in profile.plant_food_rects:
        cv2.rectangle(img, (pr.x1, pr.y1), (pr.x2, pr.y2), (55, 95, 70), -1)
    if profile.progress_bar_rect is not None:
        pr = profile.progress_bar_rect
        cv2.rectangle(img, (pr.x1, pr.y1), (pr.x2, pr.y2), (80, 65, 95), -1)
    return img


def _parse_ranges_text(text: str) -> List[List[float]]:
    """将形如 '50-95' 或 '35-55, 75-95' 的区间文本解析为 [[lo, hi], ...]。"""
    result: List[List[float]] = []
    raw = (text or "").replace("，", ",").replace("~", "-").replace("至", "-")
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        tokens = [t.strip() for t in part.split("-") if t.strip()]
        if len(tokens) == 2:
            lo = max(0.0, min(100.0, float(tokens[0])))
            hi = max(0.0, min(100.0, float(tokens[1])))
            result.append([min(lo, hi), max(lo, hi)])
    return result


def _format_ranges_text(raw: Any) -> str:
    """将进度区间配置格式化为简洁易编辑的中文区间字符串（如 '50-95' 或 '35-55, 75-95'）。"""
    if not isinstance(raw, list) or not raw:
        return "50-95"
    if len(raw) == 2 and all(isinstance(v, (int, float)) for v in raw):
        return f"{int(round(float(raw[0])))}-{int(round(float(raw[1])))}"
    parts: List[str] = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            parts.append(f"{int(round(float(item[0])))}-{int(round(float(item[1])))}")
    return ", ".join(parts) if parts else "50-95"


class MultiRangeProgressSlider(tk.Frame):
    """可鼠标滑动/拖拽多区域选择的普通关顶部进度条控件（与游戏进度条方向 1:1 同步）。

    交互说明：
    - 空白轨道按住左键拖拽：直接滑出新的喂豆区域（支持多个区域）；
    - 拖拽已有区域左/右边缘：微调该区域起止百分比；
    - 拖拽已有区域中间：整体平移该区域；
    - 右键点击区域或点【删除选中区】：二次确认后删除。
    """

    # 不同喂豆区域的柔和区分色板，避免多段相邻时难以分辨
    _ZONE_COLORS: List[Tuple[str, str]] = [
        ("#2E7D32", "#69F0AE"),
        ("#EF6C00", "#FFD54F"),
        ("#00838F", "#4DD0E1"),
        ("#6A1B9A", "#EA80FC"),
        ("#1565C0", "#82B1FF"),
    ]

    def __init__(
        self,
        parent: tk.Misc,
        on_change: Optional[Any] = None,
        direction: str = "right_to_left",
    ) -> None:
        """初始化多区域滑动进度条与快捷管理按钮。"""
        super().__init__(parent, bg="#222831")
        # 区域列表，每项为 [start_pct, end_pct]，按起始百分比升序存储
        self.ranges: List[List[float]] = [[50.0, 95.0]]
        # 进度条推进方向: right_to_left(中文版默认右0%->左100%) | left_to_right
        self.direction: str = direction
        # 当前选中的区域索引（-1 表示未选中）
        self.selected_idx: int = 0
        # 区域变更回调
        self._on_change = on_change
        # 拖拽交互运行态（create / move / resize_lo / resize_hi）
        self._drag_mode: str = ""
        self._drag_idx: int = -1
        self._drag_start_pct: float = 0.0
        self._drag_orig_range: Tuple[float, float] = (0.0, 0.0)
        self._draft_range: Optional[Tuple[float, float]] = None
        # 轨道水平内边距与画布像素宽度
        self._pad_x: int = 18
        self._canvas_w: int = 380

        # 顶部简明操作提示
        tk.Label(
            self,
            text="在下方进度条按住左键滑动可划出多个喂豆区域（拖边缘调宽、拖中间平移、右键删区）：",
            bg="#222831",
            fg="#B0BEC5",
            font=("Microsoft YaHei UI", 8),
            anchor="w",
        ).pack(fill="x", pady=(2, 2))

        # 进度条交互画布
        self.canvas = tk.Canvas(
            self,
            height=82,
            bg="#151B22",
            highlightthickness=1,
            highlightbackground="#37474F",
            cursor="sb_h_double_arrow",
        )
        self.canvas.pack(fill="x", pady=(0, 4))
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<ButtonPress-1>", self._on_left_down)
        self.canvas.bind("<B1-Motion>", self._on_left_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_up)
        self.canvas.bind("<ButtonPress-3>", self._on_right_click)

        # 下方快捷操作条与当前区域列表摘要
        bar = tk.Frame(self, bg="#222831")
        bar.pack(fill="x")
        self.lbl_summary = tk.Label(
            bar,
            text="区域1: 50%~95%",
            bg="#222831",
            fg="#80DEEA",
            font=("Microsoft YaHei UI", 8, "bold"),
            anchor="w",
        )
        self.lbl_summary.pack(side="left", fill="x", expand=True)

        tk.Button(
            bar,
            text="+加区",
            command=self.add_default_zone,
            bg="#2E7D32",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 8, "bold"),
            padx=6,
            pady=1,
            relief="flat",
        ).pack(side="left", padx=2)
        tk.Button(
            bar,
            text="删选中区",
            command=self.delete_selected_zone,
            bg="#C62828",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 8, "bold"),
            padx=6,
            pady=1,
            relief="flat",
        ).pack(side="left", padx=2)
        tk.Button(
            bar,
            text="清空",
            command=self.clear_all_zones,
            bg="#546E7A",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 8),
            padx=6,
            pady=1,
            relief="flat",
        ).pack(side="left", padx=2)

        self.redraw()

    def set_direction(self, direction: str) -> None:
        """切换进度条显示方向（right_to_left / left_to_right）并重绘。"""
        self.direction = "left_to_right" if direction == "left_to_right" else "right_to_left"
        self.redraw()

    def set_ranges(self, ranges: List[List[float]], notify: bool = False) -> None:
        """从配置加载多段喂豆区域并按起始百分比排序。"""
        cleaned: List[List[float]] = []
        for item in ranges:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                lo = max(0.0, min(100.0, float(item[0])))
                hi = max(0.0, min(100.0, float(item[1])))
                lo, hi = min(lo, hi), max(lo, hi)
                if hi - lo >= 1.0:
                    cleaned.append([round(lo), round(hi)])
        cleaned.sort(key=lambda pair: (pair[0], pair[1]))
        self.ranges = cleaned
        self.selected_idx = 0 if cleaned else -1
        self.redraw()
        if notify and self._on_change is not None:
            self._on_change(self.get_ranges())

    def get_ranges(self) -> List[List[float]]:
        """返回排序后的多区域列表 [[lo, hi], ...]。"""
        return [[float(a), float(b)] for a, b in self.ranges]

    def _track_span(self) -> Tuple[float, float]:
        """返回轨道左右边界像素坐标 (left_x, right_x)。"""
        left_x = float(self._pad_x)
        right_x = float(max(self._pad_x + 40, self._canvas_w - self._pad_x))
        return left_x, right_x

    def _pct_to_x(self, pct: float) -> float:
        """将进度百分比 (0~100) 映射为画布 X 坐标（自动适配右向左或左向右）。"""
        left_x, right_x = self._track_span()
        ratio = max(0.0, min(1.0, float(pct) / 100.0))
        if self.direction == "right_to_left":
            return right_x - ratio * (right_x - left_x)
        return left_x + ratio * (right_x - left_x)

    def _x_to_pct(self, x: float) -> float:
        """将画布 X 坐标反算为整数百分比 (0~100)。"""
        left_x, right_x = self._track_span()
        span = max(1.0, right_x - left_x)
        clamped = max(left_x, min(right_x, float(x)))
        if self.direction == "right_to_left":
            pct = (right_x - clamped) / span * 100.0
        else:
            pct = (clamped - left_x) / span * 100.0
        return float(round(max(0.0, min(100.0, pct))))

    def _hit_test(self, x: float) -> Tuple[str, int]:
        """判定鼠标点击命中哪个已有区域的边缘或主体，未命中则返回 ('create', -1)。"""
        edge_tol = 7.0
        # 优先检测当前选中区域，方便多区紧邻时微调
        order = list(range(len(self.ranges)))
        if 0 <= self.selected_idx < len(self.ranges):
            order.remove(self.selected_idx)
            order.insert(0, self.selected_idx)

        for idx in order:
            lo, hi = self.ranges[idx]
            x_lo = self._pct_to_x(lo)
            x_hi = self._pct_to_x(hi)
            if abs(x - x_lo) <= edge_tol:
                return "resize_lo", idx
            if abs(x - x_hi) <= edge_tol:
                return "resize_hi", idx
            if min(x_lo, x_hi) <= x <= max(x_lo, x_hi):
                return "move", idx
        return "create", -1

    def _on_resize(self, event: tk.Event) -> None:
        """窗口宽度变化时同步自适应重绘轨道。"""
        if event.width > 60:
            self._canvas_w = int(event.width)
            self.redraw()

    def _on_left_down(self, event: tk.Event) -> None:
        """左键按下：识别新建划区、拖边缘或平移已有区。"""
        mode, idx = self._hit_test(event.x)
        pct = self._x_to_pct(event.x)
        self._drag_mode = mode
        self._drag_idx = idx
        self._drag_start_pct = pct
        if mode == "create":
            self._draft_range = (pct, pct)
        else:
            self.selected_idx = idx
            self._drag_orig_range = (self.ranges[idx][0], self.ranges[idx][1])
            self._draft_range = None
        self.redraw()

    def _on_left_drag(self, event: tk.Event) -> None:
        """左键拖动过程中实时更新新划区或调整目标区域起止位置。"""
        if not self._drag_mode:
            return
        cur_pct = self._x_to_pct(event.x)
        if self._drag_mode == "create":
            self._draft_range = (min(self._drag_start_pct, cur_pct), max(self._drag_start_pct, cur_pct))
        elif 0 <= self._drag_idx < len(self.ranges):
            orig_lo, orig_hi = self._drag_orig_range
            if self._drag_mode == "resize_lo":
                new_lo = min(orig_hi - 2.0, max(0.0, cur_pct))
                self.ranges[self._drag_idx] = [round(new_lo), round(orig_hi)]
            elif self._drag_mode == "resize_hi":
                new_hi = max(orig_lo + 2.0, min(100.0, cur_pct))
                self.ranges[self._drag_idx] = [round(orig_lo), round(new_hi)]
            elif self._drag_mode == "move":
                delta = cur_pct - self._drag_start_pct
                width = orig_hi - orig_lo
                new_lo = max(0.0, min(100.0 - width, orig_lo + delta))
                self.ranges[self._drag_idx] = [round(new_lo), round(new_lo + width)]
        self.redraw()

    def _on_left_up(self, _event: tk.Event) -> None:
        """松开左键：提交新划出的喂豆区域并排序通知外部同步。"""
        changed = False
        if self._drag_mode == "create" and self._draft_range is not None:
            lo, hi = self._draft_range
            if hi - lo >= 2.0:
                new_pair = [round(lo), round(hi)]
                self.ranges.append(new_pair)
                self.ranges.sort(key=lambda p: (p[0], p[1]))
                self.selected_idx = self.ranges.index(new_pair)
                changed = True
        elif self._drag_mode in ("move", "resize_lo", "resize_hi") and 0 <= self._drag_idx < len(self.ranges):
            cur_pair = self.ranges[self._drag_idx]
            self.ranges.sort(key=lambda p: (p[0], p[1]))
            self.selected_idx = self.ranges.index(cur_pair)
            changed = True

        self._drag_mode = ""
        self._drag_idx = -1
        self._draft_range = None
        self.redraw()
        if changed and self._on_change is not None:
            self._on_change(self.get_ranges())

    def _on_right_click(self, event: tk.Event) -> None:
        """右键点击某个已有喂豆区域，弹出二次确认后删除。"""
        mode, idx = self._hit_test(event.x)
        if mode != "create" and 0 <= idx < len(self.ranges):
            self.selected_idx = idx
            self.redraw()
            self.delete_selected_zone()

    def add_default_zone(self) -> None:
        """快捷新增一段尽量不与现有区域重叠的 15% 喂豆区域。"""
        candidates = [(25.0, 40.0), (50.0, 65.0), (75.0, 95.0), (10.0, 22.0), (60.0, 72.0)]
        picked: Optional[List[float]] = None
        for lo, hi in candidates:
            if not any(not (hi <= r[0] or lo >= r[1]) for r in self.ranges):
                picked = [lo, hi]
                break
        if picked is None:
            picked = [40.0, 60.0]
        self.ranges.append(picked)
        self.ranges.sort(key=lambda p: (p[0], p[1]))
        self.selected_idx = self.ranges.index(picked)
        self.redraw()
        if self._on_change is not None:
            self._on_change(self.get_ranges())

    def delete_selected_zone(self) -> None:
        """删除当前选中的喂豆区域（执行前严格二次确认）。"""
        if not (0 <= self.selected_idx < len(self.ranges)):
            return
        lo, hi = self.ranges[self.selected_idx]
        ok = messagebox.askyesno(
            "确认删除喂豆区域",
            f"是否确认删除普通关喂豆区域【区{self.selected_idx + 1}：{int(lo)}% ~ {int(hi)}%】？\n"
            "影响：删除后进度走到该区间时将不再自动喂能量豆。",
            parent=self.winfo_toplevel(),
        )
        if not ok:
            return
        self.ranges.pop(self.selected_idx)
        self.selected_idx = min(self.selected_idx, len(self.ranges) - 1)
        self.redraw()
        if self._on_change is not None:
            self._on_change(self.get_ranges())

    def clear_all_zones(self) -> None:
        """清空全部普通关喂豆区域（执行前严格二次确认）。"""
        if not self.ranges:
            return
        ok = messagebox.askyesno(
            "确认清空全部喂豆区域",
            f"是否确认清空全部 {len(self.ranges)} 个普通关喂豆进度区域？\n"
            "影响：清空后普通关不会按进度条喂豆，需重新滑动划定区域。",
            parent=self.winfo_toplevel(),
        )
        if not ok:
            return
        self.ranges.clear()
        self.selected_idx = -1
        self.redraw()
        if self._on_change is not None:
            self._on_change(self.get_ranges())

    def redraw(self) -> None:
        """重绘进度条轨道、方向箭头、刻度线、全部高亮喂豆区域与预览条。"""
        self.canvas.delete("all")
        left_x, right_x = self._track_span()
        track_y1, track_y2 = 24, 58

        # 1. 顶部方向提示（1:1 对应游戏内进度条方向）
        if self.direction == "right_to_left":
            dir_txt = "◄ 终波 100%       游戏推进方向（右 → 左）       开局 0%"
        else:
            dir_txt = "开局 0%       游戏推进方向（左 → 右）       终波 100% ►"
        self.canvas.create_text(
            (left_x + right_x) * 0.5,
            11,
            text=dir_txt,
            fill="#90A4AE",
            font=("Microsoft YaHei UI", 8, "bold"),
        )

        # 2. 轨道背景槽与刻度线（0/25/50/75/100%）
        self.canvas.create_rectangle(left_x, track_y1, right_x, track_y2, fill="#263238", outline="#455A64", width=1)
        for pct in (0, 25, 50, 75, 100):
            tx = self._pct_to_x(pct)
            self.canvas.create_line(tx, track_y1, tx, track_y2 + 4, fill="#546E7A", width=1)
            self.canvas.create_text(tx, track_y2 + 13, text=f"{pct}%", fill="#B0BEC5", font=("Microsoft YaHei UI", 7))

        # 3. 绘制所有已划定的喂豆区域块及左右微调手柄
        for idx, (lo, hi) in enumerate(self.ranges):
            x1 = min(self._pct_to_x(lo), self._pct_to_x(hi))
            x2 = max(self._pct_to_x(lo), self._pct_to_x(hi))
            fill_c, edge_c = self._ZONE_COLORS[idx % len(self._ZONE_COLORS)]
            is_sel = idx == self.selected_idx
            self.canvas.create_rectangle(
                x1,
                track_y1 + 2,
                x2,
                track_y2 - 2,
                fill=fill_c,
                outline="#FFFF00" if is_sel else edge_c,
                width=2 if is_sel else 1,
            )
            # 左右边缘拖拽手柄竖条
            self.canvas.create_rectangle(x1 - 2, track_y1 + 5, x1 + 2, track_y2 - 5, fill="#FFFFFF", outline="")
            self.canvas.create_rectangle(x2 - 2, track_y1 + 5, x2 + 2, track_y2 - 5, fill="#FFFFFF", outline="")
            if x2 - x1 >= 34:
                self.canvas.create_text(
                    (x1 + x2) * 0.5,
                    (track_y1 + track_y2) * 0.5,
                    text=f"区{idx + 1} {int(lo)}-{int(hi)}%",
                    fill="#FFFFFF",
                    font=("Microsoft YaHei UI", 8, "bold"),
                )

        # 4. 正在拖拽划出的新区域实时预览
        if self._draft_range is not None:
            dlo, dhi = self._draft_range
            dx1 = min(self._pct_to_x(dlo), self._pct_to_x(dhi))
            dx2 = max(self._pct_to_x(dlo), self._pct_to_x(dhi))
            self.canvas.create_rectangle(
                dx1, track_y1 + 1, dx2, track_y2 - 1, fill="#1976D2", outline="#80D8FF", width=2, stipple="gray50"
            )
            self.canvas.create_text(
                (dx1 + dx2) * 0.5,
                (track_y1 + track_y2) * 0.5,
                text=f"{int(dlo)}%~{int(dhi)}%",
                fill="#FFFFFF",
                font=("Microsoft YaHei UI", 8, "bold"),
            )

        # 5. 刷新底部文字摘要
        if self.ranges:
            desc = "、".join(f"区{i + 1}({int(a)}%~{int(b)}%)" for i, (a, b) in enumerate(self.ranges))
            self.lbl_summary.config(text=f"已选 {len(self.ranges)} 个区：{desc}", fg="#80DEEA")
        else:
            self.lbl_summary.config(text="未划定区域：在上方黑条上按住左键拖拽即可添加", fg="#FFB74D")


class EndlessControlCenterApp:
    """无尽挑战可视化控制中心主应用。"""

    def __init__(self, config_path: Path, initial_profile: str = "") -> None:
        """初始化全局配置、三层存档世界存储、GUI 布局与后台日志桥接。"""
        self.root_dir: Path = get_project_root()
        self.config_path: Path = config_path
        # 自动从 config.example.yaml 补建 config.yaml，避免首次打开报错
        if not self.config_path.exists():
            example = self.root_dir / "config.example.yaml"
            if example.exists():
                shutil.copy2(example, self.config_path)
        self.app_cfg: Dict[str, Any] = load_app_config(self.config_path)

        # 确定当前设备 Profile 名称
        self.profile_name: str = initial_profile.strip() or str(
            self.app_cfg.get("profile_name", "default_1280x720")
        )
        self.profile_calibrated: bool = False
        self.profile: DeviceProfile = self._load_profile_safe(self.profile_name)

        # 当前激活的存档名、世界名与世界配置对象
        self.current_save: str = ""
        self.current_world: str = ""
        self.world_cfg: Optional[EndlessWorldConfig] = None

        # 画布交互状态（支持单格点选、鼠标拖拽多选、整列/整行快捷选择）
        self.selected_cells: Set[Tuple[int, int]] = {(0, 0)}
        self.select_mode: str = "cell"  # cell | col | row
        self.append_stack_mode: bool = False
        self._drag_start_cell: Optional[Tuple[int, int]] = None
        self._canvas_photo: Optional[tk.PhotoImage] = None
        self._canvas_scale: float = 1.0
        self._canvas_disp_w: int = 760
        self._canvas_disp_h: int = 428
        self._map_source_desc: str = ""
        self._base_frame: Optional[np.ndarray] = None

        # 后台挂机线程、运行中状态机引用与跨线程同步对象
        self._bot_thread: Optional[threading.Thread] = None
        self._active_bot: Optional[EndlessBot] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._log_queue: "queue.Queue[Tuple[str, str]]" = queue.Queue()
        self._status_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._alert_queue: "queue.Queue[Tuple[str, str, threading.Event, Dict[str, str]]]" = queue.Queue()
        self._world_sync_queue: "queue.Queue[EndlessWorldConfig]" = queue.Queue()
        # 可视化参数修改后的 0.5 秒防抖自动保存/热更新定时器 ID
        self._auto_apply_after_id: Optional[str] = None

        # 选卡换卡表单中临时拾取的固定点位
        self._picked_card_point: Optional[Point] = None
        # 防止加载控件赋值期间触发无效回写
        self._loading_ui: bool = False
        # 会话全量日志缓存（供独立日志大窗口回溯与关键词过滤使用）及独立日志窗口引用
        self._log_history: List[Tuple[str, str]] = []
        self._log_popup_win: Optional[tk.Toplevel] = None
        self._log_popup_text: Optional[tk.Text] = None
        self._log_popup_filter: Optional[tk.StringVar] = None
        self._log_popup_autoscroll: Optional[tk.BooleanVar] = None

        # 创建主窗口
        self.root = tk.Tk()
        self.root.title("植物大战僵尸2 - 无尽挑战可视化控制中心")
        self.root.geometry("1380x860")
        self.root.minsize(1180, 740)
        self.root.configure(bg="#1A1F26")

        self._setup_styles()
        self._attach_logging()
        self._build_ui()

        # 加载默认/上次选中的设备、存档与世界
        self._refresh_profile_list()
        self._load_initial_save_and_world()
        self._load_global_settings_to_ui()
        # 初始回填完毕后再绑定自动保存与运行期实时热更新监听，避免启动阶段误触发
        self._bind_auto_apply_traces()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(120, self._poll_async_queues)

    def _setup_styles(self) -> None:
        """配置清爽高对比度 ttk 中文控件样式。"""
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TNotebook", background="#1A1F26", borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background="#2B333E",
            foreground="#E0E6ED",
            padding=(10, 5),
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#1976D2")],
            foreground=[("selected", "#FFFFFF")],
        )
        style.configure("Dark.TFrame", background="#222831")
        style.configure("Dark.TLabelframe", background="#222831", foreground="#90CAF9")
        style.configure(
            "Dark.TLabelframe.Label",
            background="#222831",
            foreground="#90CAF9",
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        style.configure("Treeview", font=("Microsoft YaHei UI", 9), rowheight=24)

    def _attach_logging(self) -> None:
        """挂载控制台、文件与界面三通道日志，确保所有后台运行细节实时可见。"""
        log_cfg = self.app_cfg.get("logging", {})
        level_name = str(log_cfg.get("level", "INFO")).upper()
        level = getattr(logging, level_name, logging.INFO)
        log_file = self.root_dir / str(log_cfg.get("file", "logs/pvz2_bot.log"))
        log_file.parent.mkdir(parents=True, exist_ok=True)

        fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s - %(message)s", datefmt="%H:%M:%S")
        root_logger = logging.getLogger()
        root_logger.setLevel(level)
        root_logger.handlers.clear()

        file_h = logging.FileHandler(log_file, encoding="utf-8")
        file_h.setFormatter(fmt)
        gui_h = _GuiLogHandler(self._log_queue)
        gui_h.setFormatter(fmt)
        root_logger.addHandler(file_h)
        root_logger.addHandler(gui_h)

    def _load_profile_safe(self, profile_name: str) -> DeviceProfile:
        """安全加载设备 Profile，若尚未校准则返回默认 1280×720 占位布局并标记未校准。"""
        try:
            prof = load_device_profile(profile_name, scope="endless", root=self.root_dir)
            self.profile_calibrated = True
            return prof
        except FileNotFoundError:
            self.profile_calibrated = False
            return _build_fallback_profile(profile_name)

    def _build_adb_client(self, keep_screen_on: bool = False) -> AdbClient:
        """基于界面最新配置创建 ADB 客户端（自动连接模拟器或真机）。"""
        adb_cfg = self.app_cfg.get("adb", {})
        delay_range = adb_cfg.get("action_delay_range", [0.25, 0.45])
        adb = AdbClient(
            adb_path=str(adb_cfg.get("adb_path", "adb")),
            serial=str(adb_cfg.get("serial", "")),
            mode=str(adb_cfg.get("mode", "auto")),
            auto_connect_targets=list(adb_cfg.get("auto_connect_targets", [])),
            tap_jitter_px=int(adb_cfg.get("tap_jitter_px", 4)),
            action_delay_range=(float(delay_range[0]), float(delay_range[1])),
            keep_screen_on=keep_screen_on and bool(adb_cfg.get("keep_screen_on", True)),
        )
        adb.connect_and_select(interactive=False)
        return adb

    def _is_bot_running(self) -> bool:
        """返回后台挂机线程当前是否处于活跃状态。"""
        return self._bot_thread is not None and self._bot_thread.is_alive()

    # ==========================================================================
    # UI 构建
    # ==========================================================================

    def _build_ui(self) -> None:
        """构建顶部导航栏、左侧 5×9 可视化底图画布、右侧分标签参数面板与底部日志区。"""
        # ---------- 顶部栏：设备 / 存档 / 世界 / 关数 / 启停控制 ----------
        top_bar = tk.Frame(self.root, bg="#14181F", padx=10, pady=6)
        top_bar.pack(fill="x")

        row_a = tk.Frame(top_bar, bg="#14181F")
        row_a.pack(fill="x", pady=(0, 4))

        # 设备选择
        tk.Label(row_a, text="设备:", bg="#14181F", fg="#B0BEC5", font=("Microsoft YaHei UI", 9, "bold")).pack(side="left")
        self.var_profile = tk.StringVar(value=self.profile_name)
        self.cmb_profile = ttk.Combobox(row_a, textvariable=self.var_profile, width=18, state="readonly")
        self.cmb_profile.pack(side="left", padx=(4, 12))
        self.cmb_profile.bind("<<ComboboxSelected>>", self._on_profile_changed)

        # 存档管理（多存档）
        tk.Label(row_a, text="存档:", bg="#14181F", fg="#81D4FA", font=("Microsoft YaHei UI", 9, "bold")).pack(side="left")
        self.var_save = tk.StringVar()
        self.cmb_save = ttk.Combobox(row_a, textvariable=self.var_save, width=14, state="readonly")
        self.cmb_save.pack(side="left", padx=4)
        self.cmb_save.bind("<<ComboboxSelected>>", self._on_save_changed)
        self._mini_btn(row_a, "+档", self._cmd_new_save, "#1E88E5").pack(side="left", padx=1)
        self._mini_btn(row_a, "改名", self._cmd_rename_save, "#455A64").pack(side="left", padx=1)
        self._mini_btn(row_a, "复制", self._cmd_dup_save, "#455A64").pack(side="left", padx=1)
        self._mini_btn(row_a, "删档", self._cmd_delete_save, "#C62828").pack(side="left", padx=(1, 12))

        # 世界管理（每存档多世界）
        tk.Label(row_a, text="世界:", bg="#14181F", fg="#A5D6A7", font=("Microsoft YaHei UI", 9, "bold")).pack(side="left")
        self.var_world = tk.StringVar()
        self.cmb_world = ttk.Combobox(row_a, textvariable=self.var_world, width=14, state="readonly")
        self.cmb_world.pack(side="left", padx=4)
        self.cmb_world.bind("<<ComboboxSelected>>", self._on_world_changed)
        self._mini_btn(row_a, "+世界", self._cmd_new_world, "#2E7D32").pack(side="left", padx=1)
        self._mini_btn(row_a, "改名", self._cmd_rename_world, "#455A64").pack(side="left", padx=1)
        self._mini_btn(row_a, "复制", self._cmd_dup_world, "#455A64").pack(side="left", padx=1)
        self._mini_btn(row_a, "删世界", self._cmd_delete_world, "#C62828").pack(side="left", padx=(1, 12))

        # 校准提示标签
        self.lbl_calib_warn = tk.Label(row_a, text="", bg="#14181F", fg="#FFB74D", font=("Microsoft YaHei UI", 9, "bold"))
        self.lbl_calib_warn.pack(side="right", padx=4)

        row_b = tk.Frame(top_bar, bg="#14181F")
        row_b.pack(fill="x")

        tk.Label(row_b, text="当前关数:", bg="#14181F", fg="#FFFFFF", font=("Microsoft YaHei UI", 9, "bold")).pack(side="left")
        self.var_cur_level = tk.IntVar(value=1)
        tk.Spinbox(row_b, from_=1, to=999, width=5, textvariable=self.var_cur_level, font=("Microsoft YaHei UI", 10)).pack(
            side="left", padx=(4, 10)
        )
        tk.Label(row_b, text="目标终关:", bg="#14181F", fg="#CFD8DC", font=("Microsoft YaHei UI", 9)).pack(side="left")
        self.var_max_level = tk.IntVar(value=149)
        tk.Spinbox(row_b, from_=0, to=999, width=5, textvariable=self.var_max_level, font=("Microsoft YaHei UI", 10)).pack(
            side="left", padx=(4, 14)
        )

        # 挂机核心按钮
        self.btn_start = tk.Button(
            row_b,
            text="▶ 开始无尽挂机",
            command=self._cmd_start_bot,
            bg="#2E7D32",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 10, "bold"),
            padx=14,
            pady=3,
        )
        self.btn_start.pack(side="left", padx=4)

        self.btn_pause = tk.Button(
            row_b,
            text="⏸ 暂停",
            command=self._cmd_toggle_pause,
            bg="#F57C00",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=10,
            pady=3,
            state="disabled",
        )
        self.btn_pause.pack(side="left", padx=3)

        self.btn_stop = tk.Button(
            row_b,
            text="⏹ 停止",
            command=self._cmd_stop_bot,
            bg="#C62828",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=10,
            pady=3,
            state="disabled",
        )
        self.btn_stop.pack(side="left", padx=3)

        tk.Button(
            row_b,
            text="💾 保存并立即生效",
            command=self._cmd_save_current_world,
            bg="#1565C0",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=12,
            pady=3,
        ).pack(side="left", padx=(12, 4))

        self.btn_speed_toggle = tk.Button(
            row_b,
            text="⚡ 二倍速:开",
            command=self._cmd_toggle_speed_up,
            bg="#00897B",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=10,
            pady=3,
        )
        self.btn_speed_toggle.pack(side="left", padx=4)

        tk.Button(
            row_b,
            text="🔍 一键识别诊断",
            command=self._cmd_diagnose_live,
            bg="#6A1B9A",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=10,
            pady=3,
        ).pack(side="left", padx=4)

        # ---------- 纵向可拖拽分隔容器：上方主工作区 + 下方可自由拉伸的日志区 ----------
        v_pane = tk.PanedWindow(
            self.root,
            orient="vertical",
            bg="#37474F",
            sashwidth=7,
            sashrelief="raised",
        )
        v_pane.pack(fill="both", expand=True, padx=8, pady=(4, 6))

        # 上半区：左画布 + 右参数标签页（横向可拉伸）
        main_pane = tk.PanedWindow(v_pane, orient="horizontal", bg="#1A1F26", sashwidth=6, sashrelief="flat")
        left_panel = tk.Frame(main_pane, bg="#222831")
        right_panel = tk.Frame(main_pane, bg="#222831")
        main_pane.add(left_panel, minsize=700, width=820)
        main_pane.add(right_panel, minsize=460)

        self._build_left_canvas_panel(left_panel)
        self._build_right_tabs_panel(right_panel)

        # 下半区：实时状态栏 + 可上下拖拽拉伸且可弹出独立大窗口的中文运行日志
        bottom_frame = tk.Frame(v_pane, bg="#14181F", padx=8, pady=5)
        v_pane.add(main_pane, minsize=380)
        v_pane.add(bottom_frame, minsize=120, height=175)

        status_row = tk.Frame(bottom_frame, bg="#14181F")
        status_row.pack(fill="x", pady=(0, 4))
        self.lbl_run_status = tk.Label(
            status_row,
            text="状态：就绪待机 | 可拖动上方灰条拉伸日志高度，或点右侧按钮/双击日志弹出独立大窗口",
            bg="#14181F",
            fg="#80DEEA",
            font=("Microsoft YaHei UI", 9, "bold"),
            anchor="w",
        )
        self.lbl_run_status.pack(side="left", fill="x", expand=True)
        self._mini_btn(status_row, "清空日志", self._cmd_clear_log, "#455A64").pack(side="right", padx=(4, 0))
        self._mini_btn(status_row, "🗗 独立大窗口查看日志", self._cmd_open_log_window, "#1565C0").pack(side="right", padx=2)

        log_box = tk.Frame(bottom_frame, bg="#10141A")
        log_box.pack(fill="both", expand=True)
        self.txt_log = tk.Text(
            log_box,
            height=7,
            bg="#0F1319",
            fg="#ECEFF1",
            insertbackground="#FFFFFF",
            font=("Consolas", 9),
            wrap="word",
            state="disabled",
            relief="flat",
        )
        log_scroll = ttk.Scrollbar(log_box, orient="vertical", command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=log_scroll.set)
        self.txt_log.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")
        self.txt_log.tag_config("WARNING", foreground="#FFD54F")
        self.txt_log.tag_config("ERROR", foreground="#EF5350")
        self.txt_log.tag_config("INFO", foreground="#CFD8DC")
        # 双击主界面的日志框即可一键弹出可缩放的独立大窗口查看完整日志
        self.txt_log.bind("<Double-Button-1>", lambda _e: self._cmd_open_log_window())

    def _mini_btn(self, parent: tk.Misc, text: str, cmd: Any, bg: str) -> tk.Button:
        """创建统一风格的紧凑中文工具按钮。"""
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 8, "bold"),
            padx=6,
            pady=2,
            relief="flat",
            cursor="hand2",
        )

    def _build_left_canvas_panel(self, parent: tk.Frame) -> None:
        """构建左侧复用底图管理条、交互式 5×9 画布与快捷操作工具栏。"""
        # 顶部底图复用提示与 1 键采图条
        map_bar = tk.Frame(parent, bg="#263238", padx=8, pady=5)
        map_bar.pack(fill="x")
        self.lbl_map_source = tk.Label(
            map_bar,
            text="底图来源：加载中…",
            bg="#263238",
            fg="#FFE082",
            font=("Microsoft YaHei UI", 8, "bold"),
            anchor="w",
        )
        self.lbl_map_source.pack(side="left", fill="x", expand=True)
        self._mini_btn(map_bar, "📷 抓底图", self._cmd_grab_world_map, "#0277BD").pack(side="right", padx=2)
        self._mini_btn(map_bar, "🖼 导入", self._cmd_import_world_map, "#455A64").pack(side="right", padx=2)
        self._mini_btn(map_bar, "🎯 采全阵基准", self._cmd_capture_world_patches, "#00695C").pack(side="right", padx=2)
        self._mini_btn(map_bar, "🎯 刷选中格基准", self._cmd_refresh_selected_patches, "#2E7D32").pack(side="right", padx=2)

        # 画布容器
        canvas_wrap = tk.Frame(parent, bg="#1A1F26", pady=4)
        canvas_wrap.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(
            canvas_wrap,
            width=self._canvas_disp_w,
            height=self._canvas_disp_h,
            bg="#12161C",
            cursor="hand2",
            highlightthickness=1,
            highlightbackground="#37474F",
        )
        self.canvas.pack(anchor="center", padx=6, pady=2)
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_down)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_up)
        self.canvas.bind("<ButtonPress-3>", self._on_canvas_right_click)
        self.canvas.bind("<Key>", self._on_canvas_key)

        # 选中状态提示条
        self.lbl_canvas_sel = tk.Label(
            parent,
            text="提示：左键点选/拖拽框选 5×9 草坪格；左键点图上卡槽切换【能量花】，右键点图上卡槽切换【忽略补种】",
            bg="#222831",
            fg="#B0BEC5",
            font=("Microsoft YaHei UI", 8),
            anchor="w",
            padx=8,
        )
        self.lbl_canvas_sel.pack(fill="x")

        # 快捷操作栏第 1 排：选区模式 + 植物卡槽绑定
        tb1 = tk.Frame(parent, bg="#222831", padx=6, pady=3)
        tb1.pack(fill="x")
        self.btn_sel_mode = self._mini_btn(tb1, "选区:单格/框选", self._cmd_cycle_select_mode, "#37474F")
        self.btn_sel_mode.pack(side="left", padx=(0, 4))
        self.btn_stack_mode = self._mini_btn(tb1, "叠种:覆盖", self._cmd_toggle_stack_mode, "#37474F")
        self.btn_stack_mode.pack(side="left", padx=(0, 8))

        tk.Label(tb1, text="绑植物:", bg="#222831", fg="#ECEFF1", font=("Microsoft YaHei UI", 8)).pack(side="left")
        self._slot_bind_btns: List[tk.Button] = []
        for s in range(1, 9):
            btn = self._mini_btn(tb1, f"#{s}", lambda idx=s: self._cmd_bind_selected_slot(idx), "#0277BD")
            btn.pack(side="left", padx=1)
            self._slot_bind_btns.append(btn)
        self._mini_btn(tb1, "空地(0)", self._cmd_mark_selected_empty, "#546E7A").pack(side="left", padx=(6, 2))
        self._mini_btn(tb1, "清选中", self._cmd_clear_selected_cells, "#616161").pack(side="left", padx=2)
        self._mini_btn(tb1, "清空全阵", self._cmd_clear_all_cells, "#B71C1C").pack(side="left", padx=2)

        # 快捷操作栏第 2 排：喂豆格 + 场上换植物快捷设置
        tb2 = tk.Frame(parent, bg="#222831", padx=6, pady=3)
        tb2.pack(fill="x")
        self._mini_btn(tb2, "⭐ Boss喂豆 [豆]", self._cmd_toggle_boss_feed_selected, "#E65100").pack(side="left", padx=(0, 4))
        self._mini_btn(tb2, "🌿 普通喂豆 [普豆]", self._cmd_toggle_normal_feed_selected, "#00838F").pack(side="left", padx=(0, 10))

        tk.Label(tb2, text="场上换植物:", bg="#222831", fg="#F48FB1", font=("Microsoft YaHei UI", 8, "bold")).pack(side="left")
        self.var_quick_swap_slot = tk.StringVar(value="改种 #1")
        self.cmb_quick_swap_slot = ttk.Combobox(
            tb2,
            textvariable=self.var_quick_swap_slot,
            width=9,
            state="readonly",
            values=["仅铲除(空)"] + [f"改种 #{i}" for i in range(1, 9)],
        )
        self.cmb_quick_swap_slot.pack(side="left", padx=3)

        self.var_quick_swap_trigger = tk.StringVar(value=CELL_SWAP_TRIGGER_LABELS["boss"])
        ttk.Combobox(
            tb2,
            textvariable=self.var_quick_swap_trigger,
            width=14,
            state="readonly",
            values=list(CELL_SWAP_TRIGGER_LABELS.values()),
        ).pack(side="left", padx=2)
        tk.Label(tb2, text=">=关:", bg="#222831", fg="#FFD54F", font=("Microsoft YaHei UI", 8)).pack(side="left", padx=(2, 0))
        self.var_quick_swap_min_level = tk.IntVar(value=1)
        tk.Spinbox(tb2, from_=1, to=999, width=4, textvariable=self.var_quick_swap_min_level).pack(side="left", padx=2)
        self._mini_btn(tb2, "设为换植物", self._cmd_apply_cell_swap_selected, "#AD1457").pack(side="left", padx=2)
        self._mini_btn(tb2, "取消替换", self._cmd_remove_cell_swap_selected, "#455A64").pack(side="left", padx=2)

        # 快捷操作栏第 3 排：能量花卡槽 + 忽略补种卡槽
        tb3 = tk.Frame(parent, bg="#222831", padx=6)
        tb3.pack(fill="x", pady=(2, 6))
        tk.Label(tb3, text="能量花:", bg="#222831", fg="#A5D6A7", font=("Microsoft YaHei UI", 8, "bold")).pack(side="left")
        self._lily_btns: Dict[int, tk.Button] = {}
        for s in range(1, 9):
            b = self._mini_btn(tb3, f"花{s}", lambda idx=s: self._cmd_toggle_power_lily(idx), "#37474F")
            b.pack(side="left", padx=1)
            self._lily_btns[s] = b

        tk.Label(tb3, text="  免补(如瓷砖):", bg="#222831", fg="#B0BEC5", font=("Microsoft YaHei UI", 8)).pack(side="left")
        self._ignore_btns: Dict[int, tk.Button] = {}
        for s in range(1, 9):
            b = self._mini_btn(tb3, f"免{s}", lambda idx=s: self._cmd_toggle_ignore_slot(idx), "#37474F")
            b.pack(side="left", padx=1)
            self._ignore_btns[s] = b

    def _make_scrollable_tab(self, notebook: ttk.Notebook, title: str) -> tk.Frame:
        """创建带垂直滚动条的暗色标签页容器，保证小屏下参数不被截断。"""
        outer = tk.Frame(notebook, bg="#222831")
        notebook.add(outer, text=title)

        c = tk.Canvas(outer, bg="#222831", highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient="vertical", command=c.yview)
        inner = tk.Frame(c, bg="#222831", padx=10, pady=8)
        win_id = c.create_window((0, 0), window=inner, anchor="nw")

        def _on_cfg(_e: object = None) -> None:
            c.configure(scrollregion=c.bbox("all"))

        def _on_canvas_cfg(event: tk.Event) -> None:
            c.itemconfigure(win_id, width=event.width)

        inner.bind("<Configure>", _on_cfg)
        c.bind("<Configure>", _on_canvas_cfg)
        c.configure(yscrollcommand=sb.set)
        c.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        return inner

    def _build_right_tabs_panel(self, parent: tk.Frame) -> None:
        """构建右侧 5 个参数配置标签页：喂豆与能量花、补阵与安全、场上换植物、选卡换卡、设备校准飞书。"""
        nb = ttk.Notebook(parent)
        nb.pack(fill="both", expand=True, padx=4, pady=4)

        self._build_tab_feed(self._make_scrollable_tab(nb, "喂豆与能量花"))
        self._build_tab_replant_safety(self._make_scrollable_tab(nb, "补阵与安全"))
        self._build_tab_cell_swaps(self._make_scrollable_tab(nb, "场上换植物"))
        self._build_tab_card_swaps(self._make_scrollable_tab(nb, "选卡换卡"))
        self._build_tab_device_feishu(self._make_scrollable_tab(nb, "设备/校准/飞书"))

    def _add_form_row(self, parent: tk.Misc, label_text: str, widget_factory: Any) -> Any:
        """辅助排布一行中文标签与输入控件。"""
        row = tk.Frame(parent, bg="#222831")
        row.pack(fill="x", pady=2)
        tk.Label(row, text=label_text, bg="#222831", fg="#ECEFF1", font=("Microsoft YaHei UI", 9), width=22, anchor="w").pack(
            side="left"
        )
        w = widget_factory(row)
        w.pack(side="left", fill="x", expand=True)
        return w

    def _build_tab_feed(self, tab: tk.Frame) -> None:
        """构建【喂豆与能量花】参数面板（Boss 喂豆、普通关进度条喂豆、能量花补豆、Boss 抽卡）。"""
        # 1. Boss 关喂豆（与普通关喂豆时机完全独立，默认进战优先先喂压制僵王）
        grp_boss = ttk.LabelFrame(tab, text="Boss 关自动喂豆（独立时机 · 实测校验喂豆成功）", style="Dark.TLabelframe", padding=8)
        grp_boss.pack(fill="x", pady=(0, 8))

        self.var_boss_feed_on = tk.BooleanVar(value=True)
        tk.Checkbutton(
            grp_boss,
            text="开启 Boss 关自动喂能量豆（喂给左图标记的 [豆] 格）",
            variable=self.var_boss_feed_on,
            bg="#222831",
            fg="#FFE082",
            selectcolor="#1A1F26",
            activebackground="#222831",
            activeforeground="#FFE082",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(anchor="w")

        self.var_boss_feed_first = tk.BooleanVar(value=True)
        tk.Checkbutton(
            grp_boss,
            text="Boss 关一进入优先先喂豆（不等开局补阵延迟，第一时间压制僵王）",
            variable=self.var_boss_feed_first,
            bg="#222831",
            fg="#A5D6A7",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8, "bold"),
        ).pack(anchor="w")

        self.var_replant_eaten_feed = tk.BooleanVar(value=True)
        tk.Checkbutton(
            grp_boss,
            text="喂豆未生效且 [豆] 格植物被吃空时自动补种（多 [豆] 格自动切备选）",
            variable=self.var_replant_eaten_feed,
            bg="#222831",
            fg="#CFD8DC",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8),
        ).pack(anchor="w")

        self.var_stop_feed_boss_hp_empty = tk.BooleanVar(value=True)
        tk.Checkbutton(
            grp_boss,
            text="Boss 血条清空后自动停止喂豆（省豆防过关爆炸动画期继续交豆）",
            variable=self.var_stop_feed_boss_hp_empty,
            bg="#222831",
            fg="#80DEEA",
            selectcolor="#1A1F26",
            activebackground="#222831",
            activeforeground="#80DEEA",
            font=("Microsoft YaHei UI", 8, "bold"),
        ).pack(anchor="w")

        self.var_boss_start_delay = tk.DoubleVar(value=2.0)
        self._add_form_row(
            grp_boss,
            "Boss关进战延迟几秒开喂:",
            lambda p: tk.Spinbox(p, from_=0.0, to=20.0, increment=0.5, width=8, textvariable=self.var_boss_start_delay),
        )
        self.var_boss_max_feeds = tk.IntVar(value=0)
        self._add_form_row(
            grp_boss,
            "Boss关单局最多喂(0不限):",
            lambda p: tk.Spinbox(p, from_=0, to=99, width=8, textvariable=self.var_boss_max_feeds),
        )
        self.var_boss_feed_interval = tk.DoubleVar(value=4.5)
        self._add_form_row(
            grp_boss,
            "Boss关两次喂豆冷却(秒):",
            lambda p: tk.Spinbox(p, from_=0.5, to=60.0, increment=0.5, width=8, textvariable=self.var_boss_feed_interval),
        )
        self.var_boss_keep_beans = tk.IntVar(value=0)
        self._add_form_row(
            grp_boss,
            "Boss关保底留豆数:",
            lambda p: tk.Spinbox(p, from_=0, to=5, width=8, textvariable=self.var_boss_keep_beans),
        )
        self.var_feed_mode = tk.StringVar(value="tap")
        self._add_form_row(
            grp_boss,
            "喂豆操作方式:",
            lambda p: ttk.Combobox(p, textvariable=self.var_feed_mode, state="readonly", values=["tap", "drag"]),
        )
        self.lbl_boss_feed_cells = tk.Label(
            grp_boss, text="Boss 喂豆格：无", bg="#222831", fg="#FFD54F", font=("Microsoft YaHei UI", 8), anchor="w"
        )
        self.lbl_boss_feed_cells.pack(fill="x", pady=(3, 0))

        # 2. 普通关进度条喂豆（独立开局延迟 + 多区域独立计数）
        grp_norm = ttk.LabelFrame(tab, text="普通关按顶部进度条区间喂豆（独立时机 · 防跳变）", style="Dark.TLabelframe", padding=8)
        grp_norm.pack(fill="x", pady=(0, 8))

        self.var_norm_feed_on = tk.BooleanVar(value=False)
        tk.Checkbutton(
            grp_norm,
            text="开启普通关自动喂豆（需已校准顶部进度条）",
            variable=self.var_norm_feed_on,
            bg="#222831",
            fg="#80DEEA",
            selectcolor="#1A1F26",
            activebackground="#222831",
            activeforeground="#80DEEA",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(anchor="w")

        self.var_norm_use_boss_cells = tk.BooleanVar(value=True)
        tk.Checkbutton(
            grp_norm,
            text="普通关直接复用 Boss 喂豆格 [豆]（取消勾选可单独标 [普豆]）",
            variable=self.var_norm_use_boss_cells,
            command=self._redraw_canvas,
            bg="#222831",
            fg="#CFD8DC",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8),
        ).pack(anchor="w")

        self.var_norm_ranges = tk.StringVar(value="50-95")
        self.var_norm_dir = tk.StringVar(value="right_to_left")

        # 可视化多区域滑动进度条（1:1 模拟游戏顶部进度条，支持滑动新建多个喂豆区域）
        self.progress_slider = MultiRangeProgressSlider(
            grp_norm,
            on_change=self._on_progress_slider_changed,
            direction="right_to_left",
        )
        self.progress_slider.pack(fill="x", pady=(4, 4))

        ent_ranges = self._add_form_row(
            grp_norm,
            "区间文本同步(可手改):",
            lambda p: tk.Entry(p, textvariable=self.var_norm_ranges),
        )
        ent_ranges.bind("<Return>", self._on_ranges_entry_commit)
        ent_ranges.bind("<FocusOut>", self._on_ranges_entry_commit)

        cmb_dir = self._add_form_row(
            grp_norm,
            "进度条方向:",
            lambda p: ttk.Combobox(p, textvariable=self.var_norm_dir, state="readonly", values=["right_to_left", "left_to_right"]),
        )
        cmb_dir.bind("<<ComboboxSelected>>", self._on_progress_dir_changed)

        self.var_norm_start_delay = tk.DoubleVar(value=5.0)
        self._add_form_row(
            grp_norm,
            "普通关进战延迟几秒开喂:",
            lambda p: tk.Spinbox(p, from_=0.0, to=30.0, increment=0.5, width=8, textvariable=self.var_norm_start_delay),
        )
        self.var_norm_feeds_per_range = tk.IntVar(value=1)
        self._add_form_row(
            grp_norm,
            "每个划定区域喂几次:",
            lambda p: tk.Spinbox(p, from_=0, to=10, width=8, textvariable=self.var_norm_feeds_per_range),
        )
        self.var_norm_max_feeds = tk.IntVar(value=0)
        self._add_form_row(
            grp_norm,
            "单局总喂豆上限(0=不限):",
            lambda p: tk.Spinbox(p, from_=0, to=20, width=8, textvariable=self.var_norm_max_feeds),
        )
        self.var_norm_interval = tk.DoubleVar(value=8.0)
        self._add_form_row(
            grp_norm,
            "普通关喂豆冷却(秒):",
            lambda p: tk.Spinbox(p, from_=1.0, to=60.0, increment=0.5, width=8, textvariable=self.var_norm_interval),
        )
        self.var_norm_keep_beans = tk.IntVar(value=0)
        self._add_form_row(
            grp_norm,
            "普通关保底留豆数:",
            lambda p: tk.Spinbox(p, from_=0, to=5, width=8, textvariable=self.var_norm_keep_beans),
        )
        self.var_norm_confirm_frames = tk.IntVar(value=2)
        self._add_form_row(
            grp_norm,
            "区间防跳变确认帧数:",
            lambda p: tk.Spinbox(p, from_=1, to=5, width=8, textvariable=self.var_norm_confirm_frames),
        )
        self.lbl_norm_feed_cells = tk.Label(
            grp_norm, text="普通关喂豆格：复用 Boss 喂豆格", bg="#222831", fg="#80DEEA", font=("Microsoft YaHei UI", 8), anchor="w"
        )
        self.lbl_norm_feed_cells.pack(fill="x", pady=(3, 0))

        # 3. 能量花自动补豆
        grp_lily = ttk.LabelFrame(tab, text="能量花自动补充能量豆（开关与起补豆数设置）", style="Dark.TLabelframe", padding=8)
        grp_lily.pack(fill="x", pady=(0, 8))

        self.var_lily_on = tk.BooleanVar(value=True)
        tk.Checkbutton(
            grp_lily,
            text="开启能量花自动补充能量豆（取消勾选则全程关闭补豆）",
            variable=self.var_lily_on,
            bg="#222831",
            fg="#A5D6A7",
            selectcolor="#1A1F26",
            activebackground="#222831",
            activeforeground="#A5D6A7",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(anchor="w")

        self.var_lily_slow_1x = tk.BooleanVar(value=False)
        tk.Checkbutton(
            grp_lily,
            text="种能量花收豆时临时切回 1 倍速，收完自动恢复 2 倍速（免额外截图，自动复用加速键）",
            variable=self.var_lily_slow_1x,
            bg="#222831",
            fg="#80DEEA",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8),
        ).pack(anchor="w")

        self.var_normal_lily_trigger = tk.IntVar(value=4)
        self._add_form_row(
            grp_lily,
            "普通关豆数<=几颗开始补:",
            lambda p: tk.Spinbox(p, from_=0, to=7, width=8, textvariable=self.var_normal_lily_trigger),
        )
        self.var_pf_reserve = tk.IntVar(value=0)
        self._add_form_row(
            grp_lily,
            "普通关补到几颗停(0=满):",
            lambda p: tk.Spinbox(p, from_=0, to=8, width=8, textvariable=self.var_pf_reserve),
        )
        self.var_boss_lily_trigger = tk.IntVar(value=0)
        self._add_form_row(
            grp_lily,
            "Boss关豆数<=几颗开始补:",
            lambda p: tk.Spinbox(p, from_=0, to=7, width=8, textvariable=self.var_boss_lily_trigger),
        )
        self.var_lily_start_delay = tk.DoubleVar(value=7.0)
        self._add_form_row(
            grp_lily,
            "开局延迟几秒再种花:",
            lambda p: tk.Spinbox(p, from_=1.0, to=30.0, increment=0.5, width=8, textvariable=self.var_lily_start_delay),
        )
        self.var_lily_stop_pct = tk.IntVar(value=92)
        self._add_form_row(
            grp_lily,
            "普通关进度>=几%停补(0不限):",
            lambda p: tk.Spinbox(p, from_=0, to=100, width=8, textvariable=self.var_lily_stop_pct),
        )
        self.var_lily_slot_cd = tk.DoubleVar(value=10.0)
        self._add_form_row(
            grp_lily,
            "单槽种后冷却保护(秒):",
            lambda p: tk.Spinbox(p, from_=3.0, to=60.0, increment=1.0, width=8, textvariable=self.var_lily_slot_cd),
        )
        self.var_lily_collect_delay = tk.DoubleVar(value=0.55)
        self._add_form_row(
            grp_lily,
            "种下后首轮收豆延迟(秒):",
            lambda p: tk.Spinbox(p, from_=0.3, to=2.0, increment=0.05, width=8, textvariable=self.var_lily_collect_delay),
        )
        self.var_pf_green_th = tk.DoubleVar(value=0.12)
        self._add_form_row(
            grp_lily,
            "豆槽有豆亮绿占比阈值:",
            lambda p: tk.Spinbox(p, from_=0.04, to=0.50, increment=0.02, width=8, textvariable=self.var_pf_green_th),
        )

        # 4. Boss 抽卡补给
        grp_buff = ttk.LabelFrame(tab, text="Boss 关前免费抽卡设置", style="Dark.TLabelframe", padding=8)
        grp_buff.pack(fill="x", pady=(0, 6))
        self.var_default_buff_slot = tk.IntVar(value=1)
        self._add_form_row(
            grp_buff,
            "兜底默认免费槽位(1~5):",
            lambda p: tk.Spinbox(p, from_=1, to=5, width=8, textvariable=self.var_default_buff_slot),
        )

    def _build_tab_replant_safety(self, tab: tk.Frame) -> None:
        """构建【补阵与安全】参数面板（开局自动补阵、小推车、按行存活防线保护、重开与基础运行）。"""
        # 1. 自动补阵
        grp_rep = ttk.LabelFrame(tab, text="开局单次自动补阵", style="Dark.TLabelframe", padding=8)
        grp_rep.pack(fill="x", pady=(0, 8))

        self.var_replant_on = tk.BooleanVar(value=True)
        tk.Checkbutton(
            grp_rep,
            text="开启新关开局自动补种被吃空的植物",
            variable=self.var_replant_on,
            bg="#222831",
            fg="#A5D6A7",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(anchor="w")

        self.var_replant_only_empty = tk.BooleanVar(value=True)
        tk.Checkbutton(
            grp_rep,
            text="仅在植物被吃空时补种（忽略残血/开火动画，强烈推荐）",
            variable=self.var_replant_only_empty,
            bg="#222831",
            fg="#CFD8DC",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8),
        ).pack(anchor="w")

        tk.Label(grp_rep, text="普通关限定补阵列（全不勾 = 全部受监控格）:", bg="#222831", fg="#B0BEC5", font=("Microsoft YaHei UI", 8)).pack(
            anchor="w", pady=(4, 1)
        )
        rep_col_row = tk.Frame(grp_rep, bg="#222831")
        rep_col_row.pack(fill="x")
        self.var_replant_cols: Dict[int, tk.BooleanVar] = {}
        for c in range(1, 10):
            v = tk.BooleanVar(value=False)
            self.var_replant_cols[c] = v
            tk.Checkbutton(
                rep_col_row,
                text=str(c),
                variable=v,
                command=self._redraw_canvas,
                bg="#222831",
                fg="#ECEFF1",
                selectcolor="#1A1F26",
                activebackground="#222831",
            ).pack(side="left", padx=1)

        # Boss 关独立限定补阵列（开启后 Boss 关仅补勾选的列，其余列等 Boss 关通过后回普通关自动补齐）
        self.var_boss_replant_cols_on = tk.BooleanVar(value=False)
        tk.Checkbutton(
            grp_rep,
            text="Boss 关仅补指定列（其余列等 Boss 关通过后回普通关再补）",
            variable=self.var_boss_replant_cols_on,
            command=self._redraw_canvas,
            bg="#222831",
            fg="#FFD54F",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8, "bold"),
        ).pack(anchor="w", pady=(5, 1))
        boss_rep_col_row = tk.Frame(grp_rep, bg="#222831")
        boss_rep_col_row.pack(fill="x")
        self.var_boss_replant_cols: Dict[int, tk.BooleanVar] = {}
        for c in range(1, 10):
            bv = tk.BooleanVar(value=False)
            self.var_boss_replant_cols[c] = bv

            def _on_boss_col_click(col_var: tk.BooleanVar = bv) -> None:
                # 勾选任意 Boss 补阵列时若主开关未开启则自动开启，减少漏勾误解
                if col_var.get() and not self.var_boss_replant_cols_on.get():
                    self.var_boss_replant_cols_on.set(True)
                self._redraw_canvas()

            tk.Checkbutton(
                boss_rep_col_row,
                text=str(c),
                variable=bv,
                command=_on_boss_col_click,
                bg="#222831",
                fg="#FFE082",
                selectcolor="#1A1F26",
                activebackground="#222831",
            ).pack(side="left", padx=1)
        tk.Label(
            grp_rep,
            text="提示：开启上面开关后，勾选列=Boss关仅补这些列；全不勾=Boss关不补阵，过关回普通关统一补齐。",
            bg="#222831",
            fg="#90A4AE",
            font=("Microsoft YaHei UI", 7),
        ).pack(anchor="w", pady=(0, 3))

        self.var_replant_delay = tk.DoubleVar(value=5.0)
        self._add_form_row(
            grp_rep,
            "开局扫描等待过场(秒):",
            lambda p: tk.Spinbox(p, from_=1.0, to=15.0, increment=0.5, width=8, textvariable=self.var_replant_delay),
        )
        self.var_max_replant_cells = tk.IntVar(value=10)
        self._add_form_row(
            grp_rep,
            "单次最大补种数(熔断):",
            lambda p: tk.Spinbox(p, from_=1, to=45, width=8, textvariable=self.var_max_replant_cells),
        )
        self.var_detail_max = tk.DoubleVar(value=0.52)
        self._add_form_row(
            grp_rep,
            "被吃空纹理比上限:",
            lambda p: tk.Spinbox(p, from_=0.25, to=0.80, increment=0.02, width=8, textvariable=self.var_detail_max),
        )
        self.var_slot_min_sat = tk.DoubleVar(value=45.0)
        self._add_form_row(
            grp_rep,
            "卡槽就绪最小饱和度:",
            lambda p: tk.Spinbox(p, from_=10.0, to=150.0, increment=5.0, width=8, textvariable=self.var_slot_min_sat),
        )
        self.var_slot_min_val = tk.DoubleVar(value=65.0)
        self._add_form_row(
            grp_rep,
            "卡槽就绪最小亮度:",
            lambda p: tk.Spinbox(p, from_=20.0, to=200.0, increment=5.0, width=8, textvariable=self.var_slot_min_val),
        )

        # 2. 小推车与按行存活防线保护
        grp_safe = ttk.LabelFrame(tab, text="小推车与按行存活防线保护", style="Dark.TLabelframe", padding=8)
        grp_safe.pack(fill="x", pady=(0, 8))

        self.var_mower_on = tk.BooleanVar(value=True)
        tk.Checkbutton(
            grp_safe,
            text="开启左侧 5 行小推车监控（已内置全屏闪光防误判）",
            variable=self.var_mower_on,
            bg="#222831",
            fg="#FFCC80",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(anchor="w")

        self.var_restart_on_mower = tk.BooleanVar(value=True)
        tk.Checkbutton(
            grp_safe,
            text="小推车触发后自动重开本关（连续失败达上限则暂停发飞书）",
            variable=self.var_restart_on_mower,
            bg="#222831",
            fg="#CFD8DC",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8),
        ).pack(anchor="w")

        self.var_mower_th = tk.DoubleVar(value=0.52)
        self._add_form_row(
            grp_safe,
            "小推车存在相似度阈值:",
            lambda p: tk.Spinbox(p, from_=0.25, to=0.85, increment=0.02, width=8, textvariable=self.var_mower_th),
        )
        self.var_mower_frames = tk.IntVar(value=3)
        self._add_form_row(
            grp_safe,
            "小推车消失确认帧数:",
            lambda p: tk.Spinbox(p, from_=1, to=8, width=8, textvariable=self.var_mower_frames),
        )

        watch_hdr = tk.Frame(grp_safe, bg="#222831")
        watch_hdr.pack(fill="x", pady=(6, 1))
        tk.Label(
            watch_hdr,
            text="按行存活少于几棵即重开（各行之间为【或】关系：任意一行不足即重开；0=不监控，上限按该行实际植物数封顶）:",
            bg="#222831",
            fg="#90CAF9",
            font=("Microsoft YaHei UI", 8, "bold"),
            wraplength=310,
            justify="left",
        ).pack(side="left", anchor="w")

        def _cmd_clear_watch_min_alive() -> None:
            ok = messagebox.askyesno(
                "确认清零按行重开规则",
                "是否确认将全部 1~5 行的「最少存活重开数」清零？\n影响：清零后将关闭按行存活植物数触发自动重开。",
                parent=self.root,
            )
            if not ok:
                return
            for var_r in self.var_watch_row_min.values():
                var_r.set(0)
            self._redraw_canvas()

        def _cmd_set_all_watch_rows() -> None:
            cur_vals = [v.get() for v in self.var_watch_row_min.values()]
            init_v = cur_vals[0] if cur_vals else 3
            val = simpledialog.askinteger(
                "全行统一设置最少存活数",
                "请输入 1~5 行统一的最少存活植物数（0~9）：\n说明：某行当前存活少于该数即重开；填 0 表示全部关闭。",
                initialvalue=max(0, min(9, int(init_v))),
                minvalue=0,
                maxvalue=9,
                parent=self.root,
            )
            if val is None:
                return
            if val == 0:
                _cmd_clear_watch_min_alive()
                return
            for var_r in self.var_watch_row_min.values():
                var_r.set(int(val))
            self._redraw_canvas()

        self._mini_btn(watch_hdr, "全清(0)", _cmd_clear_watch_min_alive, "#546E7A").pack(side="right", padx=2)
        self._mini_btn(watch_hdr, "全行统一", _cmd_set_all_watch_rows, "#1565C0").pack(side="right", padx=2)

        # 单排展示第 1~5 行的最少存活植物数输入框（0~9，默认每行 3 棵），支持每行独立调整
        self.var_watch_row_min: Dict[int, tk.IntVar] = {}
        w_row = tk.Frame(grp_safe, bg="#222831")
        w_row.pack(fill="x", pady=2)
        for r in range(1, 6):
            v = tk.IntVar(value=3)
            self.var_watch_row_min[r] = v
            cell_f = tk.Frame(w_row, bg="#222831")
            cell_f.pack(side="left", padx=(0, 10))
            tk.Label(
                cell_f,
                text=f"{r}行<",
                bg="#222831",
                fg="#ECEFF1",
                font=("Microsoft YaHei UI", 8),
            ).pack(side="left")
            tk.Spinbox(
                cell_f,
                from_=0,
                to=9,
                width=2,
                textvariable=v,
                command=self._redraw_canvas,
            ).pack(side="left")

        self.var_watch_boss_only = tk.BooleanVar(value=False)
        tk.Checkbutton(
            grp_safe,
            text="仅在 Boss 关启用按行存活数重开（不勾 = 普通关与 Boss 关均生效）",
            variable=self.var_watch_boss_only,
            bg="#222831",
            fg="#FFD54F",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8),
        ).pack(anchor="w", pady=(2, 2))

        self.var_dmg_require_low_detail = tk.BooleanVar(value=True)
        tk.Checkbutton(
            grp_safe,
            text="按行受损监控结合低纹理校验（杜绝植物开火/紫瓷砖特效误判重开）",
            variable=self.var_dmg_require_low_detail,
            bg="#222831",
            fg="#A5D6A7",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8),
        ).pack(anchor="w")

        self.var_dmg_th = tk.DoubleVar(value=0.48)
        self._add_form_row(
            grp_safe,
            "行受损相似度阈值:",
            lambda p: tk.Spinbox(p, from_=0.20, to=0.80, increment=0.02, width=8, textvariable=self.var_dmg_th),
        )
        self.var_dmg_frames = tk.IntVar(value=2)
        self._add_form_row(
            grp_safe,
            "行受损连续确认帧数:",
            lambda p: tk.Spinbox(p, from_=1, to=6, width=8, textvariable=self.var_dmg_frames),
        )
        self.var_max_retries = tk.IntVar(value=5)
        self._add_form_row(
            grp_safe,
            "单关连续重开上限:",
            lambda p: tk.Spinbox(p, from_=1, to=20, width=8, textvariable=self.var_max_retries),
        )
        self.var_restart_method = tk.StringVar(value=RESTART_METHOD_LABELS["pause_restart"])
        self._add_form_row(
            grp_safe,
            "重开本关方式:",
            lambda p: ttk.Combobox(
                p,
                textvariable=self.var_restart_method,
                state="readonly",
                values=list(RESTART_METHOD_LABELS.values()),
            ),
        )

        # 3. 通用运行参数
        grp_bot = ttk.LabelFrame(tab, text="通用节奏与看门狗", style="Dark.TLabelframe", padding=8)
        grp_bot.pack(fill="x", pady=(0, 6))
        self.var_auto_speed = tk.BooleanVar(value=True)
        tk.Checkbutton(
            grp_bot,
            text="进入战斗自动点二倍速",
            variable=self.var_auto_speed,
            bg="#222831",
            fg="#ECEFF1",
            selectcolor="#1A1F26",
            activebackground="#222831",
        ).pack(anchor="w")

        self.var_boss_disable_speed = tk.BooleanVar(value=False)
        tk.Checkbutton(
            grp_bot,
            text="Boss 关不开启二倍速（普通关 2x，进入 Boss 关自动保持/切回 1 倍速）",
            variable=self.var_boss_disable_speed,
            bg="#222831",
            fg="#FFD54F",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8),
        ).pack(anchor="w")

        self.var_click_right_flag = tk.BooleanVar(value=True)
        tk.Checkbutton(
            grp_bot,
            text="进战开局自动点击右侧旗子（提前来波；需标定坐标或截 btn_right_flag）",
            variable=self.var_click_right_flag,
            bg="#222831",
            fg="#FFE082",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8, "bold"),
        ).pack(anchor="w")
        self.var_right_flag_delay = tk.DoubleVar(value=1.5)
        self._add_form_row(
            grp_bot,
            "开局点右侧旗子延迟(秒):",
            lambda p: tk.Spinbox(p, from_=0.0, to=15.0, increment=0.5, width=8, textvariable=self.var_right_flag_delay),
        )
        self.lbl_right_flag_status = tk.Label(
            grp_bot, text="", bg="#222831", fg="#FFD54F", font=("Microsoft YaHei UI", 8), anchor="w"
        )
        self.lbl_right_flag_status.pack(fill="x", pady=(1, 3))
        self.var_boss_every = tk.IntVar(value=5)
        self._add_form_row(
            grp_bot,
            "每隔几关出现 Boss 关:",
            lambda p: tk.Spinbox(p, from_=1, to=20, width=8, textvariable=self.var_boss_every),
        )
        self.var_poll_sec = tk.DoubleVar(value=2.0)
        self._add_form_row(
            grp_bot,
            "主循环截屏间隔(秒):",
            lambda p: tk.Spinbox(p, from_=0.5, to=10.0, increment=0.5, width=8, textvariable=self.var_poll_sec),
        )
        self.var_watchdog_min = tk.IntVar(value=10)
        self._add_form_row(
            grp_bot,
            "防卡死看门狗超时(分钟):",
            lambda p: tk.Spinbox(p, from_=2, to=60, width=8, textvariable=self.var_watchdog_min),
        )

    def _build_tab_cell_swaps(self, tab: tk.Frame) -> None:
        """构建【场上换植物（铲旧种新 + Boss 关临时换/普关自动恢复）】管理面板。"""
        tk.Label(
            tab,
            text="说明：在左侧 5×9 地图选格后，用画布下方【场上换植物】加入队列（可填 >=关 设置从第几关起生效，1=全程）。\n"
            "选择【Boss关换·普关恢复】会自动记忆该格原普通关植物：Boss 关开局换上目标植物，打完回到普通关自动铲回原植物！\n"
            "（选中任务点下方【⚙ 恢复/起效关】可随时调整普通关恢复卡槽与起始生效关数）",
            bg="#222831",
            fg="#CFD8DC",
            font=("Microsoft YaHei UI", 8),
            justify="left",
            wraplength=440,
        ).pack(anchor="w", pady=(0, 6))

        btn_row = tk.Frame(tab, bg="#222831")
        btn_row.pack(fill="x", pady=(0, 6))
        self._mini_btn(btn_row, "💾 保存换植物", self._cmd_save_cell_swaps, "#2E7D32").pack(side="left", padx=2)
        self._mini_btn(btn_row, "📍 标定铲子", self._cmd_calib_shovel, "#1565C0").pack(side="left", padx=2)
        self._mini_btn(btn_row, "⚙ 恢复/起效关", self._cmd_edit_cell_swap_restore, "#00695C").pack(side="left", padx=2)
        self._mini_btn(btn_row, "启用/停用", self._cmd_toggle_cell_swap_item, "#455A64").pack(side="left", padx=2)
        self._mini_btn(btn_row, "删除选中", self._cmd_delete_cell_swap_item, "#C62828").pack(side="left", padx=2)
        self._mini_btn(btn_row, "清空全部", self._cmd_clear_all_cell_swaps, "#8E0000").pack(side="left", padx=2)

        cols = ("cell", "action", "trigger", "min_lvl", "restore", "status")
        self.tree_cell_swaps = ttk.Treeview(tab, columns=cols, show="headings", height=14)
        self.tree_cell_swaps.heading("cell", text="位置")
        self.tree_cell_swaps.heading("action", text="替换动作")
        self.tree_cell_swaps.heading("trigger", text="触发时机")
        self.tree_cell_swaps.heading("min_lvl", text="起效关")
        self.tree_cell_swaps.heading("restore", text="普通关恢复")
        self.tree_cell_swaps.heading("status", text="状态")
        self.tree_cell_swaps.column("cell", width=58, anchor="center")
        self.tree_cell_swaps.column("action", width=84, anchor="center")
        self.tree_cell_swaps.column("trigger", width=98, anchor="center")
        self.tree_cell_swaps.column("min_lvl", width=56, anchor="center")
        self.tree_cell_swaps.column("restore", width=84, anchor="center")
        self.tree_cell_swaps.column("status", width=52, anchor="center")
        self.tree_cell_swaps.pack(fill="both", expand=True)
        # 双击任务行直接打开【普通关恢复与起效关】编辑窗，提升编辑效率
        self.tree_cell_swaps.bind("<Double-1>", lambda _e: self._cmd_edit_cell_swap_restore())

        # 场上换植物保存状态指示条（展示已落盘条数与最近保存时间，重启脚本自动加载）
        self.lbl_cell_swap_save_status = tk.Label(
            tab, text="", bg="#222831", fg="#A5D6A7", font=("Microsoft YaHei UI", 8, "bold"), anchor="w"
        )
        self.lbl_cell_swap_save_status.pack(fill="x", pady=(5, 0))

        self.lbl_shovel_status = tk.Label(tab, text="", bg="#222831", fg="#FFD54F", font=("Microsoft YaHei UI", 8), anchor="w")
        self.lbl_shovel_status.pack(fill="x", pady=(3, 0))

    def _build_tab_card_swaps(self, tab: tk.Frame) -> None:
        """构建【选卡阶段自动换卡】面板与共享植物卡片库管理器。"""
        self.var_card_swap_on = tk.BooleanVar(value=False)
        tk.Checkbutton(
            tab,
            text="开启选卡阶段自动换卡（如普通关与 Boss 关自动切不同植物卡）",
            variable=self.var_card_swap_on,
            bg="#222831",
            fg="#FFE082",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(anchor="w")

        self.var_click_last_sel = tk.BooleanVar(value=True)
        tk.Checkbutton(
            tab,
            text="选卡时先点击「上次选择」再执行换卡",
            variable=self.var_click_last_sel,
            bg="#222831",
            fg="#CFD8DC",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8),
        ).pack(anchor="w", pady=(0, 6))

        # 共享卡片库（所有存档、所有世界共用，截取一次永久复用）
        grp_bank = ttk.LabelFrame(tab, text="共享植物卡片图库（全存档与全世界共用）", style="Dark.TLabelframe", padding=6)
        grp_bank.pack(fill="x", pady=(0, 8))
        bank_row = tk.Frame(grp_bank, bg="#222831")
        bank_row.pack(fill="x")
        self.var_bank_card = tk.StringVar()
        self.cmb_bank_card = ttk.Combobox(bank_row, textvariable=self.var_bank_card, width=16, state="readonly")
        self.cmb_bank_card.pack(side="left", padx=(0, 4))
        self._mini_btn(bank_row, "📷 截新植物卡", self._cmd_capture_card_bank, "#0277BD").pack(side="left", padx=2)
        self._mini_btn(bank_row, "🖼 导入卡片", self._cmd_import_card_bank, "#455A64").pack(side="left", padx=2)
        self._mini_btn(bank_row, "删除此卡", self._cmd_delete_card_bank, "#C62828").pack(side="left", padx=2)

        # 添加换卡规则表单
        grp_add = ttk.LabelFrame(tab, text="新增选卡换卡规则（本存档本世界独立生效）", style="Dark.TLabelframe", padding=6)
        grp_add.pack(fill="x", pady=(0, 8))

        self.var_rule_scope = tk.StringVar(value=CARD_SWAP_SCOPE_LABELS["boss"])
        self._add_form_row(
            grp_add,
            "适用关卡类型:",
            lambda p: ttk.Combobox(p, textvariable=self.var_rule_scope, state="readonly", values=list(CARD_SWAP_SCOPE_LABELS.values())),
        )
        self.var_rule_slot = tk.StringVar(value="替换卡槽 #8")
        self._add_form_row(
            grp_add,
            "要替换的卡槽:",
            lambda p: ttk.Combobox(
                p,
                textvariable=self.var_rule_slot,
                state="readonly",
                values=["不卸旧卡(补空槽)"] + [f"替换卡槽 #{i}" for i in range(1, 9)],
            ),
        )
        self.var_rule_card_name = tk.StringVar()
        self.cmb_rule_card = self._add_form_row(
            grp_add,
            "换入植物(卡片库):",
            lambda p: ttk.Combobox(p, textvariable=self.var_rule_card_name, state="normal"),
        )
        self.var_rule_min_level = tk.IntVar(value=1)
        self._add_form_row(
            grp_add,
            "起效关数(>=第几关,1=全程):",
            lambda p: tk.Spinbox(p, from_=1, to=999, width=8, textvariable=self.var_rule_min_level),
        )

        pt_row = tk.Frame(grp_add, bg="#222831")
        pt_row.pack(fill="x", pady=3)
        self.lbl_rule_point = tk.Label(pt_row, text="固定坐标兜底：未设", bg="#222831", fg="#B0BEC5", font=("Microsoft YaHei UI", 8))
        self.lbl_rule_point.pack(side="left")
        self._mini_btn(pt_row, "📍 选卡画面拾取坐标", self._cmd_pick_card_point, "#455A64").pack(side="right", padx=2)
        self._mini_btn(pt_row, "清除坐标", self._cmd_clear_card_point, "#616161").pack(side="right", padx=2)

        self._mini_btn(grp_add, "+ 添加到换卡规则列表", self._cmd_add_card_swap_rule, "#2E7D32").pack(anchor="e", pady=(4, 0))

        # 规则列表
        cols = ("scope", "slot", "card", "min_lvl", "pt", "enabled")
        self.tree_card_swaps = ttk.Treeview(tab, columns=cols, show="headings", height=8)
        self.tree_card_swaps.heading("scope", text="关卡")
        self.tree_card_swaps.heading("slot", text="卡槽")
        self.tree_card_swaps.heading("card", text="换入植物")
        self.tree_card_swaps.heading("min_lvl", text="起效关")
        self.tree_card_swaps.heading("pt", text="兜底坐标")
        self.tree_card_swaps.heading("enabled", text="状态")
        self.tree_card_swaps.column("scope", width=66, anchor="center")
        self.tree_card_swaps.column("slot", width=50, anchor="center")
        self.tree_card_swaps.column("card", width=92, anchor="center")
        self.tree_card_swaps.column("min_lvl", width=56, anchor="center")
        self.tree_card_swaps.column("pt", width=72, anchor="center")
        self.tree_card_swaps.column("enabled", width=48, anchor="center")
        self.tree_card_swaps.pack(fill="both", expand=True, pady=(0, 4))

        act_row = tk.Frame(tab, bg="#222831")
        act_row.pack(fill="x")
        self._mini_btn(act_row, "💾 保存换卡规则", self._cmd_save_card_swaps, "#2E7D32").pack(side="left", padx=2)
        self._mini_btn(act_row, "🔢 改起效关", self._cmd_edit_card_swap_min_level, "#00695C").pack(side="left", padx=2)
        self._mini_btn(act_row, "启用/停用", self._cmd_toggle_card_swap_rule, "#455A64").pack(side="left", padx=2)
        self._mini_btn(act_row, "删除选中规则", self._cmd_delete_card_swap_rule, "#C62828").pack(side="left", padx=2)

    def _build_tab_device_feishu(self, tab: tk.Frame) -> None:
        """构建【设备/校准/飞书】全局设置与一键纯中文校准向导面板。"""
        # 1. 共享校准向导（一次校准，全部存档与世界共享）
        grp_cal = ttk.LabelFrame(tab, text="设备共享校准与模板（全存档/全世界共用一次即可）", style="Dark.TLabelframe", padding=8)
        grp_cal.pack(fill="x", pady=(0, 8))

        g1 = tk.Frame(grp_cal, bg="#222831")
        g1.pack(fill="x", pady=2)
        self._mini_btn(g1, "1. 校准5×9草坪与卡槽", lambda: self._run_calib_action("layout"), "#1565C0").pack(
            side="left", fill="x", expand=True, padx=2
        )
        self._mini_btn(g1, "2. 截取按钮/界面模板", self._cmd_open_template_picker, "#1565C0").pack(
            side="left", fill="x", expand=True, padx=2
        )

        g2 = tk.Frame(grp_cal, bg="#222831")
        g2.pack(fill="x", pady=2)
        self._mini_btn(g2, "3. 标定Boss免费抽卡位", lambda: self._run_calib_action("buff"), "#00695C").pack(
            side="left", fill="x", expand=True, padx=2
        )
        self._mini_btn(g2, "4. 校准顶部进度条", lambda: self._run_calib_action("progress"), "#00695C").pack(
            side="left", fill="x", expand=True, padx=2
        )

        g3 = tk.Frame(grp_cal, bg="#222831")
        g3.pack(fill="x", pady=2)
        self._mini_btn(g3, "5. 校准底部能量豆圆洞", lambda: self._run_calib_action("pf"), "#00695C").pack(
            side="left", fill="x", expand=True, padx=2
        )
        self._mini_btn(g3, "6. 标定铲子按钮坐标", self._cmd_calib_shovel, "#00695C").pack(
            side="left", fill="x", expand=True, padx=2
        )

        g4 = tk.Frame(grp_cal, bg="#222831")
        g4.pack(fill="x", pady=2)
        self._mini_btn(g4, "7. 标定开局右侧旗子坐标（全存档/世界共享）", self._cmd_calib_right_flag, "#E65100").pack(
            side="left", fill="x", expand=True, padx=2
        )

        # 2. ADB 设备连接配置
        grp_adb = ttk.LabelFrame(tab, text="ADB 模拟器/真机连接设置", style="Dark.TLabelframe", padding=8)
        grp_adb.pack(fill="x", pady=(0, 8))
        self.var_adb_path = tk.StringVar(value="adb")
        self._add_form_row(grp_adb, "ADB 路径:", lambda p: tk.Entry(p, textvariable=self.var_adb_path))
        self.var_adb_mode = tk.StringVar(value="auto")
        self._add_form_row(
            grp_adb,
            "连接模式:",
            lambda p: ttk.Combobox(p, textvariable=self.var_adb_mode, state="readonly", values=["auto", "emulator", "usb", "wifi"]),
        )
        self.var_adb_serial = tk.StringVar(value="")
        self._add_form_row(grp_adb, "设备序列号/端口:", lambda p: tk.Entry(p, textvariable=self.var_adb_serial))
        self._mini_btn(grp_adb, "🔍 扫描在线设备并填入", self._cmd_scan_adb_devices, "#455A64").pack(anchor="e", pady=(3, 0))

        # 3. 飞书纯文本通知设置
        grp_fs = ttk.LabelFrame(tab, text="飞书群机器人纯文本通知", style="Dark.TLabelframe", padding=8)
        grp_fs.pack(fill="x", pady=(0, 8))
        self.var_fs_enabled = tk.BooleanVar(value=True)
        tk.Checkbutton(
            grp_fs,
            text="开启飞书纯文本告警与进度播报",
            variable=self.var_fs_enabled,
            bg="#222831",
            fg="#ECEFF1",
            selectcolor="#1A1F26",
            activebackground="#222831",
        ).pack(anchor="w")
        self.var_fs_webhook = tk.StringVar()
        self._add_form_row(grp_fs, "Webhook 地址:", lambda p: tk.Entry(p, textvariable=self.var_fs_webhook))
        self.var_fs_secret = tk.StringVar()
        self._add_form_row(grp_fs, "签名密钥(可选):", lambda p: tk.Entry(p, textvariable=self.var_fs_secret, show="*"))
        self.var_fs_prefix = tk.StringVar(value="[PVZ2无尽]")
        self._add_form_row(grp_fs, "关键词前缀:", lambda p: tk.Entry(p, textvariable=self.var_fs_prefix))
        self.var_fs_report_n = tk.IntVar(value=5)
        self._add_form_row(
            grp_fs,
            "每通几关发进度播报(0关):",
            lambda p: tk.Spinbox(p, from_=0, to=50, width=8, textvariable=self.var_fs_report_n),
        )

        fs_btn_row = tk.Frame(grp_fs, bg="#222831")
        fs_btn_row.pack(fill="x", pady=(6, 0))
        self._mini_btn(fs_btn_row, "📤 测试飞书通知", self._cmd_test_feishu, "#00838F").pack(side="left", padx=2)
        self._mini_btn(fs_btn_row, "💾 保存全局设备与飞书配置", self._cmd_save_global_settings, "#2E7D32").pack(
            side="right", padx=2
        )

    # ==========================================================================
    # 设备 / 存档 / 世界 三层数据加载与持久化
    # ==========================================================================

    def _refresh_profile_list(self) -> None:
        """刷新顶部设备 Profile 下拉选项。"""
        profiles = list_endless_profiles(self.root_dir)
        if self.profile_name not in profiles:
            profiles.append(self.profile_name)
        profiles.sort()
        self.cmb_profile["values"] = profiles
        self.var_profile.set(self.profile_name)
        self._update_calib_warning_banner()

    def _update_calib_warning_banner(self) -> None:
        """更新顶部校准状态与铲子按钮提示。"""
        if self.profile_calibrated:
            self.lbl_calib_warn.config(
                text=f"校准就绪 ({self.profile.screen_width}×{self.profile.screen_height} | 豆槽:{len(self.profile.plant_food_rects)} | 推车:{len(self.profile.lawnmower_rects)})",
                fg="#81C784",
            )
        else:
            self.lbl_calib_warn.config(
                text="⚠ 尚未校准该设备：请切至【设备/校准/飞书】完成首次校准",
                fg="#FFB74D",
            )
        shovel_pt = self.profile.buttons.get("shovel")
        tpl_shovel = (get_profile_dir(self.profile_name, scope="endless", root=self.root_dir) / "templates" / "btn_shovel.png").is_file()
        if shovel_pt is not None:
            self.lbl_shovel_status.config(text=f"铲子已就绪：固定坐标 ({shovel_pt.x}, {shovel_pt.y})" + (" + 模板" if tpl_shovel else ""), fg="#A5D6A7")
        elif tpl_shovel:
            self.lbl_shovel_status.config(text="铲子已就绪：已截取 btn_shovel 模板", fg="#A5D6A7")
        else:
            self.lbl_shovel_status.config(text="提示：尚未标定铲子坐标或 btn_shovel 模板（执行场上换植物前请先点上方【标定铲子按钮坐标】）", fg="#FFD54F")

        flag_pt = self.profile.buttons.get("right_flag")
        tpl_flag = (get_profile_dir(self.profile_name, scope="endless", root=self.root_dir) / "templates" / "btn_right_flag.png").is_file()
        if flag_pt is not None:
            self.lbl_right_flag_status.config(
                text=f"右侧旗子已就绪：固定坐标 ({flag_pt.x}, {flag_pt.y})" + (" + 模板" if tpl_flag else ""),
                fg="#A5D6A7",
            )
        elif tpl_flag:
            self.lbl_right_flag_status.config(text="右侧旗子已就绪：已截取 btn_right_flag 模板", fg="#A5D6A7")
        else:
            self.lbl_right_flag_status.config(
                text="右侧旗子未标定：请到【设备/校准/飞书】点【7. 标定开局右侧旗子坐标】或截 btn_right_flag",
                fg="#FFD54F",
            )

    def _load_initial_save_and_world(self) -> None:
        """加载设备下全部存档，若首次使用则自动无损迁移旧数据或创建默认存档与默认世界。"""
        saves = list_saves(self.profile_name, root=self.root_dir, base_app_cfg=self.app_cfg)
        if not saves:
            default_save = create_save(self.profile_name, "默认存档", root=self.root_dir)
            saves = [default_save]

        last_save, last_world = get_last_endless_selection(self.profile_name, root=self.root_dir)
        chosen_save = last_save if last_save in saves else saves[0]
        self.cmb_save["values"] = saves
        self.var_save.set(chosen_save)
        self.current_save = chosen_save

        self._load_worlds_for_save(chosen_save, preferred_world=last_world)
        self._refresh_card_bank_ui()

    def _load_worlds_for_save(self, save_name: str, preferred_world: str = "") -> None:
        """加载指定存档下的全部世界列表，并选中目标世界填充整个界面。"""
        self._cancel_auto_apply()
        worlds = list_worlds(self.profile_name, save_name, root=self.root_dir)
        if not worlds:
            default_w = create_default_world_config(self.profile_name, save_name, "神秘埃及", self.app_cfg)
            save_world_config(default_w, root=self.root_dir, update_last_selection=False)
            worlds = [(default_w.world_name, default_w)]

        world_names = [name for name, _ in worlds]
        self.cmb_world["values"] = world_names
        chosen_world = preferred_world if preferred_world in world_names else world_names[0]
        self.var_world.set(chosen_world)
        self.current_world = chosen_world

        wcfg = load_world_config(self.profile_name, save_name, chosen_world, root=self.root_dir)
        if wcfg is None:
            wcfg = create_default_world_config(self.profile_name, save_name, chosen_world, self.app_cfg)
        self.world_cfg = wcfg
        save_last_endless_selection(self.profile_name, save_name, chosen_world, root=self.root_dir)

        self._apply_world_config_to_ui()
        self._reload_world_map_image()

    def _reload_world_map_image(self) -> None:
        """加载当前世界共享底图（每个世界一张图即可，未截图时自动复用通用底图或坐标示意图）。"""
        map_path, desc = resolve_world_map_path(self.profile_name, self.current_world, root=self.root_dir)
        frame = imread_unicode(map_path) if map_path is not None else None
        if frame is None:
            frame = _synthesize_schematic_map(self.profile)
        self._base_frame = frame
        self._map_source_desc = desc
        self.lbl_map_source.config(text=f"底图：{desc}")
        self._canvas_photo, self._canvas_scale, self._canvas_disp_w, self._canvas_disp_h = _bgr_to_tk_photo(
            frame, max_width=780, max_height=445, master=self.root
        )
        self.canvas.config(width=self._canvas_disp_w, height=self._canvas_disp_h)
        self._redraw_canvas()

    def _load_global_settings_to_ui(self) -> None:
        """将 config.yaml 中的 ADB 与飞书配置同步到【设备/校准/飞书】页。"""
        adb_cfg = self.app_cfg.get("adb", {})
        self.var_adb_path.set(str(adb_cfg.get("adb_path", "adb")))
        self.var_adb_mode.set(str(adb_cfg.get("mode", "auto")))
        self.var_adb_serial.set(str(adb_cfg.get("serial", "")))

        fs = self.app_cfg.get("feishu", {})
        self.var_fs_enabled.set(bool(fs.get("enabled", True)))
        self.var_fs_webhook.set(str(fs.get("webhook_url", "")))
        self.var_fs_secret.set(str(fs.get("secret", "")))
        self.var_fs_prefix.set(str(fs.get("keyword_prefix", "[PVZ2无尽]")))
        self.var_fs_report_n.set(int(fs.get("progress_report_every_n_levels", 5)))

    def _apply_world_config_to_ui(self) -> None:
        """将当前存档×世界的配置渲染到全部参数控件、树形列表与画布。"""
        if self.world_cfg is None:
            return
        self._loading_ui = True
        try:
            eff = merge_world_app_config(self.app_cfg, self.world_cfg)
            bot_c = eff.get("bot", {})
            lin_c = eff.get("lineup", {})
            boss_c = eff.get("boss", {})
            norm_c = eff.get("normal_feed", {})
            safe_c = eff.get("safety", {})

            self.var_cur_level.set(max(1, int(self.world_cfg.current_level)))
            self.var_max_level.set(max(0, int(self.world_cfg.max_level)))

            # 喂豆与能量花
            self.var_boss_feed_on.set(bool(boss_c.get("auto_feed_plant_food", True)))
            self.var_boss_feed_first.set(bool(boss_c.get("boss_feed_first", True)))
            self.var_replant_eaten_feed.set(bool(boss_c.get("replant_eaten_feed_target", True)))
            self.var_stop_feed_boss_hp_empty.set(bool(boss_c.get("stop_feed_on_boss_hp_empty", True)))
            self.var_boss_start_delay.set(float(boss_c.get("boss_feed_start_delay_sec", 2.0)))
            self.var_boss_max_feeds.set(int(boss_c.get("boss_max_feeds_per_level", 0)))
            self.var_boss_feed_interval.set(float(boss_c.get("feed_interval_sec", 4.5)))
            self.var_boss_keep_beans.set(int(boss_c.get("boss_min_keep_beans", 0)))
            self.var_feed_mode.set(str(boss_c.get("feed_action_mode", "tap")))
            self.var_default_buff_slot.set(int(boss_c.get("default_buff_slot_index", 1)))

            self.var_norm_feed_on.set(bool(norm_c.get("enabled", False)))
            self.var_norm_use_boss_cells.set(bool(self.world_cfg.normal_feed_use_boss_cells))
            raw_ranges = norm_c.get("progress_ranges", [[50, 95]])
            norm_dir = str(norm_c.get("progress_direction", "right_to_left"))
            self.var_norm_dir.set(norm_dir)
            self.var_norm_ranges.set(_format_ranges_text(raw_ranges))
            self.progress_slider.set_direction(norm_dir)
            self.progress_slider.set_ranges(_parse_ranges_text(_format_ranges_text(raw_ranges)), notify=False)
            self.var_norm_start_delay.set(
                float(norm_c.get("start_delay_sec", lin_c.get("battle_start_replant_delay_sec", 5.0)))
            )
            self.var_norm_feeds_per_range.set(int(norm_c.get("feeds_per_range", 1)))
            self.var_norm_max_feeds.set(int(norm_c.get("max_feeds_per_level", 0)))
            self.var_norm_interval.set(float(norm_c.get("feed_interval_sec", 8.0)))
            self.var_norm_keep_beans.set(int(norm_c.get("min_keep_beans", 0)))
            self.var_norm_confirm_frames.set(int(norm_c.get("progress_confirm_frames", 2)))

            self.var_lily_on.set(bool(boss_c.get("enable_power_lily", True)))
            self.var_lily_slow_1x.set(bool(boss_c.get("power_lily_slow_down_1x", False)))
            default_max_pf = len(self.profile.plant_food_rects) if self.profile.plant_food_rects else 5
            raw_norm_trig = boss_c.get("normal_power_lily_trigger_at_or_below", None)
            if raw_norm_trig is None or int(raw_norm_trig) < 0:
                norm_trig_val = max(0, default_max_pf - 1)
            else:
                norm_trig_val = max(0, int(raw_norm_trig))
            self.var_normal_lily_trigger.set(norm_trig_val)
            self.var_pf_reserve.set(int(boss_c.get("plant_food_target_reserve", 0)))
            self.var_boss_lily_trigger.set(int(boss_c.get("boss_power_lily_trigger_at_or_below", 0)))
            self.var_lily_start_delay.set(float(boss_c.get("power_lily_start_delay_sec", 7.0)))
            self.var_lily_stop_pct.set(int(round(float(boss_c.get("power_lily_stop_progress_pct", 92)))))
            self.var_lily_slot_cd.set(float(boss_c.get("power_lily_slot_cooldown_sec", 10.0)))
            self.var_lily_collect_delay.set(float(boss_c.get("power_lily_collect_delay_sec", 0.55)))
            self.var_pf_green_th.set(float(boss_c.get("plant_food_green_ratio_threshold", 0.12)))

            # 补阵与安全
            self.var_replant_on.set(bool(lin_c.get("enabled", True)))
            self.var_replant_only_empty.set(bool(lin_c.get("replant_only_when_empty", True)))
            rep_cols = {int(c) for c in lin_c.get("replant_columns", []) if str(c).isdigit()}
            for c, var in self.var_replant_cols.items():
                var.set(c in rep_cols)
            self.var_boss_replant_cols_on.set(bool(lin_c.get("boss_replant_columns_enabled", False)))
            boss_rep_cols = {int(c) for c in lin_c.get("boss_replant_columns", []) if str(c).isdigit()}
            for c, var in self.var_boss_replant_cols.items():
                var.set(c in boss_rep_cols)
            self.var_replant_delay.set(float(lin_c.get("battle_start_replant_delay_sec", 5.0)))
            self.var_max_replant_cells.set(int(lin_c.get("max_auto_replant_cells", 10)))
            self.var_detail_max.set(float(lin_c.get("empty_detail_ratio_max", 0.52)))
            self.var_slot_min_sat.set(float(lin_c.get("slot_ready_min_saturation", 45.0)))
            self.var_slot_min_val.set(float(lin_c.get("slot_ready_min_brightness", 65.0)))

            self.var_mower_on.set(bool(safe_c.get("monitor_lawnmowers", True)))
            self.var_restart_on_mower.set(bool(safe_c.get("restart_on_mower_loss", True)))
            self.var_mower_th.set(float(safe_c.get("lawnmower_match_threshold", 0.52)))
            self.var_mower_frames.set(int(safe_c.get("mower_confirm_frames", 3)))

            raw_watch_map = safe_c.get("watch_row_min_alive", None)
            watch_min_loaded: Dict[int, int] = {}
            if isinstance(raw_watch_map, dict):
                for k, v in raw_watch_map.items():
                    try:
                        kr = int(k)
                        kv = int(v)
                    except (TypeError, ValueError):
                        continue
                    if 1 <= kr <= 5 and kv >= 1:
                        watch_min_loaded[kr] = min(9, kv)
            else:
                # 首次升级尚未设置按行存活重开数时，默认 1~5 行均为 3（任意一行少于 3 棵触发重开）
                watch_min_loaded = {r: 3 for r in range(1, 6)}
            for r, var in self.var_watch_row_min.items():
                var.set(watch_min_loaded.get(r, 0))
            self.var_watch_boss_only.set(bool(safe_c.get("watch_damage_boss_only", False)))
            self.var_dmg_require_low_detail.set(bool(safe_c.get("battle_damage_require_low_detail", True)))
            self.var_dmg_th.set(float(safe_c.get("battle_cell_damage_threshold", 0.48)))
            self.var_dmg_frames.set(int(safe_c.get("damage_confirm_frames", 2)))
            self.var_max_retries.set(int(safe_c.get("max_consecutive_level_retries", 5)))
            raw_rm = str(safe_c.get("restart_method", "pause_restart")).strip().lower()
            self.var_restart_method.set(
                RESTART_METHOD_LABELS.get(raw_rm, RESTART_METHOD_LABELS["pause_restart"])
            )

            self.var_auto_speed.set(bool(bot_c.get("auto_speed_up", True)))
            self.var_boss_disable_speed.set(bool(bot_c.get("boss_disable_speed_up", False)))
            self.var_click_right_flag.set(bool(bot_c.get("click_right_flag_on_start", True)))
            self.var_right_flag_delay.set(float(bot_c.get("right_flag_delay_sec", 1.5)))
            self.var_boss_every.set(int(bot_c.get("boss_every_n_levels", 5)))
            self.var_poll_sec.set(float(bot_c.get("poll_interval_sec", 2.0)))
            self.var_watchdog_min.set(max(2, int(round(float(bot_c.get("expected_screen_timeout_sec", 600)) / 60.0))))

            # 选卡换卡与场上换植物快捷栏上次选择回显（重启后自动还原，避免总重置为 #1 / >=1关）
            self.var_card_swap_on.set(bool(self.world_cfg.card_swap_enabled))
            self.var_click_last_sel.set(bool(self.world_cfg.card_swap_click_last_selection))
            ui_c = eff.get("ui", {}) if isinstance(eff.get("ui"), dict) else {}
            valid_slots = list(self.cmb_quick_swap_slot["values"])
            saved_slot = str(ui_c.get("quick_swap_slot", "")).strip()
            saved_trig = str(ui_c.get("quick_swap_trigger", "")).strip()
            saved_min = ui_c.get("quick_swap_min_level", None)
            if (not saved_slot) and self.world_cfg.cell_swaps:
                first_t = self.world_cfg.cell_swaps[0]
                saved_slot = f"改种 #{first_t.target_slot}" if first_t.target_slot > 0 else "仅铲除(空)"
                saved_trig = CELL_SWAP_TRIGGER_LABELS.get(first_t.trigger, CELL_SWAP_TRIGGER_LABELS["boss"])
                saved_min = max(1, int(first_t.min_level))
            if saved_slot in valid_slots:
                self.var_quick_swap_slot.set(saved_slot)
            if saved_trig in CELL_SWAP_TRIGGER_REV:
                self.var_quick_swap_trigger.set(saved_trig)
            if saved_min is not None:
                try:
                    self.var_quick_swap_min_level.set(max(1, int(saved_min)))
                except (TypeError, ValueError):
                    pass

            self._refresh_cell_swaps_tree()
            self._update_cell_swap_save_status(saved_now=False)
            self._refresh_card_swaps_tree()
            self._refresh_slot_toggle_buttons()
            self._refresh_speed_toggle_button()
            self._redraw_canvas()
        finally:
            self._loading_ui = False

    def _collect_ui_into_world_config(self, silent: bool = False) -> bool:
        """从界面表单读取全部参数写回当前 world_cfg 对象，返回是否校验通过。

        - silent=True（用于 0.5 秒自动防抖保存）：输入未打完或格式暂不合法时静默跳过，不弹打断性错误窗；
        - silent=False（用于手动点保存或开始挂机）：校验失败时弹出清晰中文提示。
        """
        if self.world_cfg is None:
            return False
        try:
            # 步骤 1：合并滑动进度条与区间文本框，避免手改文本框但未按回车时被旧滑块静默覆盖
            slider_ranges = self.progress_slider.get_ranges()
            raw_text = self.var_norm_ranges.get().strip()
            slider_text = _format_ranges_text(slider_ranges) if slider_ranges else ""
            if raw_text != slider_text:
                if raw_text:
                    parsed = _parse_ranges_text(raw_text)
                    ranges = parsed
                    self.progress_slider.set_ranges(parsed, notify=False)
                else:
                    if silent and slider_ranges:
                        return False
                    ranges = []
                    self.progress_slider.set_ranges([], notify=False)
            else:
                ranges = slider_ranges

            if self.var_norm_feed_on.get() and not ranges:
                if not silent:
                    messagebox.showwarning(
                        "未划定喂豆区域",
                        "已开启普通关自动喂豆，请先在进度条上用鼠标左键滑动划出至少 1 个喂豆区域（或填如 50-95）！",
                        parent=self.root,
                    )
                return False

            self.world_cfg.current_level = max(1, int(self.var_cur_level.get()))
            self.world_cfg.max_level = max(0, int(self.var_max_level.get()))
            self.world_cfg.normal_feed_use_boss_cells = bool(self.var_norm_use_boss_cells.get())
            self.world_cfg.card_swap_enabled = bool(self.var_card_swap_on.get())
            self.world_cfg.card_swap_click_last_selection = bool(self.var_click_last_sel.get())

            ignored_slots = self._get_current_ignored_slots()
            replant_cols = sorted(c for c, v in self.var_replant_cols.items() if v.get())
            boss_replant_cols = sorted(c for c, v in self.var_boss_replant_cols.items() if v.get())
            watch_row_min_map: Dict[str, int] = {}
            for r, v in sorted(self.var_watch_row_min.items()):
                try:
                    mv = max(0, min(9, int(v.get())))
                except (tk.TclError, ValueError):
                    mv = 0
                if mv >= 1:
                    watch_row_min_map[str(r)] = mv

            try:
                quick_swap_min_lvl = max(1, int(self.var_quick_swap_min_level.get()))
            except (tk.TclError, ValueError):
                quick_swap_min_lvl = 1

            self.world_cfg.overrides = {
                "bot": {
                    "auto_speed_up": bool(self.var_auto_speed.get()),
                    "boss_disable_speed_up": bool(self.var_boss_disable_speed.get()),
                    "click_right_flag_on_start": bool(self.var_click_right_flag.get()),
                    "right_flag_delay_sec": max(0.0, float(self.var_right_flag_delay.get())),
                    "boss_every_n_levels": max(1, int(self.var_boss_every.get())),
                    "poll_interval_sec": max(0.5, float(self.var_poll_sec.get())),
                    "expected_screen_timeout_sec": max(120, int(self.var_watchdog_min.get()) * 60),
                },
                "lineup": {
                    "enabled": bool(self.var_replant_on.get()),
                    "replant_only_when_empty": bool(self.var_replant_only_empty.get()),
                    "ignore_replant_slots": ignored_slots,
                    "replant_columns": replant_cols,
                    "boss_replant_columns_enabled": bool(self.var_boss_replant_cols_on.get()),
                    "boss_replant_columns": boss_replant_cols,
                    "battle_start_replant_delay_sec": max(1.0, float(self.var_replant_delay.get())),
                    "max_auto_replant_cells": max(1, int(self.var_max_replant_cells.get())),
                    "empty_detail_ratio_max": float(self.var_detail_max.get()),
                    "slot_ready_min_saturation": float(self.var_slot_min_sat.get()),
                    "slot_ready_min_brightness": float(self.var_slot_min_val.get()),
                },
                "boss": {
                    "auto_feed_plant_food": bool(self.var_boss_feed_on.get()),
                    "boss_feed_first": bool(self.var_boss_feed_first.get()),
                    "replant_eaten_feed_target": bool(self.var_replant_eaten_feed.get()),
                    "stop_feed_on_boss_hp_empty": bool(self.var_stop_feed_boss_hp_empty.get()),
                    "boss_feed_start_delay_sec": max(0.0, float(self.var_boss_start_delay.get())),
                    "boss_max_feeds_per_level": max(0, int(self.var_boss_max_feeds.get())),
                    "boss_min_keep_beans": max(0, int(self.var_boss_keep_beans.get())),
                    "feed_interval_sec": max(0.5, float(self.var_boss_feed_interval.get())),
                    "feed_action_mode": str(self.var_feed_mode.get()),
                    "default_buff_slot_index": max(1, int(self.var_default_buff_slot.get())),
                    "enable_power_lily": bool(self.var_lily_on.get()),
                    "power_lily_slow_down_1x": bool(self.var_lily_slow_1x.get()),
                    "normal_power_lily_trigger_at_or_below": max(0, int(self.var_normal_lily_trigger.get())),
                    "plant_food_target_reserve": max(0, int(self.var_pf_reserve.get())),
                    "boss_power_lily_trigger_at_or_below": max(0, int(self.var_boss_lily_trigger.get())),
                    "power_lily_start_delay_sec": max(1.0, float(self.var_lily_start_delay.get())),
                    "power_lily_stop_progress_pct": max(0, min(100, int(self.var_lily_stop_pct.get()))),
                    "power_lily_slot_cooldown_sec": max(3.0, float(self.var_lily_slot_cd.get())),
                    "power_lily_collect_delay_sec": max(0.3, float(self.var_lily_collect_delay.get())),
                    "plant_food_green_ratio_threshold": float(self.var_pf_green_th.get()),
                },
                "normal_feed": {
                    "enabled": bool(self.var_norm_feed_on.get()),
                    "start_delay_sec": max(0.0, float(self.var_norm_start_delay.get())),
                    "progress_direction": str(self.var_norm_dir.get()),
                    "progress_ranges": ranges or [[50, 95]],
                    "feeds_per_range": max(0, int(self.var_norm_feeds_per_range.get())),
                    "max_feeds_per_level": max(0, int(self.var_norm_max_feeds.get())),
                    "feed_interval_sec": max(1.0, float(self.var_norm_interval.get())),
                    "min_keep_beans": max(0, int(self.var_norm_keep_beans.get())),
                    "progress_confirm_frames": max(1, int(self.var_norm_confirm_frames.get())),
                    "use_boss_feed_cells": bool(self.var_norm_use_boss_cells.get()),
                },
                "safety": {
                    "monitor_lawnmowers": bool(self.var_mower_on.get()),
                    "restart_on_mower_loss": bool(self.var_restart_on_mower.get()),
                    "lawnmower_match_threshold": float(self.var_mower_th.get()),
                    "mower_confirm_frames": max(1, int(self.var_mower_frames.get())),
                    "watch_row_min_alive": watch_row_min_map,
                    "watch_damage_boss_only": bool(self.var_watch_boss_only.get()),
                    "battle_damage_require_low_detail": bool(self.var_dmg_require_low_detail.get()),
                    "battle_cell_damage_threshold": float(self.var_dmg_th.get()),
                    "damage_confirm_frames": max(1, int(self.var_dmg_frames.get())),
                    "max_consecutive_level_retries": max(1, int(self.var_max_retries.get())),
                    "restart_method": RESTART_METHOD_REV.get(
                        str(self.var_restart_method.get()).strip(),
                        "force_stop" if "force_stop" in str(self.var_restart_method.get()) else "pause_restart",
                    ),
                },
                "ui": {
                    "quick_swap_slot": str(self.var_quick_swap_slot.get()).strip(),
                    "quick_swap_trigger": str(self.var_quick_swap_trigger.get()).strip(),
                    "quick_swap_min_level": quick_swap_min_lvl,
                },
            }
            return True
        except Exception as exc:
            if not silent:
                messagebox.showerror("参数格式错误", f"请检查输入框中的数字格式：{exc}", parent=self.root)
            else:
                logger.warning("静默收集界面参数失败（请检查数字输入框格式）: %s", exc)
            return False

    def _on_progress_slider_changed(self, ranges: List[List[float]]) -> None:
        """滑动进度条变更喂豆区域后，同步回写下方区间文本输入框并触发自动生效。"""
        if self._loading_ui:
            return
        self.var_norm_ranges.set(_format_ranges_text(ranges) if ranges else "")
        self._schedule_auto_apply()

    def _on_ranges_entry_commit(self, _event: object = None) -> None:
        """用户在区间文本框手工改完数字后，同步刷新上方可视化多区域进度条并触发自动生效。"""
        if self._loading_ui:
            return
        try:
            parsed = _parse_ranges_text(self.var_norm_ranges.get())
            self.progress_slider.set_ranges(parsed, notify=False)
            self._schedule_auto_apply()
        except ValueError:
            pass

    def _on_progress_dir_changed(self, _event: object = None) -> None:
        """切换进度条方向下拉项时，即时翻转可视化滑动进度条的方向与刻度。"""
        self.progress_slider.set_direction(self.var_norm_dir.get())
        self._schedule_auto_apply()

    def _cancel_auto_apply(self) -> None:
        """取消尚未执行的防抖自动保存定时器（切换世界或手动保存前调用，防跨世界串写）。"""
        if self._auto_apply_after_id is not None:
            try:
                self.root.after_cancel(self._auto_apply_after_id)
            except tk.TclError:
                pass
            self._auto_apply_after_id = None

    def _bind_auto_apply_traces(self) -> None:
        """为全部世界级参数控件绑定变更监听：改动后 0.5 秒自动落盘，若挂机运行中同步实时热更新。"""
        tracked_vars: List[tk.Variable] = [
            self.var_cur_level,
            self.var_max_level,
            self.var_boss_feed_on,
            self.var_boss_feed_first,
            self.var_replant_eaten_feed,
            self.var_stop_feed_boss_hp_empty,
            self.var_boss_start_delay,
            self.var_boss_max_feeds,
            self.var_boss_feed_interval,
            self.var_boss_keep_beans,
            self.var_feed_mode,
            self.var_default_buff_slot,
            self.var_norm_feed_on,
            self.var_norm_use_boss_cells,
            self.var_norm_ranges,
            self.var_norm_dir,
            self.var_norm_start_delay,
            self.var_norm_feeds_per_range,
            self.var_norm_max_feeds,
            self.var_norm_interval,
            self.var_norm_keep_beans,
            self.var_norm_confirm_frames,
            self.var_lily_on,
            self.var_lily_slow_1x,
            self.var_normal_lily_trigger,
            self.var_pf_reserve,
            self.var_boss_lily_trigger,
            self.var_lily_start_delay,
            self.var_lily_stop_pct,
            self.var_lily_slot_cd,
            self.var_lily_collect_delay,
            self.var_pf_green_th,
            self.var_replant_on,
            self.var_replant_only_empty,
            self.var_replant_delay,
            self.var_max_replant_cells,
            self.var_detail_max,
            self.var_slot_min_sat,
            self.var_slot_min_val,
            self.var_mower_on,
            self.var_restart_on_mower,
            self.var_mower_th,
            self.var_mower_frames,
            self.var_dmg_require_low_detail,
            self.var_dmg_th,
            self.var_dmg_frames,
            self.var_max_retries,
            self.var_restart_method,
            self.var_auto_speed,
            self.var_boss_disable_speed,
            self.var_click_right_flag,
            self.var_right_flag_delay,
            self.var_boss_every,
            self.var_poll_sec,
            self.var_watchdog_min,
            self.var_card_swap_on,
            self.var_click_last_sel,
            self.var_quick_swap_slot,
            self.var_quick_swap_trigger,
            self.var_quick_swap_min_level,
        ]
        tracked_vars.extend(self.var_replant_cols.values())
        tracked_vars.append(self.var_boss_replant_cols_on)
        tracked_vars.extend(self.var_boss_replant_cols.values())
        tracked_vars.append(self.var_watch_boss_only)
        tracked_vars.extend(self.var_watch_row_min.values())
        for var in tracked_vars:
            var.trace_add("write", self._schedule_auto_apply)
        # 监控行最少存活数手工键盘改完数字时也即时刷新左图行首 🛡N 徽章
        for var in self.var_watch_row_min.values():
            var.trace_add("write", lambda *_a: (not self._loading_ui) and self._redraw_canvas())
        # 同步顶部【二倍速开关】按钮与【补阵与安全】勾选框外观一致
        self.var_auto_speed.trace_add("write", lambda *_a: self._refresh_speed_toggle_button())
        self.var_boss_disable_speed.trace_add("write", lambda *_a: self._refresh_speed_toggle_button())

    def _refresh_speed_toggle_button(self) -> None:
        """根据当前二倍速开关及 Boss 关 1x 选项刷新顶部一键切换按钮的文字与高亮颜色。"""
        if not hasattr(self, "btn_speed_toggle"):
            return
        on = bool(self.var_auto_speed.get())
        boss_1x = bool(self.var_boss_disable_speed.get()) if hasattr(self, "var_boss_disable_speed") else False
        if not on:
            btn_txt, btn_bg = "🐢 二倍速:关(1x)", "#6D4C41"
        elif boss_1x:
            btn_txt, btn_bg = "⚡ 二倍速:开(Boss1x)", "#00897B"
        else:
            btn_txt, btn_bg = "⚡ 二倍速:开", "#00897B"
        self.btn_speed_toggle.config(text=btn_txt, bg=btn_bg)

    def _cmd_toggle_speed_up(self) -> None:
        """顶部一键开启/关闭二倍速：立即保存并热更新到运行中状态机（关闭后状态机自动切回 1 倍速）。"""
        new_state = not bool(self.var_auto_speed.get())
        self.var_auto_speed.set(new_state)
        self._refresh_speed_toggle_button()
        mode_cn = "开启 (2x)" if new_state else "关闭 (1x)"
        logger.info("用户点击顶部按钮切换二倍速 -> %s", mode_cn)
        if self._save_current_world_quiet():
            reloaded = self._push_hot_reload_to_bot(sync_level=False)
            ts = datetime.now().strftime("%H:%M:%S")
            if reloaded:
                self.lbl_run_status.config(
                    text=f"🔥 已切换二倍速为【{mode_cn}】并实时热更新生效（{ts}）"
                )
            else:
                self.lbl_run_status.config(
                    text=f"已切换二倍速为【{mode_cn}】并保存（{ts}）"
                )

    def _schedule_auto_apply(self, *_args: object) -> None:
        """合并高频编辑事件，500ms 后自动落盘并热更新运行中挂机状态机。"""
        if self._loading_ui or self.world_cfg is None:
            return
        self._cancel_auto_apply()
        self._auto_apply_after_id = self.root.after(500, self._run_debounced_auto_apply)

    def _push_hot_reload_to_bot(self, sync_level: bool = True) -> bool:
        """若后台挂机正在运行或暂停，将当前世界最新配置即时热更新到内存状态机；返回是否已热更新。"""
        bot = self._active_bot
        if bot is None or not self._is_bot_running() or self.world_cfg is None:
            return False
        eff_cfg = merge_world_app_config(self.app_cfg, self.world_cfg)
        bot.apply_runtime_config(eff_cfg, self.world_cfg, sync_level=sync_level)
        return True

    def _run_debounced_auto_apply(self) -> None:
        """执行防抖后的静默保存与热更新，彻底避免改完参数忘点保存或运行中不生效。"""
        self._auto_apply_after_id = None
        if self._loading_ui or self.world_cfg is None:
            return
        if not self._collect_ui_into_world_config(silent=True):
            return
        save_world_config(self.world_cfg, root=self.root_dir, update_last_selection=True)
        reloaded = self._push_hot_reload_to_bot(sync_level=True)
        self._update_cell_swap_save_status(saved_now=True)
        ts = datetime.now().strftime("%H:%M:%S")
        if reloaded:
            self.lbl_run_status.config(
                text=f"🔥 参数已自动保存并实时生效【{self.current_save}/{self.current_world}】（{ts}）"
            )
        else:
            self.lbl_run_status.config(
                text=f"已自动保存【{self.current_save}/{self.current_world}】修改（{ts}，点开始即按新参数运行）"
            )

    def _save_current_world_quiet(self) -> bool:
        """静默校验并保存当前存档×世界配置。"""
        self._cancel_auto_apply()
        if self.world_cfg is None:
            return False
        if not self._collect_ui_into_world_config(silent=False):
            return False
        save_world_config(self.world_cfg, root=self.root_dir, update_last_selection=True)
        self._update_cell_swap_save_status(saved_now=True)
        return True

    def _update_cell_swap_save_status(self, saved_now: bool = False) -> None:
        """刷新【场上换植物】标签页底部的持久化状态提示，明确告知当前已保存的任务条数。"""
        if not hasattr(self, "lbl_cell_swap_save_status") or self.world_cfg is None:
            return
        total = len(self.world_cfg.cell_swaps)
        enabled_cnt = sum(1 for t in self.world_cfg.cell_swaps if t.enabled)
        if total == 0:
            ts = f"（{datetime.now().strftime('%H:%M:%S')} 已同步落盘）" if saved_now else ""
            self.lbl_cell_swap_save_status.config(
                text=f"当前无场上换植物任务{ts}（选格后点左下方【设为换植物】自动永久保存）",
                fg="#B0BEC5",
            )
        else:
            prefix = f"✅ 已保存 ({datetime.now().strftime('%H:%M:%S')})" if saved_now else "✅ 已从本地配置加载"
            self.lbl_cell_swap_save_status.config(
                text=f"{prefix}：共 {total} 条换植物任务（启用 {enabled_cnt} 条，重启脚本自动恢复）",
                fg="#A5D6A7",
            )

    def _persist_world_list_change(self, action_label: str, show_dialog: bool = False) -> bool:
        """同步立刻落盘场上换植物 / 选卡换卡改动并热更新状态机。

        关键保证：即使其他标签页存在临时未填完的输入框导致全量表单校验跳过，
        也强制将当前 world_cfg（含最新换植物与换卡列表）直接原子写入 world_config.json，
        彻底杜绝“静默丢保存、重启脚本后规则消失”问题。
        """
        self._cancel_auto_apply()
        if self.world_cfg is None:
            return False

        # 步骤 1：尽量同步全部界面参数；若其他页有暂态异常仅记录告警，绝不阻断换植物/换卡列表写盘
        form_ok = self._collect_ui_into_world_config(silent=True)
        if not form_ok:
            logger.warning("[%s] 其他表单项暂未就绪，已跳过全量表单覆盖并直接落盘最新换植物/换卡配置", action_label)

        # 步骤 2：原子落盘写入 world_config.json，并刷新运行中状态机与界面状态提示
        cfg_path = save_world_config(self.world_cfg, root=self.root_dir, update_last_selection=True)
        reloaded = self._push_hot_reload_to_bot(sync_level=True)
        self._update_cell_swap_save_status(saved_now=True)

        ts = datetime.now().strftime("%H:%M:%S")
        swap_cnt = len(self.world_cfg.cell_swaps)
        card_cnt = len(self.world_cfg.card_swap_rules)
        if reloaded:
            self.lbl_run_status.config(
                text=f"🔥 【{action_label}】已立刻保存并热更新生效（换植物 {swap_cnt} 条 / 换卡 {card_cnt} 条，{ts}）"
            )
        else:
            self.lbl_run_status.config(
                text=f"✅ 【{action_label}】已立刻保存至本地（换植物 {swap_cnt} 条 / 换卡 {card_cnt} 条，{ts}）"
            )

        if show_dialog:
            extra_note = "\n（注：运行中的挂机状态机已实时热更新生效！）" if reloaded else ""
            warn_note = "\n⚠ 提示：其他参数页存在待检查输入项，本次已优先安全保存换植物/换卡列表。" if not form_ok else ""
            messagebox.showinfo(
                "保存成功",
                f"已将【{self.current_save} / {self.current_world}】的配置永久保存（重启脚本自动恢复）：\n"
                f"- 场上换植物任务：{swap_cnt} 条\n"
                f"- 选卡换卡规则：{card_cnt} 条\n"
                f"- 配置文件：{cfg_path}{extra_note}{warn_note}",
                parent=self.root,
            )
        return True

    def _get_current_ignored_slots(self) -> List[int]:
        """获取当前世界生效的忽略补种卡槽编号列表。"""
        if self.world_cfg is None:
            return []
        raw = self.world_cfg.overrides.get("lineup", {}).get("ignore_replant_slots")
        if raw is None:
            raw = self.app_cfg.get("lineup", {}).get("ignore_replant_slots", [])
        return sorted({int(s) for s in (raw or []) if str(s).isdigit() and int(s) >= 1})

    # ==========================================================================
    # 画布交互与可视化渲染
    # ==========================================================================

    def _point_to_cell(self, disp_x: float, disp_y: float) -> Optional[Tuple[int, int]]:
        """将画布显示坐标反算为 5×9 草坪格子坐标 (row, col)，不在草坪内返回 None。"""
        ox = disp_x / max(1e-6, self._canvas_scale)
        oy = disp_y / max(1e-6, self._canvas_scale)
        lr = self.profile.lawn_rect
        if lr.x1 <= ox <= lr.x2 and lr.y1 <= oy <= lr.y2 and lr.width > 0 and lr.height > 0:
            col = min(8, max(0, int((ox - lr.x1) / (lr.width / 9.0))))
            row = min(4, max(0, int((oy - lr.y1) / (lr.height / 5.0))))
            return row, col
        return None

    def _point_to_seed_slot(self, disp_x: float, disp_y: float) -> Optional[int]:
        """将画布显示坐标反算为卡槽编号 (1~N)，不在卡槽内返回 None。"""
        ox = disp_x / max(1e-6, self._canvas_scale)
        oy = disp_y / max(1e-6, self._canvas_scale)
        for s_idx in range(1, self.profile.seed_slot_count + 1):
            sr = self.profile.get_seed_slot_rect(s_idx)
            if sr.x1 <= ox <= sr.x2 and sr.y1 <= oy <= sr.y2:
                return s_idx
        return None

    def _on_canvas_down(self, event: tk.Event) -> None:
        """处理画布左键按下：点卡槽切换能量花，点草坪按模式选中格子或开启框选。"""
        self.canvas.focus_set()
        slot_hit = self._point_to_seed_slot(event.x, event.y)
        if slot_hit is not None:
            self._cmd_toggle_power_lily(slot_hit)
            return

        cell = self._point_to_cell(event.x, event.y)
        if cell is None:
            return
        r, c = cell
        self._drag_start_cell = cell
        if self.select_mode == "col":
            self.selected_cells = {(rr, c) for rr in range(5)}
        elif self.select_mode == "row":
            self.selected_cells = {(r, cc) for cc in range(9)}
        else:
            self.selected_cells = {cell}
        self._redraw_canvas()

    def _on_canvas_drag(self, event: tk.Event) -> None:
        """处理左键拖拽框选多格草坪（仅单格/框选模式下生效）。"""
        if self.select_mode != "cell" or self._drag_start_cell is None:
            return
        cur = self._point_to_cell(event.x, event.y)
        if cur is None:
            return
        r1, c1 = self._drag_start_cell
        r2, c2 = cur
        self.selected_cells = {
            (r, c)
            for r in range(min(r1, r2), max(r1, r2) + 1)
            for c in range(min(c1, c2), max(c1, c2) + 1)
        }
        self._redraw_canvas()

    def _on_canvas_up(self, _event: tk.Event) -> None:
        """释放拖拽状态。"""
        self._drag_start_cell = None

    def _on_canvas_right_click(self, event: tk.Event) -> None:
        """处理画布右键：右键点卡槽切换【忽略补种】，右键点草坪快捷切换【Boss 喂豆格】。"""
        self.canvas.focus_set()
        slot_hit = self._point_to_seed_slot(event.x, event.y)
        if slot_hit is not None:
            self._cmd_toggle_ignore_slot(slot_hit)
            return
        cell = self._point_to_cell(event.x, event.y)
        if cell is not None:
            self.selected_cells = {cell}
            self._cmd_toggle_boss_feed_selected()

    def _on_canvas_key(self, event: tk.Event) -> None:
        """画布获焦时支持快捷键：1~8 绑植物、0 标空地、B 设 Boss 喂豆、N 设普通喂豆、A 切叠种。"""
        ch = (event.char or "").lower()
        if ch in "12345678":
            self._cmd_bind_selected_slot(int(ch))
        elif ch == "0":
            self._cmd_mark_selected_empty()
        elif ch == "b":
            self._cmd_toggle_boss_feed_selected()
        elif ch == "n":
            self._cmd_toggle_normal_feed_selected()
        elif ch == "a":
            self._cmd_toggle_stack_mode()

    def _refresh_slot_toggle_buttons(self) -> None:
        """同步下方能量花与忽略补种快捷按钮的高亮状态。"""
        if self.world_cfg is None:
            return
        lily_set = set(self.world_cfg.snapshot.power_lily_slots)
        ign_set = set(self._get_current_ignored_slots())
        for s, btn in self._lily_btns.items():
            active = s in lily_set
            btn.config(bg="#2E7D32" if active else "#37474F", text=f"花{s}✓" if active else f"花{s}")
        for s, btn in self._ignore_btns.items():
            active = s in ign_set
            btn.config(bg="#5D4037" if active else "#37474F", text=f"免{s}✓" if active else f"免{s}")

    def _redraw_canvas(self) -> None:
        """重绘复用底图、卡槽标记、5×9 阵型绑定、喂豆格、场上换植物标记与行首存活重开标注。"""
        self.canvas.delete("all")
        if self._canvas_photo is not None:
            self.canvas.create_image(0, 0, anchor="nw", image=self._canvas_photo)
        if self.world_cfg is None:
            return

        sc = self._canvas_scale
        snap = self.world_cfg.snapshot
        lily_set = set(snap.power_lily_slots)
        ign_set = set(self._get_current_ignored_slots())
        empty_set = {(int(p[0]), int(p[1])) for p in snap.empty_cells if len(p) >= 2}
        norm_feed_set = {(int(p[0]), int(p[1])) for p in snap.normal_feed_cells if len(p) >= 2}
        use_boss_for_norm = bool(self.var_norm_use_boss_cells.get())
        watch_row_min_0: Dict[int, int] = {}
        for r, v in self.var_watch_row_min.items():
            try:
                mv = max(0, min(9, int(v.get())))
            except (tk.TclError, ValueError):
                mv = 0
            if mv >= 1:
                watch_row_min_0[r - 1] = mv
        replant_cols = {c - 1 for c, v in self.var_replant_cols.items() if v.get()}
        boss_replant_cols = (
            {c - 1 for c, v in self.var_boss_replant_cols.items() if v.get()}
            if bool(self.var_boss_replant_cols_on.get())
            else set()
        )
        swap_map: Dict[Tuple[int, int], List[CellSwapTask]] = {}
        for t in self.world_cfg.cell_swaps:
            if t.enabled:
                swap_map.setdefault((t.row, t.col), []).append(t)

        # 1. 绘制卡槽编号、能量花与免补标记
        for s_idx in range(1, self.profile.seed_slot_count + 1):
            sr = self.profile.get_seed_slot_rect(s_idx)
            is_lily = s_idx in lily_set
            is_ign = s_idx in ign_set
            outline = "#00E676" if is_lily else ("#FFAB91" if is_ign else "#FFD600")
            self.canvas.create_rectangle(sr.x1 * sc, sr.y1 * sc, sr.x2 * sc, sr.y2 * sc, outline=outline, width=2)
            tag = f"#{s_idx}"
            if is_lily:
                tag += "花"
            if is_ign:
                tag += "免"
            self.canvas.create_text(
                (sr.x1 + 4) * sc,
                (sr.y1 + 10) * sc,
                text=tag,
                anchor="w",
                fill=outline,
                font=("Microsoft YaHei UI", 8, "bold"),
            )

        # 2. 绘制列号提示（标出普通关补阵列与 Boss 专属补阵列 B）
        for col in range(9):
            top_rect = self.profile.get_cell_rect(0, col)
            cx = (top_rect.x1 + top_rect.x2) * 0.5 * sc
            cy = max(10, top_rect.y1 * sc - 9)
            col_tag = f"{col + 1}列"
            col_fg = "#B0BEC5"
            if col in replant_cols:
                col_tag += "补"
                col_fg = "#A5D6A7"
            if col in boss_replant_cols:
                col_tag += "B"
                col_fg = "#FFD54F"
            self.canvas.create_text(cx, cy, text=col_tag, fill=col_fg, font=("Microsoft YaHei UI", 8, "bold"))

        # 2.5 绘制行首提示（标出 1~5 行按行存活重开阈值 🛡N 与行首高亮竖条）
        for r in range(5):
            left_rect = self.profile.get_cell_rect(r, 0)
            lx = max(32, left_rect.x1 * sc - 5)
            ly = (left_rect.y1 + left_rect.y2) * 0.5 * sc
            if r in watch_row_min_0:
                row_tag = f"{r + 1}行🛡{watch_row_min_0[r]}"
                row_fg = "#4FC3F7"
                self.canvas.create_line(
                    left_rect.x1 * sc - 2,
                    left_rect.y1 * sc + 3,
                    left_rect.x1 * sc - 2,
                    left_rect.y2 * sc - 3,
                    fill="#29B6F6",
                    width=3,
                )
            else:
                row_tag = f"{r + 1}行"
                row_fg = "#90A4AE"
            row_font = ("Microsoft YaHei UI", 8, "bold")
            self.canvas.create_text(lx + 1, ly + 1, text=row_tag, anchor="e", fill="#000000", font=row_font)
            self.canvas.create_text(lx, ly, text=row_tag, anchor="e", fill=row_fg, font=row_font)

        # 3. 绘制 5×9 草坪网格与每个格子的叠加信息
        for r in range(5):
            for c in range(9):
                pos = (r, c)
                rect = self.profile.get_cell_rect(r, c)
                x1, y1, x2, y2 = rect.x1 * sc, rect.y1 * sc, rect.x2 * sc, rect.y2 * sc
                key_str = f"{r},{c}"
                spec = snap.cells.get(key_str)
                is_sel = pos in self.selected_cells

                if is_sel:
                    outline, width = "#FFFF00", 3
                elif pos in swap_map:
                    outline, width = "#FF4081", 2
                elif spec is not None and spec.boss_feed_target:
                    outline, width = "#FFB300", 2
                elif spec is not None and spec.slot_indices:
                    outline, width = "#66BB6A", 1
                else:
                    outline, width = "#78909C", 1

                self.canvas.create_rectangle(x1, y1, x2, y2, outline=outline, width=width)

                # 主标签（植物卡槽或空地）
                main_txt = ""
                main_fg = "#FFFFFF"
                if pos in empty_set:
                    main_txt, main_fg = "空地", "#CFD8DC"
                elif spec is not None and spec.slot_indices:
                    main_txt = "+".join(str(s) for s in spec.slot_indices)
                    main_fg = "#00FF66"

                if main_txt:
                    self._draw_shadow_text((x1 + x2) * 0.5, y2 - 11, main_txt, main_fg, size=9)

                # 顶部喂豆徽章
                badges: List[Tuple[str, str]] = []
                if spec is not None and spec.boss_feed_target:
                    badges.append(("豆", "#FFD740"))
                if (not use_boss_for_norm) and pos in norm_feed_set:
                    badges.append(("普豆", "#4DD0E1"))
                if badges:
                    b_txt = "/".join(t for t, _ in badges)
                    self._draw_shadow_text((x1 + x2) * 0.5, y1 + 10, f"[{b_txt}]", badges[0][1], size=8)

                # 居中换植物徽章（兼容同格并存 Boss 规则与普通关显式规则）
                if pos in swap_map:
                    cell_tasks = swap_map[pos]
                    boss_t = next((t for t in cell_tasks if t.trigger == "boss"), None)
                    norm_t = next((t for t in cell_tasks if t.trigger == "normal"), None)
                    if boss_t is not None and norm_t is not None:
                        b_dst = f"#{boss_t.target_slot}" if boss_t.target_slot > 0 else "空"
                        n_dst = f"#{norm_t.target_slot}" if norm_t.target_slot > 0 else "空"
                        sw_txt = f"B→{b_dst}/普→{n_dst}"
                    else:
                        task = boss_t or norm_t or cell_tasks[0]
                        lvl_tag = f"@{task.min_level}+" if int(task.min_level) > 1 else ""
                        if task.trigger == "boss" and task.restore_on_other_level:
                            b_dst = f"#{task.target_slot}" if task.target_slot > 0 else "空"
                            r_dst = f"#{task.restore_slot}" if task.restore_slot > 0 else ("空" if task.restore_slot == 0 else "?")
                            sw_txt = f"B→{b_dst}/复{r_dst}{lvl_tag}"
                        else:
                            sw_txt = (f"铲→#{task.target_slot}" if task.target_slot > 0 else "铲空") + lvl_tag
                    self._draw_shadow_text((x1 + x2) * 0.5, (y1 + y2) * 0.5, sw_txt, "#FF80AB", size=8)

        # 同步更新喂豆格摘要标签与选中格说明
        boss_cells = snap.get_boss_feed_cells()
        boss_desc = "、".join(f"{r + 1}行{c + 1}列" for r, c in boss_cells) if boss_cells else "未设置（请在左图选格后点【Boss喂豆】）"
        self.lbl_boss_feed_cells.config(text=f"Boss 喂豆格：{boss_desc}")
        if use_boss_for_norm:
            self.lbl_norm_feed_cells.config(text="普通关喂豆格：当前复用 Boss 喂豆格 [豆]")
        else:
            ncells = snap.get_normal_feed_cells(use_boss_fallback=False)
            ndesc = "、".join(f"{r + 1}行{c + 1}列" for r, c in ncells) if ncells else "未设置（请在左图选格后点【普通喂豆】）"
            self.lbl_norm_feed_cells.config(text=f"普通关专属喂豆格：{ndesc}")

        sel_sorted = sorted(self.selected_cells)
        sel_str = "、".join(f"{r + 1}行{c + 1}列" for r, c in sel_sorted[:5])
        if len(sel_sorted) > 5:
            sel_str += f" 等共{len(sel_sorted)}格"
        self.lbl_canvas_sel.config(
            text=f"已选：{sel_str or '无'} | 监控:{len(snap.cells)}格 | 空地:{len(empty_set)}格 | 能量花:{sorted(lily_set) or '无'} | 视觉基准:{self.world_cfg.patches_captured_at or '启动时自动静默采样'}"
        )

    def _draw_shadow_text(self, x: float, y: float, text: str, fg: str, size: int = 9) -> None:
        """在画布上绘制带黑色描边阴影的清晰中文标注，避免浅色底图看不清。"""
        font = ("Microsoft YaHei UI", size, "bold")
        self.canvas.create_text(x + 1, y + 1, text=text, fill="#000000", font=font)
        self.canvas.create_text(x, y, text=text, fill=fg, font=font)

    # ==========================================================================
    # 画布快捷编阵 / 喂豆 / 换植物按钮事件
    # ==========================================================================

    def _cmd_cycle_select_mode(self) -> None:
        """循环切换画布选区模式：单格/框选 -> 整列 -> 整行。"""
        order = [("cell", "选区:单格/框选"), ("col", "选区:整列5格"), ("row", "选区:整行9格")]
        idx = [k for k, _ in order].index(self.select_mode)
        self.select_mode, label = order[(idx + 1) % len(order)]
        self.btn_sel_mode.config(text=label)

    def _cmd_toggle_stack_mode(self) -> None:
        """切换卡槽绑定为覆盖模式或追加叠种模式。"""
        self.append_stack_mode = not self.append_stack_mode
        self.btn_stack_mode.config(
            text="叠种:追加(+)" if self.append_stack_mode else "叠种:覆盖",
            bg="#00695C" if self.append_stack_mode else "#37474F",
        )

    def _cmd_bind_selected_slot(self, slot_num: int) -> None:
        """将当前选中的草坪格子绑定到指定植物卡槽 #1~#8（无需重截屏）。"""
        if self.world_cfg is None or not self.selected_cells:
            return
        snap = self.world_cfg.snapshot
        for r, c in self.selected_cells:
            key = f"{r},{c}"
            snap.empty_cells = [p for p in snap.empty_cells if not (p[0] == r and p[1] == c)]
            existing = snap.cells.get(key)
            if existing is None:
                snap.cells[key] = CellLineupSpec(row=r, col=c, slot_indices=[slot_num], monitored=True)
            else:
                old_slots = list(existing.slot_indices)
                if self.append_stack_mode:
                    if slot_num not in existing.slot_indices:
                        existing.slot_indices.append(slot_num)
                else:
                    existing.slot_indices = [slot_num]
                # 卡槽绑定发生变化时清空旧植物基准图引用，触发新视觉基准采样防误判补种
                if existing.slot_indices != old_slots:
                    existing.patch_file = ""
                existing.monitored = True
        self._redraw_canvas()
        self._schedule_auto_apply()

    def _cmd_mark_selected_empty(self) -> None:
        """将当前选中的格子标记为空草坪（用于空地样本与能量花安全种植）。"""
        if self.world_cfg is None or not self.selected_cells:
            return
        snap = self.world_cfg.snapshot
        existing_empty = {(int(p[0]), int(p[1])) for p in snap.empty_cells if len(p) >= 2}
        for r, c in self.selected_cells:
            snap.cells.pop(f"{r},{c}", None)
            existing_empty.add((r, c))
        snap.empty_cells = [[r, c] for r, c in sorted(existing_empty, key=lambda p: (p[1], abs(p[0] - 2), p[0]))]
        self._redraw_canvas()
        self._schedule_auto_apply()

    def _cmd_clear_selected_cells(self) -> None:
        """清除选中格子的植物绑定、空地标记与喂豆标记。"""
        if self.world_cfg is None or not self.selected_cells:
            return
        snap = self.world_cfg.snapshot
        for r, c in self.selected_cells:
            snap.cells.pop(f"{r},{c}", None)
            snap.empty_cells = [p for p in snap.empty_cells if not (p[0] == r and p[1] == c)]
            snap.normal_feed_cells = [p for p in snap.normal_feed_cells if not (p[0] == r and p[1] == c)]
        self._redraw_canvas()
        self._schedule_auto_apply()

    def _cmd_clear_all_cells(self) -> None:
        """清空当前世界的全部 5×9 阵型绑定（执行前必须弹出二次确认）。"""
        if self.world_cfg is None:
            return
        ok = messagebox.askyesno(
            "确认清空当前阵型",
            f"是否确认清空【{self.current_save} / {self.current_world}】的全部 5×9 格子植物绑定、空地与喂豆标记？\n"
            "影响：清空后本世界需要重新在图上点击指定植物和喂豆格（不会删除世界本身与其他世界配置）。",
            parent=self.root,
        )
        if not ok:
            return
        self.world_cfg.snapshot.cells.clear()
        self.world_cfg.snapshot.empty_cells.clear()
        self.world_cfg.snapshot.normal_feed_cells.clear()
        self._redraw_canvas()
        self._schedule_auto_apply()

    def _cmd_toggle_boss_feed_selected(self) -> None:
        """切换选中格子是否为 Boss 喂豆目标格 [豆]。"""
        if self.world_cfg is None or not self.selected_cells:
            return
        snap = self.world_cfg.snapshot
        # 若选中格里存在未标记的则统一标记，否则统一取消
        any_unmarked = any(
            not (snap.cells.get(f"{r},{c}") and snap.cells[f"{r},{c}"].boss_feed_target)
            for r, c in self.selected_cells
        )
        for r, c in self.selected_cells:
            key = f"{r},{c}"
            spec = snap.cells.get(key)
            if any_unmarked:
                if spec is None:
                    spec = CellLineupSpec(row=r, col=c, slot_indices=[], monitored=True, boss_feed_target=True)
                    snap.cells[key] = spec
                else:
                    spec.boss_feed_target = True
            elif spec is not None:
                spec.boss_feed_target = False
                if not spec.slot_indices:
                    snap.cells.pop(key, None)
        self._redraw_canvas()
        self._schedule_auto_apply()

    def _cmd_toggle_normal_feed_selected(self) -> None:
        """切换选中格子是否为普通关专属喂豆格 [普豆]（自动关闭“复用Boss喂豆格”以立即生效）。"""
        if self.world_cfg is None or not self.selected_cells:
            return
        if self.var_norm_use_boss_cells.get():
            self.var_norm_use_boss_cells.set(False)
            self.world_cfg.normal_feed_use_boss_cells = False
        snap = self.world_cfg.snapshot
        cur_set = {(int(p[0]), int(p[1])) for p in snap.normal_feed_cells if len(p) >= 2}
        any_unmarked = any(pos not in cur_set for pos in self.selected_cells)
        for pos in self.selected_cells:
            if any_unmarked:
                cur_set.add(pos)
            else:
                cur_set.discard(pos)
        snap.normal_feed_cells = [[r, c] for r, c in sorted(cur_set)]
        self._redraw_canvas()
        self._schedule_auto_apply()

    def _cmd_toggle_power_lily(self, slot_num: int) -> None:
        """切换指定卡槽是否为能量花卡槽。"""
        if self.world_cfg is None:
            return
        slots = set(self.world_cfg.snapshot.power_lily_slots)
        if slot_num in slots:
            slots.remove(slot_num)
        else:
            slots.add(slot_num)
        self.world_cfg.snapshot.power_lily_slots = sorted(slots)
        self._refresh_slot_toggle_buttons()
        self._redraw_canvas()
        self._schedule_auto_apply()

    def _cmd_toggle_ignore_slot(self, slot_num: int) -> None:
        """切换指定卡槽是否为忽略补种卡槽（如底层瓷砖萝卜）。"""
        if self.world_cfg is None:
            return
        ign = set(self._get_current_ignored_slots())
        if slot_num in ign:
            ign.remove(slot_num)
        else:
            ign.add(slot_num)
        self.world_cfg.overrides.setdefault("lineup", {})["ignore_replant_slots"] = sorted(ign)
        self._refresh_slot_toggle_buttons()
        self._redraw_canvas()
        self._schedule_auto_apply()

    # ==========================================================================
    # 场上换植物（铲旧种新）任务管理
    # ==========================================================================

    def _cmd_save_cell_swaps(self) -> None:
        """显式保存当前【场上换植物】任务列表与世界配置至磁盘，并弹出清晰保存结果反馈。"""
        self._persist_world_list_change("保存场上换植物", show_dialog=True)

    def _cmd_apply_cell_swap_selected(self) -> None:
        """为当前画布选中的格子批量设置或更新「铲旧种新」换植物任务并立刻持久化保存。"""
        if self.world_cfg is None:
            return
        if not self.selected_cells:
            messagebox.showinfo(
                "请先选格",
                "请先在左侧 5×9 草坪地图点击选中要替换的格子，再点击【设为换植物】！",
                parent=self.root,
            )
            return
        raw_slot = self.var_quick_swap_slot.get()
        target_slot = 0 if "铲除" in raw_slot else int(raw_slot.split("#")[-1])
        trigger = CELL_SWAP_TRIGGER_REV.get(self.var_quick_swap_trigger.get(), "boss")
        try:
            min_level = max(1, int(self.var_quick_swap_min_level.get()))
        except (tk.TclError, ValueError):
            min_level = 1

        snap = self.world_cfg.snapshot
        ign_set = set(self._get_current_ignored_slots())
        # 按 (行, 列, 触发时机) 区分，支持同一格子分别配置 Boss 规则与普通关规则互不覆盖
        existing = {(t.row, t.col, t.trigger): t for t in self.world_cfg.cell_swaps}
        for r, c in sorted(self.selected_cells):
            prev_task = existing.get((r, c, trigger))
            restore_on = trigger == "boss"
            restore_slot = prev_task.restore_slot if prev_task is not None else -1
            restore_boss_feed = prev_task.restore_boss_feed if prev_task is not None else False
            if restore_on:
                spec = snap.cells.get(f"{r},{c}")
                cur_eff = [s for s in spec.slot_indices if s not in ign_set] if spec is not None else []
                if cur_eff and cur_eff[-1] != target_slot:
                    restore_slot = int(cur_eff[-1])
                elif spec is None and restore_slot < 0:
                    restore_slot = 0
                if spec is not None and spec.boss_feed_target:
                    restore_boss_feed = True
            existing[(r, c, trigger)] = CellSwapTask(
                row=r,
                col=c,
                target_slot=target_slot,
                trigger=trigger,
                enabled=True,
                restore_on_other_level=restore_on,
                restore_slot=restore_slot,
                restore_boss_feed=restore_boss_feed,
                # 用户在界面重新设定/修改换植物规则时重置为待执行态，避免继承上次 Boss 失败残留的 swapped_active=True
                swapped_active=False,
                min_level=min_level,
            )
        self.world_cfg.cell_swaps = sorted(existing.values(), key=lambda t: (t.col, t.row, t.trigger))
        self._refresh_cell_swaps_tree()
        self._redraw_canvas()
        # 立刻同步落盘写入 world_config.json，不再依赖 500ms 延迟防抖
        self._persist_world_list_change("设为换植物")

    def _cmd_remove_cell_swap_selected(self) -> None:
        """移除画布当前选中格子的场上换植物任务（执行前弹出二次确认并立刻落盘）。"""
        if self.world_cfg is None:
            return
        if not self.selected_cells:
            messagebox.showinfo("请先选格", "请先在左侧 5×9 地图选中要取消替换的格子。", parent=self.root)
            return
        matched = [t for t in self.world_cfg.cell_swaps if (t.row, t.col) in self.selected_cells]
        if not matched:
            messagebox.showinfo("提示", "当前选中的格子没有设置场上换植物任务。", parent=self.root)
            return
        cells_txt = "、".join(f"{t.row + 1}行{t.col + 1}列" for t in matched[:6])
        if len(matched) > 6:
            cells_txt += f" 等共 {len(matched)} 条"
        ok = messagebox.askyesno(
            "确认取消换植物任务",
            f"是否确认删除所选格子的场上换植物任务（{cells_txt}）？\n影响：删除后进关时不再自动铲换这些格子。",
            parent=self.root,
        )
        if not ok:
            return
        self.world_cfg.cell_swaps = [
            t for t in self.world_cfg.cell_swaps if (t.row, t.col) not in self.selected_cells
        ]
        self._refresh_cell_swaps_tree()
        self._redraw_canvas()
        self._persist_world_list_change("取消换植物")

    def _refresh_cell_swaps_tree(self) -> None:
        """刷新右侧【场上换植物】任务列表（展示 Boss 换新动作及切回普通关自动恢复目标）。"""
        for iid in self.tree_cell_swaps.get_children():
            self.tree_cell_swaps.delete(iid)
        if self.world_cfg is None:
            return
        snap = self.world_cfg.snapshot
        for idx, task in enumerate(self.world_cfg.cell_swaps):
            act = f"铲旧→种#{task.target_slot}" if task.target_slot > 0 else "仅铲除腾空"
            trig = CELL_SWAP_TRIGGER_LABELS.get(task.trigger, task.trigger)
            if task.trigger == "boss" and task.restore_on_other_level:
                if task.restore_slot > 0:
                    rst = f"普关→#{task.restore_slot}" + ("*" if task.swapped_active else "")
                elif task.restore_slot == 0:
                    rst = "普关→空地" + ("*" if task.swapped_active else "")
                else:
                    spec = snap.cells.get(f"{task.row},{task.col}")
                    if spec is not None and task.target_slot > 0 and spec.slot_indices == [task.target_slot]:
                        rst = "⚠请设恢复槽"
                    else:
                        rst = "自动记忆原槽"
            else:
                rst = "不自动恢复"
            min_lvl_cn = f">={task.min_level}关" if int(task.min_level) > 1 else "全程"
            st = "启用" if task.enabled else "已停用"
            self.tree_cell_swaps.insert(
                "",
                "end",
                iid=str(idx),
                values=(f"{task.row + 1}行{task.col + 1}列", act, trig, min_lvl_cn, rst, st),
            )

    def _cmd_edit_cell_swap_restore(self) -> None:
        """为选中的场上换植物任务设置普通关恢复策略与起始生效关数（>=第N关起开始替换）。"""
        if self.world_cfg is None:
            return
        sel = self.tree_cell_swaps.selection()
        if not sel:
            messagebox.showinfo("提示", "请先在下方列表中选中一条或多条换植物任务。", parent=self.root)
            return
        idxs = [int(iid) for iid in sel if 0 <= int(iid) < len(self.world_cfg.cell_swaps)]
        if not idxs:
            return

        first = self.world_cfg.cell_swaps[idxs[0]]
        options = ["自动记忆原卡槽（Boss换前记录）", "关闭自动恢复（换完不恢复）", "普通关恢复为空地（铲除）"] + [
            f"普通关恢复种回卡槽 #{i}" for i in range(1, self.profile.seed_slot_count + 1)
        ]
        if not first.restore_on_other_level:
            init_opt = options[1]
        elif first.restore_slot > 0 and first.restore_slot <= self.profile.seed_slot_count:
            init_opt = f"普通关恢复种回卡槽 #{first.restore_slot}"
        elif first.restore_slot == 0:
            init_opt = options[2]
        else:
            init_opt = options[0]

        dlg = tk.Toplevel(self.root)
        dlg.title("设置普通关恢复与起效关数")
        dlg.configure(bg="#222831")
        dlg.resizable(False, False)
        dlg.transient(self.root)
        dlg.grab_set()

        cells_label = "、".join(f"{self.world_cfg.cell_swaps[i].row + 1}行{self.world_cfg.cell_swaps[i].col + 1}列" for i in idxs[:5])
        tk.Label(
            dlg,
            text=f"目标格子：{cells_label}\n1. 打完 Boss 回到普通关时的自动恢复动作：",
            bg="#222831",
            fg="#ECEFF1",
            font=("Microsoft YaHei UI", 9, "bold"),
            justify="left",
        ).pack(padx=14, pady=(12, 6), anchor="w")

        var_choice = tk.StringVar(value=init_opt)
        cmb = ttk.Combobox(dlg, textvariable=var_choice, values=options, width=32, state="readonly")
        cmb.pack(padx=14, pady=6)

        lvl_row = tk.Frame(dlg, bg="#222831")
        lvl_row.pack(fill="x", padx=14, pady=(4, 6))
        tk.Label(
            lvl_row,
            text="2. 起效关数 (>=第几关开始替换，1=全程):",
            bg="#222831",
            fg="#FFD54F",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="left")
        var_min_lvl = tk.IntVar(value=max(1, int(first.min_level)))
        tk.Spinbox(lvl_row, from_=1, to=999, width=6, textvariable=var_min_lvl).pack(side="left", padx=(8, 0))

        var_mark_pending = tk.BooleanVar(value=bool(first.swapped_active))
        tk.Checkbutton(
            dlg,
            text="当前场上已处于 Boss 植物状态（勾选后下一普通关立刻恢复）",
            variable=var_mark_pending,
            bg="#222831",
            fg="#FFE082",
            selectcolor="#1A1F26",
            activebackground="#222831",
            font=("Microsoft YaHei UI", 8),
        ).pack(padx=14, pady=(2, 8), anchor="w")

        def _confirm() -> None:
            val = var_choice.get()
            try:
                new_min_lvl = max(1, int(var_min_lvl.get()))
            except (tk.TclError, ValueError):
                new_min_lvl = 1
            for i in idxs:
                t = self.world_cfg.cell_swaps[i]
                t.min_level = new_min_lvl
                if "关闭自动恢复" in val:
                    t.restore_on_other_level = False
                    t.swapped_active = False
                elif "恢复为空地" in val:
                    t.restore_on_other_level = True
                    t.restore_slot = 0
                    t.swapped_active = bool(var_mark_pending.get())
                elif "自动记忆" in val:
                    t.restore_on_other_level = True
                    t.restore_slot = -1
                    t.swapped_active = bool(var_mark_pending.get())
                elif "#" in val:
                    t.restore_on_other_level = True
                    t.restore_slot = int(val.split("#")[-1])
                    t.swapped_active = bool(var_mark_pending.get())
            dlg.destroy()
            self._refresh_cell_swaps_tree()
            self._redraw_canvas()
            self._persist_world_list_change("更新换植物恢复/起效关")

        bar = tk.Frame(dlg, bg="#222831")
        bar.pack(fill="x", padx=14, pady=(4, 12))
        self._mini_btn(bar, "确定应用", _confirm, "#2E7D32").pack(side="right", padx=4)
        self._mini_btn(bar, "取消", dlg.destroy, "#546E7A").pack(side="right", padx=4)

    def _cmd_toggle_cell_swap_item(self) -> None:
        """切换选中换植物任务的启用状态并立刻落盘保存。"""
        if self.world_cfg is None:
            return
        sel = self.tree_cell_swaps.selection()
        if not sel:
            return
        for iid in sel:
            idx = int(iid)
            if 0 <= idx < len(self.world_cfg.cell_swaps):
                self.world_cfg.cell_swaps[idx].enabled = not self.world_cfg.cell_swaps[idx].enabled
        self._refresh_cell_swaps_tree()
        self._redraw_canvas()
        self._persist_world_list_change("切换换植物任务状态")

    def _cmd_delete_cell_swap_item(self) -> None:
        """删除选中的场上换植物任务（执行前弹出二次确认并立刻落盘）。"""
        if self.world_cfg is None:
            return
        sel = self.tree_cell_swaps.selection()
        if not sel:
            return
        ok = messagebox.askyesno(
            "确认删除换植物任务",
            f"是否确认删除所选的 {len(sel)} 条场上换植物任务？\n影响：删除后进关时不再自动铲换这些格子。",
            parent=self.root,
        )
        if not ok:
            return
        remove_idxs = {int(iid) for iid in sel}
        self.world_cfg.cell_swaps = [t for i, t in enumerate(self.world_cfg.cell_swaps) if i not in remove_idxs]
        self._refresh_cell_swaps_tree()
        self._redraw_canvas()
        self._persist_world_list_change("删除换植物任务")

    def _cmd_clear_all_cell_swaps(self) -> None:
        """清空本世界全部场上换植物任务（执行前弹出二次确认并立刻落盘）。"""
        if self.world_cfg is None or not self.world_cfg.cell_swaps:
            return
        ok = messagebox.askyesno(
            "确认清空全部换植物任务",
            f"是否确认清空【{self.current_save} / {self.current_world}】的全部 {len(self.world_cfg.cell_swaps)} 条换植物任务？",
            parent=self.root,
        )
        if not ok:
            return
        self.world_cfg.cell_swaps.clear()
        self._refresh_cell_swaps_tree()
        self._redraw_canvas()
        self._persist_world_list_change("清空换植物任务")

    # ==========================================================================
    # 共享卡片图库 & 选卡阶段换卡规则管理
    # ==========================================================================

    def _refresh_card_bank_ui(self) -> None:
        """刷新共享植物卡片图库下拉列表。"""
        cards = list_card_bank(self.profile_name, root=self.root_dir)
        self.cmb_bank_card["values"] = cards
        self.cmb_rule_card["values"] = cards
        if cards and self.var_bank_card.get() not in cards:
            self.var_bank_card.set(cards[0])
        elif not cards:
            self.var_bank_card.set("")

    def _cmd_capture_card_bank(self) -> None:
        """从当前游戏选卡界面框选一张植物卡片并加入设备共享卡片库（全存档全世界复用）。"""
        card_name = simpledialog.askstring(
            "新建共享植物卡片",
            "请先让模拟器停在【选卡界面】，然后输入要截取的植物名称（如 能量花 / 瓷砖萝卜 / 原豌）：",
            parent=self.root,
        )
        if not card_name or not card_name.strip():
            return
        safe_name = sanitize_lineup_name(card_name, default="")
        if not safe_name:
            return
        try:
            adb = self._build_adb_client()
            frame = adb.screencap()
            rect = select_roi_chinese(
                frame,
                window_title=f"截取共享植物卡【{safe_name}】",
                step_hint=f"请紧贴框选选卡面板里的【{safe_name}】植物卡片图案（所有存档与世界均可复用此卡片图）。",
                allow_skip=True,
            )
            if rect is None:
                return
            out_file = get_card_bank_dir(self.profile_name, root=self.root_dir) / f"{safe_name}.png"
            imwrite_unicode(out_file, crop_rect(frame, rect))
            self._refresh_card_bank_ui()
            self.var_bank_card.set(safe_name)
            self.var_rule_card_name.set(safe_name)
            logger.info("已截取并保存共享植物卡模板: %s -> %s", safe_name, out_file)
            messagebox.showinfo("保存成功", f"植物卡【{safe_name}】已存入共享图库，所有存档与世界均可直接复用！", parent=self.root)
        except Exception as exc:
            messagebox.showerror("截取失败", f"无法从设备截取植物卡：{exc}", parent=self.root)

    def _cmd_import_card_bank(self) -> None:
        """导入本地图片到共享植物卡片图库。"""
        src = filedialog.askopenfilename(
            title="选择植物卡片图片（PNG/JPG）",
            filetypes=[("图片文件", "*.png;*.jpg;*.jpeg;*.bmp")],
            parent=self.root,
        )
        if not src:
            return
        default_name = Path(src).stem
        card_name = simpledialog.askstring("命名植物卡片", "请输入该植物卡的名称：", initialvalue=default_name, parent=self.root)
        if not card_name or not card_name.strip():
            return
        safe_name = sanitize_lineup_name(card_name, default="")
        img = imread_unicode(Path(src))
        if img is None or not safe_name:
            messagebox.showerror("导入失败", "图片无法读取或名称无效。", parent=self.root)
            return
        out_file = get_card_bank_dir(self.profile_name, root=self.root_dir) / f"{safe_name}.png"
        imwrite_unicode(out_file, img)
        self._refresh_card_bank_ui()
        self.var_bank_card.set(safe_name)
        self.var_rule_card_name.set(safe_name)
        logger.info("已导入共享植物卡模板: %s", out_file)

    def _cmd_delete_card_bank(self) -> None:
        """删除共享植物卡片库中选中的模板（执行前弹出二次确认）。"""
        name = self.var_bank_card.get().strip()
        if not name:
            return
        ok = messagebox.askyesno(
            "确认删除共享植物卡模板",
            f"是否确认删除共享植物卡【{name}】？\n影响：删除后所有存档与世界中引用该卡片模板的选卡换卡规则将无法按图匹配。",
            parent=self.root,
        )
        if not ok:
            return
        target = get_card_bank_dir(self.profile_name, root=self.root_dir) / f"{name}.png"
        if target.is_file():
            target.unlink()
        self._refresh_card_bank_ui()
        logger.info("已删除共享植物卡模板: %s", name)

    def _cmd_pick_card_point(self) -> None:
        """从实时选卡界面点选一个固定坐标作为换卡兜底位置。"""
        try:
            adb = self._build_adb_client()
            frame = adb.screencap()
            pt = select_point_chinese(
                frame,
                window_title="拾取选卡界面固定植物位置",
                step_hint="请点击选卡面板中目标植物卡片的中心位置（作为固定坐标兜底，不填也可仅靠卡片图模板识别）。",
                allow_skip=True,
            )
            if pt is not None:
                self._picked_card_point = pt
                self.lbl_rule_point.config(text=f"固定坐标兜底：({pt.x}, {pt.y})", fg="#A5D6A7")
        except Exception as exc:
            messagebox.showerror("拾取失败", f"无法从设备截屏拾取坐标：{exc}", parent=self.root)

    def _cmd_clear_card_point(self) -> None:
        """清除临时拾取的选卡兜底坐标。"""
        self._picked_card_point = None
        self.lbl_rule_point.config(text="固定坐标兜底：未设", fg="#B0BEC5")

    def _cmd_save_card_swaps(self) -> None:
        """显式保存当前【选卡换卡】规则列表与世界配置至磁盘，并弹出清晰保存结果反馈。"""
        self._persist_world_list_change("保存选卡换卡规则", show_dialog=True)

    def _cmd_add_card_swap_rule(self) -> None:
        """新增一条选卡阶段换卡规则到当前世界并立刻持久化保存。"""
        if self.world_cfg is None:
            return
        scope = CARD_SWAP_SCOPE_REV.get(self.var_rule_scope.get(), "boss")
        raw_slot = self.var_rule_slot.get()
        slot_index = 0 if "不卸" in raw_slot else int(raw_slot.split("#")[-1])
        card_name = self.var_rule_card_name.get().strip()
        if not card_name and self._picked_card_point is None:
            messagebox.showwarning("信息不完整", "请选择一个共享植物卡名称，或先拾取选卡界面的固定坐标！", parent=self.root)
            return
        try:
            min_level = max(1, int(self.var_rule_min_level.get()))
        except (tk.TclError, ValueError):
            min_level = 1
        rule = CardSwapRule(
            scope=scope,
            slot_index=slot_index,
            card_name=card_name,
            card_point=self._picked_card_point,
            enabled=True,
            min_level=min_level,
        )
        self.world_cfg.card_swap_rules.append(rule)
        self._cmd_clear_card_point()
        self._refresh_card_swaps_tree()
        self._persist_world_list_change("新增选卡换卡规则")

    def _refresh_card_swaps_tree(self) -> None:
        """刷新右侧【选卡换卡】规则表格。"""
        for iid in self.tree_card_swaps.get_children():
            self.tree_card_swaps.delete(iid)
        if self.world_cfg is None:
            return
        for idx, r in enumerate(self.world_cfg.card_swap_rules):
            scope_cn = CARD_SWAP_SCOPE_LABELS.get(r.scope, r.scope)
            slot_cn = f"#{r.slot_index}" if r.slot_index > 0 else "补空"
            min_lvl_cn = f">={r.min_level}关" if int(r.min_level) > 1 else "全程"
            pt_cn = f"{r.card_point.x},{r.card_point.y}" if r.card_point is not None else "-"
            st_cn = "启用" if r.enabled else "停用"
            self.tree_card_swaps.insert(
                "",
                "end",
                iid=str(idx),
                values=(scope_cn, slot_cn, r.card_name or "-", min_lvl_cn, pt_cn, st_cn),
            )

    def _cmd_edit_card_swap_min_level(self) -> None:
        """修改所选选卡换卡规则的起始生效关数（>=第几关起开始换卡，1=全程）。"""
        if self.world_cfg is None:
            return
        sel = self.tree_card_swaps.selection()
        if not sel:
            messagebox.showinfo("提示", "请先在列表中选中一条或多条选卡换卡规则。", parent=self.root)
            return
        idxs = [int(iid) for iid in sel if 0 <= int(iid) < len(self.world_cfg.card_swap_rules)]
        if not idxs:
            return
        init_val = max(1, int(self.world_cfg.card_swap_rules[idxs[0]].min_level))
        val = simpledialog.askinteger(
            "修改换卡起效关数",
            "请输入从第几关起开始执行选中换卡规则（填 1 表示全程生效，填 80 表示 >=第80关起生效）：",
            initialvalue=init_val,
            minvalue=1,
            maxvalue=999,
            parent=self.root,
        )
        if val is None:
            return
        for i in idxs:
            self.world_cfg.card_swap_rules[i].min_level = max(1, int(val))
        self._refresh_card_swaps_tree()
        self._persist_world_list_change("修改选卡换卡起效关")

    def _cmd_toggle_card_swap_rule(self) -> None:
        """切换所选选卡换卡规则的启用状态并立刻落盘保存。"""
        if self.world_cfg is None:
            return
        sel = self.tree_card_swaps.selection()
        if not sel:
            return
        for iid in sel:
            idx = int(iid)
            if 0 <= idx < len(self.world_cfg.card_swap_rules):
                self.world_cfg.card_swap_rules[idx].enabled = not self.world_cfg.card_swap_rules[idx].enabled
        self._refresh_card_swaps_tree()
        self._persist_world_list_change("切换选卡换卡规则状态")

    def _cmd_delete_card_swap_rule(self) -> None:
        """删除所选选卡换卡规则（执行前弹出二次确认并立刻落盘）。"""
        if self.world_cfg is None:
            return
        sel = self.tree_card_swaps.selection()
        if not sel:
            return
        ok = messagebox.askyesno(
            "确认删除换卡规则",
            f"是否确认删除所选的 {len(sel)} 条选卡换卡规则？\n影响：删除后选卡界面将不再自动执行这些换卡操作。",
            parent=self.root,
        )
        if not ok:
            return
        drop = {int(iid) for iid in sel}
        self.world_cfg.card_swap_rules = [r for i, r in enumerate(self.world_cfg.card_swap_rules) if i not in drop]
        self._refresh_card_swaps_tree()
        self._persist_world_list_change("删除选卡换卡规则")

    # ==========================================================================
    # 设备 / 存档 / 世界 切换与增删改复制（全部删除操作严格带二次确认）
    # ==========================================================================

    def _guard_not_running(self) -> bool:
        """挂机运行期间阻止切换或删除当前存档/世界，防止状态错乱。"""
        if self._is_bot_running():
            messagebox.showwarning("挂机运行中", "请先点击【⏹ 停止】停止当前挂机，再切换或修改存档/世界。", parent=self.root)
            return False
        return True

    def _on_profile_changed(self, _event: object = None) -> None:
        """切换设备 Profile。"""
        if not self._guard_not_running():
            self.var_profile.set(self.profile_name)
            return
        self._save_current_world_quiet()
        self.profile_name = self.var_profile.get()
        self.profile = self._load_profile_safe(self.profile_name)
        self.app_cfg["profile_name"] = self.profile_name
        save_app_config(self.app_cfg, self.config_path)
        self._update_calib_warning_banner()
        self._load_initial_save_and_world()

    def _on_save_changed(self, _event: object = None) -> None:
        """切换当前存档。"""
        if not self._guard_not_running():
            self.var_save.set(self.current_save)
            return
        self._save_current_world_quiet()
        self.current_save = self.var_save.get()
        self._load_worlds_for_save(self.current_save)

    def _on_world_changed(self, _event: object = None) -> None:
        """切换当前存档下的无尽世界。"""
        if not self._guard_not_running():
            self.var_world.set(self.current_world)
            return
        self._save_current_world_quiet()
        chosen = self.var_world.get()
        self._load_worlds_for_save(self.current_save, preferred_world=chosen)

    def _cmd_new_save(self) -> None:
        """新建存档（如 大号 / 小号 / 渠道服）。"""
        if not self._guard_not_running():
            return
        name = simpledialog.askstring("新建存档", "请输入新存档名称（例如 大号 / 小号 / 备用号）：", parent=self.root)
        if not name or not name.strip():
            return
        self._save_current_world_quiet()
        safe = create_save(self.profile_name, name, root=self.root_dir)
        saves = list_saves(self.profile_name, root=self.root_dir, base_app_cfg=self.app_cfg)
        self.cmb_save["values"] = saves
        self.var_save.set(safe)
        self.current_save = safe
        self._load_worlds_for_save(safe)

    def _cmd_rename_save(self) -> None:
        """重命名当前存档。"""
        if not self._guard_not_running() or not self.current_save:
            return
        new_name = simpledialog.askstring("重命名存档", f"将存档【{self.current_save}】重命名为：", initialvalue=self.current_save, parent=self.root)
        if not new_name or not new_name.strip():
            return
        try:
            self._save_current_world_quiet()
            final_name = rename_save(self.profile_name, self.current_save, new_name, root=self.root_dir)
            saves = list_saves(self.profile_name, root=self.root_dir, base_app_cfg=self.app_cfg)
            self.cmb_save["values"] = saves
            self.var_save.set(final_name)
            self.current_save = final_name
            self._load_worlds_for_save(final_name, preferred_world=self.current_world)
        except Exception as exc:
            messagebox.showerror("重命名失败", str(exc), parent=self.root)

    def _cmd_dup_save(self) -> None:
        """复制当前存档（含旗下全部世界阵型与参数）。"""
        if not self._guard_not_running() or not self.current_save:
            return
        dst = simpledialog.askstring("复制存档", f"复制存档【{self.current_save}】为新存档名称：", initialvalue=f"{self.current_save}_副本", parent=self.root)
        if not dst or not dst.strip():
            return
        try:
            self._save_current_world_quiet()
            final_name = duplicate_save(self.profile_name, self.current_save, dst, root=self.root_dir)
            saves = list_saves(self.profile_name, root=self.root_dir, base_app_cfg=self.app_cfg)
            self.cmb_save["values"] = saves
            self.var_save.set(final_name)
            self.current_save = final_name
            self._load_worlds_for_save(final_name, preferred_world=self.current_world)
        except Exception as exc:
            messagebox.showerror("复制失败", str(exc), parent=self.root)

    def _cmd_delete_save(self) -> None:
        """删除当前存档（执行前严格二次确认，明确告知删除对象与影响）。"""
        if not self._guard_not_running() or not self.current_save:
            return
        worlds_in_save = list_worlds(self.profile_name, self.current_save, root=self.root_dir)
        ok = messagebox.askyesno(
            "确认删除存档",
            f"是否确认删除存档【{self.current_save}】？\n"
            f"影响：该存档下全部 {len(worlds_in_save)} 个世界的关数、阵型、参数配置与基准小图将被永久删除且无法恢复！\n"
            "（设备共享的校准坐标、按钮模板、世界底图与卡片库不受影响）",
            parent=self.root,
        )
        if not ok:
            return
        delete_save(self.profile_name, self.current_save, root=self.root_dir)
        self._load_initial_save_and_world()

    def _cmd_new_world(self) -> None:
        """在当前存档下新建无尽世界（弹窗支持快捷挑选常见 16 个世界或自定义名称）。"""
        if not self._guard_not_running() or not self.current_save:
            return
        dlg = tk.Toplevel(self.root)
        dlg.title("新建无尽世界")
        dlg.configure(bg="#222831")
        dlg.resizable(False, False)
        dlg.transient(self.root)
        dlg.grab_set()

        tk.Label(
            dlg,
            text=f"为存档【{self.current_save}】添加新世界（将自动复用共享底图与按钮模板，无需重新校准）：",
            bg="#222831",
            fg="#ECEFF1",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(padx=14, pady=(12, 6))
        var_name = tk.StringVar(value="未来世界")
        cmb = ttk.Combobox(dlg, textvariable=var_name, values=PRESET_ENDLESS_WORLDS, width=26)
        cmb.pack(padx=14, pady=4)
        cmb.focus_set()

        var_copy_cur = tk.BooleanVar(value=False)
        tk.Checkbutton(
            dlg,
            text=f"继承当前世界【{self.current_world}】的阵型绑定与参数作为起点",
            variable=var_copy_cur,
            bg="#222831",
            fg="#A5D6A7",
            selectcolor="#1A1F26",
            activebackground="#222831",
        ).pack(padx=14, pady=4, anchor="w")

        chosen: Dict[str, Any] = {"ok": False}

        def _ok() -> None:
            chosen["ok"] = True
            dlg.destroy()

        btn_f = tk.Frame(dlg, bg="#222831")
        btn_f.pack(pady=(8, 12))
        self._mini_btn(btn_f, "确定创建", _ok, "#2E7D32").pack(side="left", padx=6)
        self._mini_btn(btn_f, "取消", dlg.destroy, "#616161").pack(side="left", padx=6)
        dlg.bind("<Return>", lambda _e: _ok())
        dlg.wait_window()

        if not chosen["ok"]:
            return
        raw_name = var_name.get().strip()
        if not raw_name:
            return
        safe_world = sanitize_lineup_name(raw_name)
        self._save_current_world_quiet()
        try:
            if var_copy_cur.get() and self.current_world:
                duplicate_world(self.profile_name, self.current_save, self.current_world, safe_world, root=self.root_dir)
                # 跨世界继承阵型与参数，但清空旧世界地砖/小推车小图引用，进新世界时自动静默采新世界真实基准
                wcfg = load_world_config(self.profile_name, self.current_save, safe_world, root=self.root_dir)
                if wcfg is not None:
                    wcfg.current_level = 1
                    wcfg.patches_captured_at = ""
                    wcfg.snapshot.captured_at = ""
                    wcfg.snapshot.empty_patch_files.clear()
                    wcfg.snapshot.lawnmower_patch_files.clear()
                    for spec in wcfg.snapshot.cells.values():
                        spec.patch_file = ""
                    save_world_config(wcfg, root=self.root_dir, update_last_selection=True)
            else:
                if load_world_config(self.profile_name, self.current_save, safe_world, root=self.root_dir) is not None:
                    messagebox.showwarning("世界已存在", f"当前存档下已存在世界【{safe_world}】，已直接为您切换。", parent=self.root)
                else:
                    wcfg = create_default_world_config(self.profile_name, self.current_save, safe_world, self.app_cfg)
                    save_world_config(wcfg, root=self.root_dir, update_last_selection=True)
            self._load_worlds_for_save(self.current_save, preferred_world=safe_world)
        except Exception as exc:
            messagebox.showerror("新建世界失败", str(exc), parent=self.root)

    def _cmd_rename_world(self) -> None:
        """重命名当前世界。"""
        if not self._guard_not_running() or not self.current_world:
            return
        new_name = simpledialog.askstring("重命名世界", f"将世界【{self.current_world}】重命名为：", initialvalue=self.current_world, parent=self.root)
        if not new_name or not new_name.strip():
            return
        try:
            self._save_current_world_quiet()
            final_w = rename_world(self.profile_name, self.current_save, self.current_world, new_name, root=self.root_dir)
            self._load_worlds_for_save(self.current_save, preferred_world=final_w)
        except Exception as exc:
            messagebox.showerror("重命名失败", str(exc), parent=self.root)

    def _cmd_dup_world(self) -> None:
        """复制当前世界配置为新世界。"""
        if not self._guard_not_running() or not self.current_world:
            return
        dst = simpledialog.askstring("复制世界", f"将【{self.current_world}】复制为新世界名称：", initialvalue=f"{self.current_world}_方案2", parent=self.root)
        if not dst or not dst.strip():
            return
        try:
            self._save_current_world_quiet()
            final_w = duplicate_world(self.profile_name, self.current_save, self.current_world, dst, root=self.root_dir)
            self._load_worlds_for_save(self.current_save, preferred_world=final_w)
        except Exception as exc:
            messagebox.showerror("复制失败", str(exc), parent=self.root)

    def _cmd_delete_world(self) -> None:
        """删除当前世界配置（执行前严格二次确认，明确说明删除范围与影响）。"""
        if not self._guard_not_running() or not self.current_world:
            return
        ok = messagebox.askyesno(
            "确认删除世界配置",
            f"是否确认删除存档【{self.current_save}】下的世界【{self.current_world}】？\n"
            "影响：该存档下该世界的关数、阵型绑定、喂豆/换植物规则与视觉小图将被永久删除。\n"
            "（设备级共享世界底图不会删除，其他存档不受影响）",
            parent=self.root,
        )
        if not ok:
            return
        delete_world(self.profile_name, self.current_save, self.current_world, root=self.root_dir)
        self._load_worlds_for_save(self.current_save)

    # ==========================================================================
    # 共享世界底图抓取 / 导入 / 视觉基准采样 / 校准 / 诊断
    # ==========================================================================

    def _cmd_grab_world_map(self) -> None:
        """从模拟器抓取当前画面作为本世界共享底图（每个世界存一张，所有存档共用，不丢已有绑定）。"""
        try:
            adb = self._build_adb_client()
            frame = adb.screencap()
            map_path = get_world_map_path(self.profile_name, self.current_world, root=self.root_dir)
            imwrite_unicode(map_path, frame)
            shared_default = get_shared_default_map_path(self.profile_name, root=self.root_dir)
            if not shared_default.is_file():
                imwrite_unicode(shared_default, frame)
            self._reload_world_map_image()
            logger.info("已更新世界【%s】共享底图: %s（所有存档自动复用，原有阵型绑定已保留）", self.current_world, map_path)

            if self.world_cfg is not None and (self.world_cfg.snapshot.cells or self.profile.lawnmower_rects):
                also_patches = messagebox.askyesno(
                    "底图更新成功",
                    f"已保存世界【{self.current_world}】共享底图（全部存档共用，已有阵型绑定完好保留）。\n\n"
                    "如果当前画面正好是该世界完好满阵，是否顺便用这张画面同步刷新【补阵与小推车视觉基准】？",
                    parent=self.root,
                )
                if also_patches:
                    self._capture_patches_from_given_frame(frame)
        except Exception as exc:
            messagebox.showerror("抓图失败", f"无法从设备抓取画面：{exc}", parent=self.root)

    def _cmd_import_world_map(self) -> None:
        """从本地导入任意图片作为本世界共享底图（无需连接模拟器即可离线编阵）。"""
        src = filedialog.askopenfilename(
            title=f"选择【{self.current_world}】共享底图",
            filetypes=[("图片文件", "*.png;*.jpg;*.jpeg;*.bmp")],
            parent=self.root,
        )
        if not src:
            return
        img = imread_unicode(Path(src))
        if img is None:
            messagebox.showerror("导入失败", "无法读取所选图片文件。", parent=self.root)
            return
        map_path = get_world_map_path(self.profile_name, self.current_world, root=self.root_dir)
        imwrite_unicode(map_path, img)
        shared_default = get_shared_default_map_path(self.profile_name, root=self.root_dir)
        if not shared_default.is_file():
            imwrite_unicode(shared_default, img)
        self._reload_world_map_image()
        logger.info("已导入世界【%s】共享底图: %s", self.current_world, map_path)

    def _capture_patches_from_given_frame(self, frame: np.ndarray) -> None:
        """使用指定画面静默裁切并保存当前世界的补阵与小推车基准小图。"""
        if self.world_cfg is None or not self._save_current_world_quiet():
            return
        eff_cfg = merge_world_app_config(self.app_cfg, self.world_cfg)
        patches_dir = get_world_patches_dir(self.profile_name, self.current_save, self.current_world, root=self.root_dir)
        lm = LineupManager(
            adb=AdbClient(adb_path=str(self.app_cfg.get("adb", {}).get("adb_path", "adb"))),
            profile=self.profile,
            lineup_cfg=eff_cfg.get("lineup", {}),
            safety_cfg=eff_cfg.get("safety", {}),
            snapshot=self.world_cfg.snapshot,
            root_dir=self.root_dir,
            lineup_name=self.current_world,
            patches_dir=patches_dir,
        )
        c_cnt, e_cnt, m_cnt = lm.capture_patches_from_frame(frame)
        self.world_cfg.snapshot = lm.snapshot or self.world_cfg.snapshot
        self.world_cfg.patches_captured_at = self.world_cfg.snapshot.captured_at
        save_world_config(self.world_cfg, root=self.root_dir, update_last_selection=True)
        self._redraw_canvas()
        messagebox.showinfo(
            "视觉基准采样完成",
            f"已静默更新【{self.current_save} / {self.current_world}】的视觉基准（未修改任何阵型绑定）：\n"
            f"- 监控植物格：{c_cnt} 格\n- 空草坪样本：{e_cnt} 张\n- 小推车基准：{m_cnt} 行",
            parent=self.root,
        )

    def _cmd_capture_world_patches(self) -> None:
        """从实时游戏画面一键静默采样本世界补阵与小推车基准小图。"""
        if not self._guard_not_running():
            return
        try:
            adb = self._build_adb_client()
            frame = adb.screencap()
            self._capture_patches_from_given_frame(frame)
        except Exception as exc:
            messagebox.showerror("采样失败", f"无法从设备采集视觉基准：{exc}", parent=self.root)

    def _cmd_refresh_selected_patches(self) -> None:
        """仅从当前模拟器画面刷新左图所选 1 个或多个格子的植物基准小图（解决个别位置误采空地导致不补种）。"""
        if not self._guard_not_running() or self.world_cfg is None:
            return
        if not self.selected_cells:
            messagebox.showinfo("请先选格", "请先在左侧 5×9 地图点选要刷新视觉基准的格子！", parent=self.root)
            return
        if not self._save_current_world_quiet():
            return
        try:
            adb = self._build_adb_client()
            frame = adb.screencap()
            eff_cfg = merge_world_app_config(self.app_cfg, self.world_cfg)
            patches_dir = get_world_patches_dir(self.profile_name, self.current_save, self.current_world, root=self.root_dir)
            lm = LineupManager(
                adb=adb,
                profile=self.profile,
                lineup_cfg=eff_cfg.get("lineup", {}),
                safety_cfg=eff_cfg.get("safety", {}),
                snapshot=self.world_cfg.snapshot,
                root_dir=self.root_dir,
                lineup_name=self.current_world,
                patches_dir=patches_dir,
            )
            cnt = lm.refresh_selected_cell_patches(frame, sorted(self.selected_cells))
            if cnt <= 0:
                messagebox.showwarning(
                    "未刷新任何格子",
                    "所选格子尚未绑定植物卡槽（请先为该格绑定 #1~#8 植物卡槽，再刷新其视觉基准）。",
                    parent=self.root,
                )
                return
            self.world_cfg.snapshot = lm.snapshot or self.world_cfg.snapshot
            self.world_cfg.patches_captured_at = self.world_cfg.snapshot.captured_at
            save_world_config(self.world_cfg, root=self.root_dir, update_last_selection=True)
            self._redraw_canvas()
            pos_str = "、".join(f"{r + 1}行{c + 1}列" for r, c in sorted(self.selected_cells))
            messagebox.showinfo("单格基准刷新成功", f"已定向更新 {cnt} 个格子的植物视觉基准图：{pos_str}（未改动其他格子）。", parent=self.root)
        except Exception as exc:
            messagebox.showerror("刷新失败", f"无法刷新选中格视觉基准：{exc}", parent=self.root)

    def _run_calib_action(self, action: str) -> None:
        """直接从 GUI 触发纯中文可视化校准向导（免命令行黑框，校准完立即刷新界面）。"""
        if not self._guard_not_running():
            return
        try:
            adb = self._build_adb_client()
            if action == "layout":
                run_layout_calibration(adb, self.profile_name, scope="endless", interactive=False)
            elif action == "buff":
                run_buff_slots_calibration(adb, self.profile_name, scope="endless", interactive=False)
            elif action == "progress":
                run_progress_bar_calibration(adb, self.profile_name, scope="endless", interactive=False)
            elif action == "pf":
                run_plant_food_calibration(adb, self.profile_name, scope="endless", interactive=False)
            self.profile = self._load_profile_safe(self.profile_name)
            self._update_calib_warning_banner()
            self._reload_world_map_image()
            messagebox.showinfo("校准完成", "校准配置已保存并即时生效（全部存档与世界共享）！", parent=self.root)
        except Exception as exc:
            messagebox.showerror("校准失败", f"校准过程出现异常：{exc}", parent=self.root)

    def _cmd_calib_shovel(self) -> None:
        """单独标定战斗界面铲子按钮坐标。"""
        if not self._guard_not_running():
            return
        try:
            adb = self._build_adb_client()
            run_shovel_calibration(adb, self.profile_name, scope="endless", interactive=False)
            self.profile = self._load_profile_safe(self.profile_name)
            self._update_calib_warning_banner()
        except Exception as exc:
            messagebox.showerror("标定失败", f"铲子坐标标定失败：{exc}", parent=self.root)

    def _cmd_calib_right_flag(self) -> None:
        """单独标定战斗开局右侧旗子按钮坐标（全存档/全世界共享）。"""
        if not self._guard_not_running():
            return
        try:
            adb = self._build_adb_client()
            run_right_flag_calibration(adb, self.profile_name, scope="endless", interactive=False)
            self.profile = self._load_profile_safe(self.profile_name)
            self._update_calib_warning_banner()
            messagebox.showinfo("标定完成", "开局右侧旗子坐标已保存（全部存档与世界共享）！", parent=self.root)
        except Exception as exc:
            messagebox.showerror("标定失败", f"右侧旗子坐标标定失败：{exc}", parent=self.root)

    def _cmd_open_template_picker(self) -> None:
        """弹出纯中文界面模板截取管理器，点选模板名即可立即从设备画面框选保存（免命令行）。"""
        if not self._guard_not_running():
            return
        tpl_dir = get_profile_dir(self.profile_name, scope="endless", root=self.root_dir) / "templates"
        tpl_dir.mkdir(parents=True, exist_ok=True)

        win = tk.Toplevel(self.root)
        win.title("无尽共享界面模板管理器（全存档/全世界共用）")
        win.geometry("760x520")
        win.configure(bg="#222831")
        win.transient(self.root)

        tk.Label(
            win,
            text="将模拟器切到包含目标按钮的画面，选中下方任意模板后点【📷 从当前画面框选截取】即可保存（所有存档和世界共用）：",
            bg="#155FA0",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=10,
            pady=8,
            anchor="w",
        ).pack(fill="x")

        cols = ("name", "status", "desc")
        tree = ttk.Treeview(win, columns=cols, show="headings", height=16)
        tree.heading("name", text="模板标识")
        tree.heading("status", text="状态")
        tree.heading("desc", text="用途说明")
        tree.column("name", width=155)
        tree.column("status", width=70, anchor="center")
        tree.column("desc", width=500)
        tree.pack(fill="both", expand=True, padx=10, pady=8)

        def _reload_tree() -> None:
            for iid in tree.get_children():
                tree.delete(iid)
            for idx, (name, desc) in enumerate(ENDLESS_TEMPLATES):
                flag = "✓已截" if (tpl_dir / f"{name}.png").is_file() else "未截"
                tree.insert("", "end", iid=str(idx), values=(name, flag, desc))

        def _capture_sel() -> None:
            sel = tree.selection()
            if not sel:
                messagebox.showinfo("请选择模板", "请先在列表中选中一个要截取的模板项。", parent=win)
                return
            name, desc = ENDLESS_TEMPLATES[int(sel[0])]
            try:
                adb = self._build_adb_client()
                frame = adb.screencap()
                rect = select_roi_chinese(
                    frame,
                    window_title=f"截取模板：{name}",
                    step_hint=f"请紧贴框选【{desc}】（避开动态背景）",
                    allow_skip=True,
                )
                if rect is None:
                    return
                imwrite_unicode(tpl_dir / f"{name}.png", crop_rect(frame, rect))
                _reload_tree()
                self._update_calib_warning_banner()
                logger.info("已保存共享模板: %s", tpl_dir / f"{name}.png")
            except Exception as exc:
                messagebox.showerror("截取失败", str(exc), parent=win)

        btn_bar = tk.Frame(win, bg="#222831")
        btn_bar.pack(pady=(0, 10))
        self._mini_btn(btn_bar, "📷 从当前画面框选截取选中模板", _capture_sel, "#1976D2").pack(side="left", padx=6)
        self._mini_btn(btn_bar, "关闭", win.destroy, "#616161").pack(side="left", padx=6)
        _reload_tree()

    def _cmd_diagnose_live(self) -> None:
        """抓取实时游戏画面并执行全维度识别诊断（状态/能量豆/进度条/小推车/卡槽亮度），弹窗直出结果图。"""
        if self.world_cfg is None or not self._save_current_world_quiet():
            return
        try:
            adb = self._build_adb_client()
            frame = adb.screencap()
            eff_cfg = merge_world_app_config(self.app_cfg, self.world_cfg)
            patches_dir = get_world_patches_dir(self.profile_name, self.current_save, self.current_world, root=self.root_dir)
            lm = LineupManager(
                adb=adb,
                profile=self.profile,
                lineup_cfg=eff_cfg.get("lineup", {}),
                safety_cfg=eff_cfg.get("safety", {}),
                snapshot=self.world_cfg.snapshot,
                root_dir=self.root_dir,
                lineup_name=self.current_world,
                patches_dir=patches_dir,
            )
            notifier = FeishuNotifier(webhook_url="", enabled=False)
            bot = EndlessBot(
                adb=adb,
                profile=self.profile,
                lineup_manager=lm,
                notifier=notifier,
                app_cfg=eff_cfg,
                root_dir=self.root_dir,
                world_cfg=self.world_cfg,
            )
            report, annotated = bot.diagnose_frame(frame)

            # 弹出纯中文实时诊断报告窗口
            win = tk.Toplevel(self.root)
            win.title("实时画面全维度识别诊断")
            win.configure(bg="#1E242B")
            win.transient(self.root)

            prog_txt = f"{report['progress_pct']:.1f}%" if report["progress_pct"] is not None else "未校准/未读取"
            boss_hp_d = report.get("boss_hp")
            boss_hp_txt = (
                f"   |   Boss血条：填充{boss_hp_d['fill_ratio'] * 100:.1f}% / 头部{boss_hp_d['head_fill_ratio'] * 100:.1f}% / 暗槽{boss_hp_d['dark_ratio'] * 100:.1f}%"
                if isinstance(boss_hp_d, dict)
                else ""
            )
            slot_txt = " | ".join(
                f"#{s['slot']}(S{int(s['sat'])}/V{int(s['val'])}" + (f"/数{s['nums']}" if s["is_lily"] else "") + ")"
                for s in report["slot_stats"]
            )
            miss_str = "、".join(report.get("cell_missing", [])[:8]) or "无"
            border_str = "、".join(report.get("cell_borderline", [])[:6]) or "无"
            skip_str = "、".join(report.get("cell_skipped", [])[:8]) or "无"
            summary = (
                f"识别状态：{report['state']}（命中模板：{report['hit_template'] or '无'}）   |   "
                f"底部能量豆：{report['pf_ready']}/{report['pf_total']} 颗（绿占比={report['pf_ratios']}）   |   "
                f"顶部进度条：{prog_txt}{boss_hp_txt}\n"
                f"小推车分数：{report['mower_scores'] or '未采样基准'}   |   卡槽亮度：{slot_txt}\n"
                f"补阵排查 → [红框会补]: {miss_str}  |  [橙框低分未达阈值]: {border_str}  |  [紫框被跳过]: {skip_str}"
            )
            tk.Label(
                win,
                text=summary,
                bg="#155FA0",
                fg="#FFFFFF",
                font=("Microsoft YaHei UI", 9, "bold"),
                justify="left",
                anchor="w",
                padx=12,
                pady=8,
                wraplength=1060,
            ).pack(fill="x")

            photo, _, dw, dh = _bgr_to_tk_photo(annotated, max_width=1080, max_height=580, master=win)
            c = tk.Canvas(win, width=dw, height=dh, highlightthickness=0)
            c.pack(padx=10, pady=8)
            c.create_image(0, 0, anchor="nw", image=photo)
            c._photo = photo  # type: ignore[attr-defined]
            self._mini_btn(win, "关闭诊断窗口", win.destroy, "#455A64").pack(pady=(0, 10))
        except Exception as exc:
            messagebox.showerror("识别诊断失败", f"无法完成实时识别诊断：{exc}", parent=self.root)

    # ==========================================================================
    # 全局设置（ADB / 飞书）与当前世界配置保存
    # ==========================================================================

    def _cmd_save_current_world(self) -> None:
        """保存当前存档×世界的全部阵型、喂豆、换植物与运行参数；若挂机运行中则立即热更新生效。"""
        if self._save_current_world_quiet():
            reloaded = self._push_hot_reload_to_bot(sync_level=True)
            ts = datetime.now().strftime("%H:%M:%S")
            if reloaded:
                self.lbl_run_status.config(
                    text=f"🔥 已保存并热更新到运行中的挂机【{self.current_save} / {self.current_world}】（{ts}）"
                )
            else:
                self.lbl_run_status.config(
                    text=f"已保存【{self.current_save} / {self.current_world}】全部可视化配置（{ts}，点开始即生效）"
                )

    def _cmd_scan_adb_devices(self) -> None:
        """扫描当前在线 ADB 设备并自动填入序列号输入框。"""
        try:
            adb = AdbClient(
                adb_path=self.var_adb_path.get().strip() or "adb",
                mode=self.var_adb_mode.get().strip() or "auto",
                auto_connect_targets=list(self.app_cfg.get("adb", {}).get("auto_connect_targets", [])),
                keep_screen_on=False,
            )
            serial = adb.connect_and_select(interactive=False)
            self.var_adb_serial.set(serial)
            messagebox.showinfo("扫描成功", f"已发现并连通在线设备：{serial}", parent=self.root)
        except Exception as exc:
            messagebox.showerror("扫描失败", str(exc), parent=self.root)

    def _cmd_save_global_settings(self) -> None:
        """将界面上的 ADB 与飞书配置保存到 config.yaml。"""
        self.app_cfg["profile_name"] = self.profile_name
        adb_c = self.app_cfg.setdefault("adb", {})
        adb_c["adb_path"] = self.var_adb_path.get().strip() or "adb"
        adb_c["mode"] = self.var_adb_mode.get().strip() or "auto"
        adb_c["serial"] = self.var_adb_serial.get().strip()

        fs = self.app_cfg.setdefault("feishu", {})
        fs["enabled"] = bool(self.var_fs_enabled.get())
        fs["webhook_url"] = self.var_fs_webhook.get().strip()
        fs["secret"] = self.var_fs_secret.get().strip()
        fs["keyword_prefix"] = self.var_fs_prefix.get().strip()
        fs["progress_report_every_n_levels"] = max(0, int(self.var_fs_report_n.get()))
        save_app_config(self.app_cfg, self.config_path)
        reloaded = self._push_hot_reload_to_bot(sync_level=False)
        extra = "\n（飞书通知参数已实时热更新到当前运行中的挂机！）" if reloaded else ""
        messagebox.showinfo("保存成功", f"全局设备与飞书配置已保存至：\n{self.config_path}{extra}", parent=self.root)

    def _cmd_test_feishu(self) -> None:
        """按当前界面填写的飞书参数发送一条纯文本测试消息。"""
        notifier = FeishuNotifier(
            webhook_url=self.var_fs_webhook.get().strip(),
            enabled=True,
            secret=self.var_fs_secret.get().strip(),
            keyword_prefix=self.var_fs_prefix.get().strip(),
        )
        ok = notifier.send_text(
            title="飞书通知连通性测试（可视化控制中心）",
            content=f"存档/世界: {self.current_save} / {self.current_world}\n收到此消息说明飞书配置正常！",
            force=True,
        )
        if ok:
            messagebox.showinfo("发送成功", "飞书测试消息已成功发送，请查看飞书群！", parent=self.root)
        else:
            messagebox.showerror("发送失败", "发送失败，请检查 Webhook 地址、关键词前缀或签名密钥。", parent=self.root)

    # ==========================================================================
    # 挂机后台线程启停、暂停与线程安全 UI 同步
    # ==========================================================================

    def _cmd_start_bot(self) -> None:
        """保存当前世界配置并在后台线程启动无尽挂机状态机。"""
        if self._is_bot_running() or self.world_cfg is None:
            return
        if not self.profile_calibrated:
            messagebox.showwarning("尚未校准设备", "请先切换到【设备/校准/飞书】标签页完成第 1 步【校准5×9草坪与卡槽】！", parent=self.root)
            return
        if not self._save_current_world_quiet():
            return

        # 同步界面最新飞书/ADB 到内存配置并保存
        self.app_cfg["profile_name"] = self.profile_name
        self.app_cfg.setdefault("adb", {})["adb_path"] = self.var_adb_path.get().strip() or "adb"
        self.app_cfg["adb"]["mode"] = self.var_adb_mode.get().strip() or "auto"
        self.app_cfg["adb"]["serial"] = self.var_adb_serial.get().strip()
        fs = self.app_cfg.setdefault("feishu", {})
        fs["enabled"] = bool(self.var_fs_enabled.get())
        fs["webhook_url"] = self.var_fs_webhook.get().strip()
        fs["secret"] = self.var_fs_secret.get().strip()
        fs["keyword_prefix"] = self.var_fs_prefix.get().strip()
        fs["progress_report_every_n_levels"] = max(0, int(self.var_fs_report_n.get()))
        save_app_config(self.app_cfg, self.config_path)

        self._stop_event.clear()
        self._pause_event.clear()
        self._set_running_buttons(running=True)

        world_cfg_ref = self.world_cfg
        eff_cfg = merge_world_app_config(self.app_cfg, world_cfg_ref)
        patches_dir = get_world_patches_dir(self.profile_name, self.current_save, self.current_world, root=self.root_dir)

        def _worker() -> None:
            adb: Optional[AdbClient] = None
            try:
                adb = self._build_adb_client(keep_screen_on=True)
                fs_cfg = eff_cfg.get("feishu", {})
                notifier = FeishuNotifier(
                    webhook_url=str(fs_cfg.get("webhook_url", "")),
                    enabled=bool(fs_cfg.get("enabled", True)),
                    secret=str(fs_cfg.get("secret", "")),
                    keyword_prefix=str(fs_cfg.get("keyword_prefix", "[PVZ2无尽]")),
                    cooldown_sec=int(fs_cfg.get("cooldown_sec", 60)),
                )
                lm = LineupManager(
                    adb=adb,
                    profile=self.profile,
                    lineup_cfg=eff_cfg.get("lineup", {}),
                    safety_cfg=eff_cfg.get("safety", {}),
                    snapshot=world_cfg_ref.snapshot,
                    root_dir=self.root_dir,
                    lineup_name=world_cfg_ref.world_name,
                    patches_dir=patches_dir,
                )

                def _on_alert(title: str, detail: str) -> str:
                    done_evt = threading.Event()
                    box: Dict[str, str] = {"action": "stop"}
                    self._alert_queue.put((title, detail, done_evt, box))
                    while not done_evt.is_set():
                        if self._stop_event.is_set():
                            return "stop"
                        done_evt.wait(0.2)
                    return box.get("action", "stop")

                bot = EndlessBot(
                    adb=adb,
                    profile=self.profile,
                    lineup_manager=lm,
                    notifier=notifier,
                    app_cfg=eff_cfg,
                    root_dir=self.root_dir,
                    world_cfg=world_cfg_ref,
                    stop_event=self._stop_event,
                    pause_event=self._pause_event,
                    on_status=lambda st: self._status_queue.put_nowait(st),
                    on_alert=_on_alert,
                    on_world_config_changed=lambda wc: self._world_sync_queue.put_nowait(wc),
                )
                # 挂接活跃状态机引用，使可视化界面修改参数可实时热更新生效
                self._active_bot = bot
                bot.run_forever()
            except Exception as exc:
                logger.exception("挂机线程启动或运行异常: %s", exc)
                self._status_queue.put_nowait({"state": f"异常中止: {exc}", "error": True})
            finally:
                self._active_bot = None
                if adb is not None:
                    adb.cleanup()
                self._status_queue.put_nowait({"finished": True})

        self._bot_thread = threading.Thread(target=_worker, name="EndlessBotWorker", daemon=True)
        self._bot_thread.start()
        logger.info("已启动后台挂机线程 [%s / %s]（第 %d 关起）", self.current_save, self.current_world, world_cfg_ref.current_level)

    def _cmd_toggle_pause(self) -> None:
        """暂停或恢复后台挂机循环。"""
        if not self._is_bot_running():
            return
        if self._pause_event.is_set():
            self._pause_event.clear()
            self.btn_pause.config(text="⏸ 暂停", bg="#F57C00")
            logger.info("用户恢复挂机轮询。")
        else:
            self._pause_event.set()
            self.btn_pause.config(text="▶ 继续", bg="#0288D1")
            logger.info("用户已手动暂停挂机。")

    def _cmd_stop_bot(self) -> None:
        """请求后台挂机线程安全停止。"""
        if not self._is_bot_running():
            return
        self._stop_event.set()
        self._pause_event.clear()
        self.lbl_run_status.config(text="正在安全停止挂机线程，请稍候…")
        logger.info("用户点击停止挂机，等待当前操作结束…")

    def _set_running_buttons(self, running: bool) -> None:
        """同步启停与暂停按钮的可用状态。"""
        self.btn_start.config(state="disabled" if running else "normal")
        self.btn_pause.config(state="normal" if running else "disabled", text="⏸ 暂停", bg="#F57C00")
        self.btn_stop.config(state="normal" if running else "disabled")

    def _cmd_clear_log(self) -> None:
        """清空界面日志显示区与历史缓存（不影响 logs/pvz2_bot.log 磁盘日志文件）。"""
        self._log_history.clear()
        self.txt_log.config(state="normal")
        self.txt_log.delete("1.0", "end")
        self.txt_log.config(state="disabled")
        if self._log_popup_text is not None:
            try:
                if self._log_popup_text.winfo_exists():
                    self._log_popup_text.config(state="normal")
                    self._log_popup_text.delete("1.0", "end")
                    self._log_popup_text.config(state="disabled")
            except tk.TclError:
                pass

    def _cmd_open_log_window(self) -> None:
        """弹出可自由缩放的独立运行日志大窗口（实时同步、支持关键词筛选与一键复制）。"""
        if self._log_popup_win is not None:
            try:
                if self._log_popup_win.winfo_exists():
                    self._log_popup_win.lift()
                    self._log_popup_win.focus_set()
                    return
            except tk.TclError:
                pass

        win = tk.Toplevel(self.root)
        win.title("无尽挑战 - 实时运行日志大窗口（可自由拖动缩放）")
        win.geometry("1080x640")
        win.minsize(720, 400)
        win.configure(bg="#14181F")

        top = tk.Frame(win, bg="#14181F", padx=10, pady=6)
        top.pack(fill="x")
        tk.Label(top, text="关键词筛选:", bg="#14181F", fg="#CFD8DC", font=("Microsoft YaHei UI", 9, "bold")).pack(side="left")
        var_filter = tk.StringVar(value="")
        ent_filter = tk.Entry(top, textvariable=var_filter, width=26, font=("Microsoft YaHei UI", 9))
        ent_filter.pack(side="left", padx=(4, 10))

        var_auto = tk.BooleanVar(value=True)
        tk.Checkbutton(
            top,
            text="自动滚到底部",
            variable=var_auto,
            bg="#14181F",
            fg="#80DEEA",
            selectcolor="#1A1F26",
            activebackground="#14181F",
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left", padx=4)

        body = tk.Frame(win, bg="#0F1319", padx=8, pady=4)
        body.pack(fill="both", expand=True)
        txt = tk.Text(
            body,
            bg="#0F1319",
            fg="#ECEFF1",
            insertbackground="#FFFFFF",
            font=("Consolas", 10),
            wrap="word",
            state="disabled",
            relief="flat",
        )
        sb = ttk.Scrollbar(body, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        txt.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        txt.tag_config("WARNING", foreground="#FFD54F")
        txt.tag_config("ERROR", foreground="#EF5350")
        txt.tag_config("INFO", foreground="#CFD8DC")

        def _refill(*_args: object) -> None:
            kw = var_filter.get().strip().lower()
            txt.config(state="normal")
            txt.delete("1.0", "end")
            for lv, line in self._log_history:
                if kw and kw not in line.lower():
                    continue
                tag = lv if lv in ("WARNING", "ERROR", "INFO") else "INFO"
                txt.insert("end", line + "\n", tag)
            if var_auto.get():
                txt.see("end")
            txt.config(state="disabled")

        def _copy_all() -> None:
            content = txt.get("1.0", "end-1c")
            win.clipboard_clear()
            win.clipboard_append(content)
            messagebox.showinfo("已复制", "已将当前日志大窗口内的全部内容复制到剪贴板！", parent=win)

        self._mini_btn(top, "清空显示", self._cmd_clear_log, "#455A64").pack(side="right", padx=2)
        self._mini_btn(top, "📋 复制当前日志", _copy_all, "#00695C").pack(side="right", padx=4)
        self._mini_btn(top, "重置筛选", lambda: var_filter.set(""), "#546E7A").pack(side="left", padx=2)
        var_filter.trace_add("write", _refill)

        self._log_popup_win = win
        self._log_popup_text = txt
        self._log_popup_filter = var_filter
        self._log_popup_autoscroll = var_auto
        _refill()

        def _on_popup_close() -> None:
            self._log_popup_win = None
            self._log_popup_text = None
            self._log_popup_filter = None
            self._log_popup_autoscroll = None
            win.destroy()

        win.protocol("WM_DELETE_WINDOW", _on_popup_close)

    def _show_bot_alert_dialog(self, title: str, detail: str, done_evt: threading.Event, box: Dict[str, str]) -> None:
        """在主线程弹出中文告警决策弹窗，让用户选择继续、刷新基准后继续或停止挂机。"""
        dlg = tk.Toplevel(self.root)
        dlg.title(f"无尽挂机告警：{title}")
        dlg.configure(bg="#1E242B")
        dlg.resizable(False, False)
        dlg.transient(self.root)
        dlg.lift()
        dlg.attributes("-topmost", True)
        dlg.after(250, lambda: dlg.attributes("-topmost", False))

        tk.Label(
            dlg,
            text=f"⚠ {title}",
            bg="#C62828",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 11, "bold"),
            padx=14,
            pady=8,
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            dlg,
            text=detail,
            bg="#1E242B",
            fg="#ECEFF1",
            font=("Microsoft YaHei UI", 9),
            justify="left",
            wraplength=560,
            padx=14,
            pady=12,
        ).pack(fill="x")

        def _choose(act: str) -> None:
            box["action"] = act
            done_evt.set()
            dlg.destroy()

        btn_bar = tk.Frame(dlg, bg="#1E242B")
        btn_bar.pack(pady=(0, 12))
        self._mini_btn(btn_bar, "▶ 已处理，继续挂机", lambda: _choose("continue"), "#2E7D32").pack(side="left", padx=6)
        self._mini_btn(btn_bar, "📷 刷新视觉基准后继续", lambda: _choose("refresh"), "#1565C0").pack(side="left", padx=6)
        self._mini_btn(btn_bar, "⏹ 停止挂机", lambda: _choose("stop"), "#C62828").pack(side="left", padx=6)
        dlg.protocol("WM_DELETE_WINDOW", lambda: _choose("stop"))

    def _poll_async_queues(self) -> None:
        """主线程周期性拉取日志队列、状态队列、世界自动变更与告警弹窗请求。"""
        # 1. 刷出增量日志（同时写入会话缓存、主界面底部日志框与独立大窗口）
        new_records: List[Tuple[str, str]] = []
        while True:
            try:
                level, msg = self._log_queue.get_nowait()
                new_records.append((level, msg))
            except queue.Empty:
                break

        if new_records:
            self._log_history.extend(new_records)
            if len(self._log_history) > 3000:
                self._log_history = self._log_history[-2400:]

            self.txt_log.config(state="normal")
            for level, msg in new_records:
                tag = level if level in ("WARNING", "ERROR", "INFO") else "INFO"
                self.txt_log.insert("end", msg + "\n", tag)
            line_count = int(self.txt_log.index("end-1c").split(".")[0])
            if line_count > 1200:
                self.txt_log.delete("1.0", f"{line_count - 900}.0")
            self.txt_log.see("end")
            self.txt_log.config(state="disabled")

            # 实时同步推送至独立日志大窗口（若已打开）
            if self._log_popup_text is not None:
                try:
                    if self._log_popup_text.winfo_exists():
                        kw = (self._log_popup_filter.get() if self._log_popup_filter else "").strip().lower()
                        self._log_popup_text.config(state="normal")
                        for level, msg in new_records:
                            if kw and kw not in msg.lower():
                                continue
                            tag = level if level in ("WARNING", "ERROR", "INFO") else "INFO"
                            self._log_popup_text.insert("end", msg + "\n", tag)
                        if self._log_popup_autoscroll is None or self._log_popup_autoscroll.get():
                            self._log_popup_text.see("end")
                        self._log_popup_text.config(state="disabled")
                except tk.TclError:
                    self._log_popup_win = None
                    self._log_popup_text = None

        # 2. 更新运行状态条
        while True:
            try:
                st = self._status_queue.get_nowait()
            except queue.Empty:
                break
            if st.get("finished"):
                self._set_running_buttons(running=False)
                self.lbl_run_status.config(text="状态：已停止 | 可随时修改参数或切换存档/世界")
            elif st.get("error"):
                self.lbl_run_status.config(text=f"状态：{st.get('state')}")
            else:
                lvl = st.get("level", self.var_cur_level.get())
                mx = st.get("max_level", self.var_max_level.get())
                kind = "Boss关" if st.get("is_boss") else "普通关"
                cleared = st.get("levels_cleared", 0)
                pf = f"{st.get('pf_count', 0)}/{st.get('pf_max', 0)}"
                prog = st.get("progress_pct")
                prog_str = f"{prog:.1f}%" if isinstance(prog, (int, float)) else "-"
                self.lbl_run_status.config(
                    text=f"状态：{st.get('state')} | [{self.current_save}/{self.current_world}] 第 {lvl}/{mx} 关({kind}) | 已通 {cleared} 关 | 豆:{pf} | 进度:{prog_str}"
                )

        # 3. 后台过关/换植物/静默采样后增量同步运行态字段（绝不整对象覆盖，防止冲掉用户刚改的页面参数）
        while True:
            try:
                wc = self._world_sync_queue.get_nowait()
            except queue.Empty:
                break
            if self.world_cfg is not None and wc.save_name == self.current_save and wc.world_name == self.current_world:
                prev_loading = self._loading_ui
                self._loading_ui = True
                try:
                    self.world_cfg.current_level = wc.current_level
                    self.var_cur_level.set(wc.current_level)
                    self.world_cfg.patches_captured_at = wc.patches_captured_at
                    # 仅按 (row, col, trigger) 增量同步后台运行态，绝不整表覆盖冲掉用户刚在界面上新增的换植物任务
                    if wc is not self.world_cfg:
                        remote_map = {(t.row, t.col, t.trigger): t for t in wc.cell_swaps}
                        for local_t in self.world_cfg.cell_swaps:
                            rem = remote_map.get((local_t.row, local_t.col, local_t.trigger))
                            if rem is not None:
                                local_t.swapped_active = rem.swapped_active
                                local_t.enabled = rem.enabled
                                if rem.restore_slot >= 0 and local_t.restore_slot < 0:
                                    local_t.restore_slot = rem.restore_slot
                                local_t.restore_boss_feed = rem.restore_boss_feed
                    self.world_cfg.snapshot.captured_at = wc.snapshot.captured_at
                    self.world_cfg.snapshot.empty_patch_files = list(wc.snapshot.empty_patch_files)
                    self.world_cfg.snapshot.lawnmower_patch_files = dict(wc.snapshot.lawnmower_patch_files)
                    # 同步后台换植物/恢复原植物引起的卡槽绑定、喂豆标记与基准文件名变更，防止界面随后热更新把旧卡槽覆盖回去
                    if wc is not self.world_cfg:
                        for key, spec in wc.snapshot.cells.items():
                            cur_spec = self.world_cfg.snapshot.cells.get(key)
                            if cur_spec is not None:
                                cur_spec.slot_indices = list(spec.slot_indices)
                                cur_spec.boss_feed_target = bool(spec.boss_feed_target)
                                cur_spec.monitored = bool(spec.monitored)
                                if spec.patch_file:
                                    cur_spec.patch_file = spec.patch_file
                            else:
                                self.world_cfg.snapshot.cells[key] = CellLineupSpec(
                                    row=spec.row,
                                    col=spec.col,
                                    slot_indices=list(spec.slot_indices),
                                    monitored=bool(spec.monitored),
                                    boss_feed_target=bool(spec.boss_feed_target),
                                    normal_feed_target=bool(spec.normal_feed_target),
                                    patch_file=str(spec.patch_file),
                                )
                        # 若后台已将某格从监控中铲空移除（如临时腾空），同步移除界面旧缓存
                        for stale_k in [k for k in list(self.world_cfg.snapshot.cells.keys()) if k not in wc.snapshot.cells]:
                            self.world_cfg.snapshot.cells.pop(stale_k, None)
                    self._refresh_cell_swaps_tree()
                    self._update_cell_swap_save_status(saved_now=False)
                    self._redraw_canvas()
                finally:
                    self._loading_ui = prev_loading

        # 4. 弹出告警决策弹窗
        while True:
            try:
                title, detail, done_evt, box = self._alert_queue.get_nowait()
            except queue.Empty:
                break
            self._show_bot_alert_dialog(title, detail, done_evt, box)

        self.root.after(120, self._poll_async_queues)

    def _on_close(self) -> None:
        """窗口关闭前提示停止运行中的挂机并自动保存当前配置。"""
        if self._is_bot_running():
            ok = messagebox.askyesno(
                "确认退出控制中心",
                "无尽挂机仍在后台运行中，是否停止挂机并退出窗口？",
                parent=self.root,
            )
            if not ok:
                return
            self._stop_event.set()
            self._pause_event.clear()
        self._save_current_world_quiet()
        self.root.destroy()

    def run(self) -> None:
        """启动可视化控制中心主循环。"""
        self.root.mainloop()
