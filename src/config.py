"""配置与设备 Profile 管理模块。

负责加载全局运行配置（config.yaml）、设备分辨率校准配置（profile.yaml）
以及启动时刻捕获的阵容快照配置（lineup_snapshot.json）。
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import shutil
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)
# 世界配置持久化互斥锁（防止 GUI 主线程与后台挂机线程并发写 world_config.json 导致文件截断或相互覆盖）
_WORLD_SAVE_LOCK = threading.RLock()


@dataclass
class Rect:
    """屏幕矩形区域定义，坐标单位均为当前设备截图像素。"""

    # 区域左上角 X 坐标
    x1: int
    # 区域左上角 Y 坐标
    y1: int
    # 区域右下角 X 坐标
    x2: int
    # 区域右下角 Y 坐标
    y2: int

    @property
    def width(self) -> int:
        """返回矩形宽度（像素）。"""
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        """返回矩形高度（像素）。"""
        return max(0, self.y2 - self.y1)

    @property
    def center(self) -> Tuple[int, int]:
        """返回矩形中心点坐标 (cx, cy)。"""
        return (self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2

    def to_dict(self) -> Dict[str, int]:
        """序列化为可写入 YAML/JSON 的字典。"""
        return {"x1": int(self.x1), "y1": int(self.y1), "x2": int(self.x2), "y2": int(self.y2)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Rect":
        """从字典还原 Rect 对象，并确保左上角不大于右下角。"""
        x1, x2 = int(data["x1"]), int(data["x2"])
        y1, y2 = int(data["y1"]), int(data["y2"])
        return cls(x1=min(x1, x2), y1=min(y1, y2), x2=max(x1, x2), y2=max(y1, y2))


@dataclass
class Point:
    """屏幕单点坐标定义。"""

    # 水平 X 像素坐标
    x: int
    # 垂直 Y 像素坐标
    y: int

    def to_dict(self) -> Dict[str, int]:
        """序列化为字典。"""
        return {"x": int(self.x), "y": int(self.y)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Point":
        """从字典还原 Point 对象。"""
        return cls(x=int(data["x"]), y=int(data["y"]))


@dataclass
class DeviceProfile:
    """单个设备（模拟器或具体型号真机）的画面布局校准配置。"""

    # Profile 名称，对应 profiles/<name> 目录
    name: str
    # 校准时的屏幕宽度（像素），用于运行时校验分辨率是否变化
    screen_width: int
    # 校准时的屏幕高度（像素）
    screen_height: int
    # 5 行 x 9 列草坪整体外接矩形
    lawn_rect: Rect
    # 植物卡槽整体外接矩形（按横向或纵向均匀切分出各卡槽）
    seed_bar_rect: Rect
    # 卡槽数量（常见为 7 或 8）
    seed_slot_count: int = 8
    # 卡槽排列方向: horizontal(顶部横向) | vertical(左侧纵向)
    seed_bar_orientation: str = "horizontal"
    # 底部能量豆槽区域列表（用于检测绿色高亮能量豆并触发点击/拖拽）
    plant_food_rects: List[Rect] = field(default_factory=list)
    # 左侧 5 行小推车检测区域列表（从第 1 行到第 5 行）
    lawnmower_rects: List[Rect] = field(default_factory=list)
    # Boss 前免费补给抽卡选项区域列表（一般 3 个选项，禁止包含钻石购买按钮）
    buff_slot_rects: List[Rect] = field(default_factory=list)
    # 顶部关卡波次进度条区域（仅框选细长横向进度条轨道本身，用于普通关按 0%~100% 区间喂豆，与旗子数量无关）
    progress_bar_rect: Optional[Rect] = None
    # 常用固定功能按钮的兜底点击坐标（模板匹配未命中或辅助点击时使用）
    # 支持的 key: pause, speed_up, start_battle, lets_rock, last_selection, next_level, buff_confirm
    buttons: Dict[str, Point] = field(default_factory=dict)

    def get_cell_rect(self, row: int, col: int) -> Rect:
        """根据草坪矩形计算指定 (row, col) 格子的屏幕区域（row: 0~4, col: 0~8）。"""
        cell_w = self.lawn_rect.width / 9.0
        cell_h = self.lawn_rect.height / 5.0
        x1 = int(round(self.lawn_rect.x1 + col * cell_w))
        y1 = int(round(self.lawn_rect.y1 + row * cell_h))
        x2 = int(round(self.lawn_rect.x1 + (col + 1) * cell_w))
        y2 = int(round(self.lawn_rect.y1 + (row + 1) * cell_h))
        return Rect(x1=x1, y1=y1, x2=x2, y2=y2)

    def get_seed_slot_rect(self, slot_index: int) -> Rect:
        """根据卡槽区域与排列方向计算第 slot_index 个卡槽（从 1 开始）的屏幕区域。"""
        if slot_index < 1 or slot_index > self.seed_slot_count:
            raise ValueError(f"卡槽编号越界: {slot_index}，有效范围 1~{self.seed_slot_count}")
        idx = slot_index - 1
        if self.seed_bar_orientation == "vertical":
            slot_h = self.seed_bar_rect.height / float(self.seed_slot_count)
            y1 = int(round(self.seed_bar_rect.y1 + idx * slot_h))
            y2 = int(round(self.seed_bar_rect.y1 + (idx + 1) * slot_h))
            return Rect(x1=self.seed_bar_rect.x1, y1=y1, x2=self.seed_bar_rect.x2, y2=y2)

        slot_w = self.seed_bar_rect.width / float(self.seed_slot_count)
        x1 = int(round(self.seed_bar_rect.x1 + idx * slot_w))
        x2 = int(round(self.seed_bar_rect.x1 + (idx + 1) * slot_w))
        return Rect(x1=x1, y1=self.seed_bar_rect.y1, x2=x2, y2=self.seed_bar_rect.y2)

    def to_dict(self) -> Dict[str, Any]:
        """将设备校准配置序列化为字典，便于保存到 profile.yaml。"""
        return {
            "name": self.name,
            "screen_width": self.screen_width,
            "screen_height": self.screen_height,
            "lawn_rect": self.lawn_rect.to_dict(),
            "seed_bar_rect": self.seed_bar_rect.to_dict(),
            "seed_slot_count": self.seed_slot_count,
            "seed_bar_orientation": self.seed_bar_orientation,
            "plant_food_rects": [r.to_dict() for r in self.plant_food_rects],
            "lawnmower_rects": [r.to_dict() for r in self.lawnmower_rects],
            "buff_slot_rects": [r.to_dict() for r in self.buff_slot_rects],
            "progress_bar_rect": self.progress_bar_rect.to_dict() if self.progress_bar_rect is not None else None,
            "buttons": {k: v.to_dict() for k, v in self.buttons.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DeviceProfile":
        """从 YAML 字典反序列化 DeviceProfile。"""
        raw_prog = data.get("progress_bar_rect")
        return cls(
            name=str(data["name"]),
            screen_width=int(data["screen_width"]),
            screen_height=int(data["screen_height"]),
            lawn_rect=Rect.from_dict(data["lawn_rect"]),
            seed_bar_rect=Rect.from_dict(data["seed_bar_rect"]),
            seed_slot_count=int(data.get("seed_slot_count", 8)),
            seed_bar_orientation=str(data.get("seed_bar_orientation", "horizontal")),
            plant_food_rects=[Rect.from_dict(r) for r in data.get("plant_food_rects", [])],
            lawnmower_rects=[Rect.from_dict(r) for r in data.get("lawnmower_rects", [])],
            buff_slot_rects=[Rect.from_dict(r) for r in data.get("buff_slot_rects", [])],
            progress_bar_rect=Rect.from_dict(raw_prog) if isinstance(raw_prog, dict) else None,
            buttons={k: Point.from_dict(v) for k, v in data.get("buttons", {}).items()},
        )


@dataclass
class CellLineupSpec:
    """单个草坪格子在启动时刻记录的阵容规格。"""

    # 格子所在行（0~4，展示给用户时 +1）
    row: int
    # 格子所在列（0~8，展示给用户时 +1）
    col: int
    # 该格子绑定的卡槽编号列表（从 1 开始）；单层植物仅 1 个元素，叠种植物按先底层后上层排列
    slot_indices: List[int] = field(default_factory=list)
    # 是否纳入补阵与缺损监控（空草坪设为 False）
    monitored: bool = True
    # 是否为 Boss 关喂能量豆的目标格
    boss_feed_target: bool = False
    # 基准图文件名（相对 lineup_cells 目录）
    patch_file: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 JSON 字典。"""
        return {
            "row": self.row,
            "col": self.col,
            "slot_indices": list(self.slot_indices),
            "monitored": self.monitored,
            "boss_feed_target": self.boss_feed_target,
            "patch_file": self.patch_file,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CellLineupSpec":
        """从 JSON 字典还原格子阵容规格。"""
        return cls(
            row=int(data["row"]),
            col=int(data["col"]),
            slot_indices=[int(x) for x in data.get("slot_indices", [])],
            monitored=bool(data.get("monitored", True)),
            boss_feed_target=bool(data.get("boss_feed_target", False)),
            patch_file=str(data.get("patch_file", "")),
        )


@dataclass
class LineupSnapshot:
    """启动脚本那一刻捕获的完整阵型快照。"""

    # 所属设备 Profile 名称
    profile_name: str
    # 捕获时间戳（ISO 字符串）
    captured_at: str
    # 无尽世界/阵容名称（同一设备下不同无尽世界各自独立保存阵型与底图，共用按钮模板与坐标）
    lineup_name: str = "默认世界"
    # 受监控格子的阵容配置映射，key 为 "row,col"
    cells: Dict[str, CellLineupSpec] = field(default_factory=dict)
    # 基准空草坪图块文件名列表（用于判断格子是否被啃空/炸空）
    empty_patch_files: List[str] = field(default_factory=list)
    # 基准小推车图块文件名映射，key 为行号字符串 "0"~"4"
    lawnmower_patch_files: Dict[str, str] = field(default_factory=dict)
    # 启动采阵时标定为“空地”的全部草坪格坐标 [row, col]（供自动种能量花挑选安全空地）
    empty_cells: List[List[int]] = field(default_factory=list)
    # 启动采阵时标记为“能量花”的卡槽编号列表（1~N，支持单卡或能量花+模仿者）
    power_lily_slots: List[int] = field(default_factory=list)
    # 可选：普通关专属喂豆目标格列表 [row, col]（当关闭“普通关复用Boss喂豆格”时生效）
    normal_feed_cells: List[List[int]] = field(default_factory=list)

    def get_boss_feed_cells(self) -> List[Tuple[int, int]]:
        """返回所有标记为 Boss 喂豆目标的格子坐标列表 (row, col)。"""
        targets: List[Tuple[int, int]] = []
        for spec in self.cells.values():
            if spec.boss_feed_target:
                targets.append((spec.row, spec.col))
        return sorted(targets)

    def get_normal_feed_cells(self, use_boss_fallback: bool = True) -> List[Tuple[int, int]]:
        """返回普通关进度条喂豆的目标格坐标列表 (row, col)；开启复用时直接沿用 Boss 喂豆格。"""
        if use_boss_fallback:
            return self.get_boss_feed_cells()
        coords: List[Tuple[int, int]] = []
        seen = set()
        for item in self.normal_feed_cells:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                r, c = int(item[0]), int(item[1])
                if 0 <= r < 5 and 0 <= c < 9 and (r, c) not in seen:
                    seen.add((r, c))
                    coords.append((r, c))
        return sorted(coords)

    def get_empty_cells(self) -> List[Tuple[int, int]]:
        """返回可用于种植能量花的安全空草坪格列表 (row, col)，按从左到右（远离出怪口）优先排序。"""
        coords: List[Tuple[int, int]] = []
        seen = set()

        # 步骤 1：优先使用采阵时显式记录的空草坪格列表
        for item in self.empty_cells:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                r, c = int(item[0]), int(item[1])
                if 0 <= r < 5 and 0 <= c < 9 and (r, c) not in seen:
                    seen.add((r, c))
                    coords.append((r, c))

        # 步骤 2：兼容旧版快照，从空草坪图块文件名 empty_{r}_{c}.png 中解析空地坐标
        if not coords:
            for fname in self.empty_patch_files:
                m = re.match(r"empty_(\d+)_(\d+)", str(fname))
                if m:
                    r, c = int(m.group(1)), int(m.group(2))
                    if 0 <= r < 5 and 0 <= c < 9 and (r, c) not in seen:
                        seen.add((r, c))
                        coords.append((r, c))

        # 步骤 3：若仍为空（用户未点“标为空草坪”），回退为 5x9 中未纳入监控的未绑定格子
        if not coords:
            occupied = {(spec.row, spec.col) for spec in self.cells.values()}
            for r in range(5):
                for c in range(9):
                    if (r, c) not in occupied:
                        coords.append((r, c))

        # 优先选择列号较小（靠左、离右侧出怪口更远、更安全）且靠中间行的空地
        coords.sort(key=lambda p: (p[1], abs(p[0] - 2), p[0]))
        return coords

    def get_power_lily_slots(self, fallback_slots: Optional[List[int]] = None) -> List[int]:
        """返回生效的能量花卡槽编号列表（优先使用采阵快照标记，未标记时回退到全局配置）。"""
        raw = self.power_lily_slots if self.power_lily_slots else list(fallback_slots or [])
        result: List[int] = []
        for s in raw:
            idx = int(s)
            if idx >= 1 and idx not in result:
                result.append(idx)
        return result

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 JSON 字典。"""
        return {
            "profile_name": self.profile_name,
            "captured_at": self.captured_at,
            "lineup_name": self.lineup_name,
            "cells": {k: v.to_dict() for k, v in self.cells.items()},
            "empty_patch_files": list(self.empty_patch_files),
            "lawnmower_patch_files": dict(self.lawnmower_patch_files),
            "empty_cells": [list(p) for p in self.empty_cells],
            "power_lily_slots": [int(s) for s in self.power_lily_slots],
            "normal_feed_cells": [list(p) for p in self.normal_feed_cells],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LineupSnapshot":
        """从 JSON 字典还原阵型快照（向后兼容旧版未含 lineup_name/empty_cells/power_lily_slots/normal_feed_cells 的快照）。"""
        return cls(
            profile_name=str(data["profile_name"]),
            captured_at=str(data.get("captured_at", "")),
            lineup_name=str(data.get("lineup_name") or "默认世界"),
            cells={k: CellLineupSpec.from_dict(v) for k, v in data.get("cells", {}).items()},
            empty_patch_files=[str(x) for x in data.get("empty_patch_files", [])],
            lawnmower_patch_files={str(k): str(v) for k, v in data.get("lawnmower_patch_files", {}).items()},
            empty_cells=[
                [int(p[0]), int(p[1])]
                for p in data.get("empty_cells", [])
                if isinstance(p, (list, tuple)) and len(p) >= 2
            ],
            power_lily_slots=[int(s) for s in data.get("power_lily_slots", [])],
            normal_feed_cells=[
                [int(p[0]), int(p[1])]
                for p in data.get("normal_feed_cells", [])
                if isinstance(p, (list, tuple)) and len(p) >= 2
            ],
        )


@dataclass
class CellSwapTask:
    """场上自动替换植物任务（开局先铲掉指定格子旧植物，再改种新卡槽植物或保持空地；Boss 关任务默认支持普通关自动恢复原植物）。"""

    # 目标格子行号（0~4）
    row: int
    # 目标格子列号（0~8）
    col: int
    # 铲除后改种的卡槽编号（1~N）；0 表示只铲除不补种（空出该格）
    target_slot: int = 0
    # 触发时机: once(下关执行一次后自动更新阵型并移除) | boss(Boss关开局换，默认普关自动恢复) | normal(普通关开局执行) | always(每关开局执行)
    trigger: str = "once"
    # 是否启用该替换任务
    enabled: bool = True
    # Boss 关临时换植物后，切回普通关时是否自动铲回原植物（trigger=="boss" 时默认开启）
    restore_on_other_level: bool = False
    # 切回普通关时要恢复的原卡槽编号：>0 表示恢复种回该卡槽，0 表示恢复为空地，-1 表示尚未记录（执行 Boss 换前自动捕获）
    restore_slot: int = -1
    # 恢复原植物时是否同时还原该格的 Boss 喂豆标记 [豆]
    restore_boss_feed: bool = False
    # 当前是否已处于 Boss 关临时替换状态（用于下一普通关精准触发还原与重开回滚）
    swapped_active: bool = False
    # 起始生效关数（1 表示从第 1 关起不限制；填 N 表示到达第 N 关及之后 current_level >= N 才开始替换）
    min_level: int = 1

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 JSON 字典。"""
        return {
            "row": int(self.row),
            "col": int(self.col),
            "target_slot": int(self.target_slot),
            "trigger": str(self.trigger),
            "enabled": bool(self.enabled),
            "restore_on_other_level": bool(self.restore_on_other_level),
            "restore_slot": int(self.restore_slot),
            "restore_boss_feed": bool(self.restore_boss_feed),
            "swapped_active": bool(self.swapped_active),
            "min_level": max(1, int(self.min_level)),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CellSwapTask":
        """从字典反序列化场上换植物任务（兼容旧版不含恢复字段与起效关数的配置，旧版 boss 任务默认启用普关自动恢复）。"""
        trigger = str(data.get("trigger", "once")).strip().lower()
        if trigger not in ("once", "boss", "normal", "always"):
            trigger = "once"
        default_restore = trigger == "boss"
        raw_restore_slot = data.get("restore_slot", -1)
        try:
            restore_slot = int(raw_restore_slot)
        except (TypeError, ValueError):
            restore_slot = -1
        try:
            min_level = max(1, int(data.get("min_level", 1) or 1))
        except (TypeError, ValueError):
            min_level = 1
        return cls(
            row=max(0, min(4, int(data.get("row", 0)))),
            col=max(0, min(8, int(data.get("col", 0)))),
            target_slot=max(0, int(data.get("target_slot", 0))),
            trigger=trigger,
            enabled=bool(data.get("enabled", True)),
            restore_on_other_level=bool(data.get("restore_on_other_level", default_restore)),
            restore_slot=restore_slot,
            restore_boss_feed=bool(data.get("restore_boss_feed", False)),
            swapped_active=bool(data.get("swapped_active", False)),
            min_level=min_level,
        )


@dataclass
class CardSwapRule:
    """选卡阶段自动换卡规则（用于普通关与 Boss 关切换不同卡槽植物组合）。"""

    # 适用关卡类型: boss(仅Boss关) | normal(仅普通关) | always(每关)
    scope: str = "boss"
    # 要卸掉并替换的卡槽编号（1~N；0 表示不卸旧卡，直接点击目标植物补入空卡槽）
    slot_index: int = 1
    # 目标植物卡片名称（对应 profiles/<设备>/endless/card_bank/<card_name>.png，全世界全存档共用）
    card_name: str = ""
    # 可选：选卡界面目标植物卡片的固定坐标（未截取卡片模板或模板未命中时兜底点击）
    card_point: Optional[Point] = None
    # 是否启用本条换卡规则
    enabled: bool = True
    # 起始生效关数（1 表示从第 1 关起不限制；填 N 表示到达第 N 关及之后 current_level >= N 才开始换卡）
    min_level: int = 1

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 JSON 字典。"""
        return {
            "scope": str(self.scope),
            "slot_index": int(self.slot_index),
            "card_name": str(self.card_name),
            "card_point": self.card_point.to_dict() if self.card_point is not None else None,
            "enabled": bool(self.enabled),
            "min_level": max(1, int(self.min_level)),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CardSwapRule":
        """从字典反序列化选卡换卡规则（兼容旧版不含 min_level 的配置）。"""
        scope = str(data.get("scope", "boss")).strip().lower()
        if scope not in ("boss", "normal", "always"):
            scope = "boss"
        raw_pt = data.get("card_point")
        try:
            min_level = max(1, int(data.get("min_level", 1) or 1))
        except (TypeError, ValueError):
            min_level = 1
        return cls(
            scope=scope,
            slot_index=max(0, int(data.get("slot_index", 1))),
            card_name=str(data.get("card_name", "")).strip(),
            card_point=Point.from_dict(raw_pt) if isinstance(raw_pt, dict) else None,
            enabled=bool(data.get("enabled", True)),
            min_level=min_level,
        )


@dataclass
class EndlessWorldConfig:
    """单个「存档 × 世界」的无尽挑战独立配置（阵型、关数、喂豆、换植物与全部运行参数隔离保存）。"""

    # 所属设备 Profile 名称
    profile_name: str
    # 所属存档名称（如 大号 / 小号）
    save_name: str
    # 所属无尽世界名称（如 神秘埃及 / 海盗港湾 / 未来世界）
    world_name: str
    # 本存档本世界当前所在关数（每次过关自动递增并持久化）
    current_level: int = 1
    # 目标通关最终关数（中文版无尽默认 149 关）
    max_level: int = 149
    # 5x9 阵型快照（格子卡槽绑定、空地、Boss/普通喂豆格、能量花卡槽、小推车基准记录）
    snapshot: LineupSnapshot = field(default_factory=lambda: LineupSnapshot(profile_name="", captured_at=""))
    # 普通关进度条喂豆是否直接复用 Boss 喂豆格 [豆]（关闭后可在地图上单独标定普通关喂豆格）
    normal_feed_use_boss_cells: bool = True
    # 场上自动替换植物任务列表（开局铲旧种新）
    cell_swaps: List[CellSwapTask] = field(default_factory=list)
    # 是否启用选卡界面自动换卡
    card_swap_enabled: bool = False
    # 选卡界面自动换卡前是否先点击「上次选择」
    card_swap_click_last_selection: bool = True
    # 选卡阶段换卡规则列表
    card_swap_rules: List[CardSwapRule] = field(default_factory=list)
    # 本世界专属运行参数覆盖（bot / lineup / boss / normal_feed / safety，合并到全局 config.yaml 之上）
    overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # 最近更新时间戳（ISO 字符串）
    updated_at: str = ""
    # 最近一次采集该存档该世界视觉基准小图（patches）的时间戳，空串表示尚未采样
    patches_captured_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """序列化为可写入 world_config.json 的字典。"""
        return {
            "profile_name": self.profile_name,
            "save_name": self.save_name,
            "world_name": self.world_name,
            "current_level": int(self.current_level),
            "max_level": int(self.max_level),
            "snapshot": self.snapshot.to_dict(),
            "normal_feed_use_boss_cells": bool(self.normal_feed_use_boss_cells),
            "cell_swaps": [task.to_dict() for task in self.cell_swaps],
            "card_swap_enabled": bool(self.card_swap_enabled),
            "card_swap_click_last_selection": bool(self.card_swap_click_last_selection),
            "card_swap_rules": [rule.to_dict() for rule in self.card_swap_rules],
            "overrides": copy.deepcopy(self.overrides),
            "updated_at": self.updated_at,
            "patches_captured_at": self.patches_captured_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EndlessWorldConfig":
        """从 JSON 字典还原单个存档×世界的完整无尽配置。"""
        profile_name = str(data.get("profile_name", ""))
        save_name = str(data.get("save_name") or "默认存档")
        world_name = str(data.get("world_name") or "默认世界")
        raw_snap = data.get("snapshot")
        if isinstance(raw_snap, dict):
            snap = LineupSnapshot.from_dict(raw_snap)
        else:
            snap = LineupSnapshot(profile_name=profile_name, captured_at="", lineup_name=world_name)
        snap.profile_name = profile_name or snap.profile_name
        snap.lineup_name = world_name

        raw_overrides = data.get("overrides", {})
        clean_overrides: Dict[str, Dict[str, Any]] = {}
        if isinstance(raw_overrides, dict):
            for section, sec_val in raw_overrides.items():
                if isinstance(sec_val, dict):
                    clean_overrides[str(section)] = copy.deepcopy(sec_val)

        return cls(
            profile_name=profile_name,
            save_name=save_name,
            world_name=world_name,
            current_level=max(1, int(data.get("current_level", 1))),
            max_level=max(0, int(data.get("max_level", 149))),
            snapshot=snap,
            normal_feed_use_boss_cells=bool(data.get("normal_feed_use_boss_cells", True)),
            cell_swaps=[
                CellSwapTask.from_dict(item)
                for item in data.get("cell_swaps", [])
                if isinstance(item, dict)
            ],
            card_swap_enabled=bool(data.get("card_swap_enabled", False)),
            card_swap_click_last_selection=bool(data.get("card_swap_click_last_selection", True)),
            card_swap_rules=[
                CardSwapRule.from_dict(item)
                for item in data.get("card_swap_rules", [])
                if isinstance(item, dict)
            ],
            overrides=clean_overrides,
            updated_at=str(data.get("updated_at", "")),
            patches_captured_at=str(data.get("patches_captured_at", "")),
        )


def get_project_root() -> Path:
    """返回项目根目录路径。"""
    return Path(__file__).resolve().parent.parent


def get_profile_dir(profile_name: str, scope: str = "endless", root: Optional[Path] = None) -> Path:
    """返回指定设备 Profile 在对应模式（endless=无尽 / main_world=主世界）下的独立目录并自动创建。"""
    base = root or get_project_root()
    clean_scope = (scope or "endless").strip()
    profile_dir = base / "profiles" / profile_name / clean_scope
    profile_dir.mkdir(parents=True, exist_ok=True)
    return profile_dir


def load_app_config(config_path: Path) -> Dict[str, Any]:
    """加载全局 YAML 配置文件；若不存在则给出明确提示。"""
    if not config_path.exists():
        raise FileNotFoundError(
            f"未找到配置文件: {config_path}。请先复制 config.example.yaml 为 config.yaml 并按需修改。"
        )
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    logger.info("已加载全局配置: %s", config_path)
    return data


def save_app_config(app_cfg: Dict[str, Any], config_path: Path) -> Path:
    """将全局配置字典持久化回 config.yaml（供可视化界面修改 ADB / 飞书 / 默认设备配置使用）。"""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(app_cfg, f, allow_unicode=True, sort_keys=False)
    logger.info("全局配置已保存至: %s", config_path)
    return config_path


def list_endless_profiles(root: Optional[Path] = None) -> List[str]:
    """列出本地已存在的全部设备 Profile 名称列表（按名称排序）。"""
    base = (root or get_project_root()) / "profiles"
    if not base.is_dir():
        return []
    names = [p.name for p in sorted(base.iterdir()) if p.is_dir()]
    return names


def load_device_profile(
    profile_name: str,
    scope: str = "endless",
    root: Optional[Path] = None,
) -> DeviceProfile:
    """加载指定设备在对应模式（endless / main_world）下的独立校准 Profile。"""
    profile_file = get_profile_dir(profile_name, scope=scope, root=root) / "profile.yaml"
    if not profile_file.exists():
        mode_cn = "主世界刷盆栽" if scope == "main_world" else "无尽挑战"
        hint_bat = "5_主线刷盆栽校准与编阵.bat（选 1）" if scope == "main_world" else "2_首次校准_网格与卡槽.bat"
        raise FileNotFoundError(
            f"未找到【{mode_cn}】专用设备校准文件: {profile_file}。请先运行 {hint_bat} 完成该模式的独立校准。"
        )
    with profile_file.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    profile = DeviceProfile.from_dict(data)
    logger.info(
        "已加载 [%s] 设备 Profile=%s (校准分辨率=%dx%d)",
        scope,
        profile.name,
        profile.screen_width,
        profile.screen_height,
    )
    return profile


def save_device_profile(
    profile: DeviceProfile,
    scope: str = "endless",
    root: Optional[Path] = None,
) -> Path:
    """保存设备校准 Profile 到 profiles/<name>/<scope>/profile.yaml。"""
    profile_dir = get_profile_dir(profile.name, scope=scope, root=root)
    profile_file = profile_dir / "profile.yaml"
    with profile_file.open("w", encoding="utf-8") as f:
        yaml.safe_dump(profile.to_dict(), f, allow_unicode=True, sort_keys=False)
    logger.info("[%s] 设备 Profile 已保存至: %s", scope, profile_file)
    return profile_file


def sanitize_lineup_name(name: str, default: str = "默认世界") -> str:
    """将用户输入的世界/阵容名称清洗为安全的跨平台目录名（过滤 Windows 非法文件名字符）。"""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (name or "").strip())
    cleaned = cleaned.strip(". ")
    return cleaned or default


def get_lineups_root(
    profile_name: str,
    scope: str = "endless",
    root: Optional[Path] = None,
) -> Path:
    """返回指定设备 Profile 存放多套世界阵容的根目录（profiles/<name>/<scope>/lineups/）。"""
    lineups_dir = get_profile_dir(profile_name, scope=scope, root=root) / "lineups"
    lineups_dir.mkdir(parents=True, exist_ok=True)
    return lineups_dir


def get_lineup_dir(
    profile_name: str,
    lineup_name: str,
    scope: str = "endless",
    root: Optional[Path] = None,
) -> Path:
    """返回单个无尽世界/阵容的独立目录（profiles/<name>/<scope>/lineups/<世界名>/）。"""
    safe_name = sanitize_lineup_name(lineup_name)
    target = get_lineups_root(profile_name, scope=scope, root=root) / safe_name
    target.mkdir(parents=True, exist_ok=True)
    return target


def get_last_lineup_name(
    profile_name: str,
    scope: str = "endless",
    root: Optional[Path] = None,
) -> str:
    """读取上次使用的无尽世界/阵容名称，未记录时返回空字符串。"""
    marker = get_profile_dir(profile_name, scope=scope, root=root) / ".last_lineup.txt"
    if not marker.is_file():
        return ""
    try:
        return marker.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def save_last_lineup_name(
    profile_name: str,
    lineup_name: str,
    scope: str = "endless",
    root: Optional[Path] = None,
) -> None:
    """持久化记住最近一次选用的无尽世界/阵容名称，方便下次一键回车复用。"""
    safe_name = sanitize_lineup_name(lineup_name)
    marker = get_profile_dir(profile_name, scope=scope, root=root) / ".last_lineup.txt"
    try:
        marker.write_text(safe_name, encoding="utf-8")
    except OSError as exc:
        logger.warning("保存最近使用阵容标记失败: %s", exc)


def migrate_legacy_lineup_if_needed(
    profile_name: str,
    scope: str = "endless",
    root: Optional[Path] = None,
) -> Optional[str]:
    """将早期单份存放在根目录的旧版阵容快照无损复制迁移到 lineups/默认世界/ 目录。"""
    profile_dir = get_profile_dir(profile_name, scope=scope, root=root)
    legacy_snapshot = profile_dir / "lineup_snapshot.json"
    if not legacy_snapshot.is_file():
        return None

    lineups_root = get_lineups_root(profile_name, scope=scope, root=root)
    # 只要 lineups/ 下已有任何世界阵容，不再重复迁移
    if any((d / "lineup_snapshot.json").is_file() for d in lineups_root.iterdir() if d.is_dir()):
        return None

    target_name = "默认世界"
    target_dir = get_lineup_dir(profile_name, target_name, scope=scope, root=root)
    try:
        with legacy_snapshot.open("r", encoding="utf-8") as f:
            data = json.load(f)
        snap = LineupSnapshot.from_dict(data)
        snap.lineup_name = target_name
        with (target_dir / "lineup_snapshot.json").open("w", encoding="utf-8") as f:
            json.dump(snap.to_dict(), f, ensure_ascii=False, indent=2)

        legacy_patches = profile_dir / "lineup_patches"
        if legacy_patches.is_dir():
            shutil.copytree(legacy_patches, target_dir / "lineup_patches", dirs_exist_ok=True)
        save_last_lineup_name(profile_name, target_name, scope=scope, root=root)
        logger.info("已将旧版单份阵型快照无损迁移至多世界目录: %s", target_dir)
        return target_name
    except Exception as exc:
        logger.warning("迁移旧版阵型快照失败（不影响新建世界阵容）: %s", exc)
        return None


def list_saved_lineups(
    profile_name: str,
    scope: str = "endless",
    root: Optional[Path] = None,
) -> List[Tuple[str, LineupSnapshot]]:
    """列出指定设备 Profile 下全部已保存的世界阵容（上次使用的排在最前，其余按捕获时间倒序）。"""
    migrate_legacy_lineup_if_needed(profile_name, scope=scope, root=root)
    lineups_root = get_lineups_root(profile_name, scope=scope, root=root)
    last_used = get_last_lineup_name(profile_name, scope=scope, root=root)

    items: List[Tuple[str, LineupSnapshot]] = []
    for sub in sorted(lineups_root.iterdir()):
        if not sub.is_dir():
            continue
        snap_file = sub / "lineup_snapshot.json"
        if not snap_file.is_file():
            continue
        try:
            with snap_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
            snap = LineupSnapshot.from_dict(data)
            snap.lineup_name = sub.name
            items.append((sub.name, snap))
        except Exception as exc:
            logger.warning("跳过损坏的阵容快照 %s: %s", snap_file, exc)

    # 上次使用的阵容置顶，其余按最新捕获时间倒序排列
    pinned = [it for it in items if it[0] == last_used]
    others = sorted([it for it in items if it[0] != last_used], key=lambda pair: pair[1].captured_at, reverse=True)
    return pinned + others


def load_lineup_snapshot(
    profile_name: str,
    scope: str = "endless",
    root: Optional[Path] = None,
    lineup_name: str = "",
) -> Optional[LineupSnapshot]:
    """加载指定世界阵容快照；若 lineup_name 为空则尝试读取上次使用的世界或旧版根目录快照。"""
    migrate_legacy_lineup_if_needed(profile_name, scope=scope, root=root)
    target_name = sanitize_lineup_name(lineup_name, default="") if lineup_name else get_last_lineup_name(
        profile_name, scope=scope, root=root
    )
    if target_name:
        # 只读查找，不在检查不存在的世界时提前建空目录
        snapshot_file = get_lineups_root(profile_name, scope=scope, root=root) / target_name / "lineup_snapshot.json"
        if snapshot_file.exists():
            with snapshot_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
            snapshot = LineupSnapshot.from_dict(data)
            snapshot.lineup_name = target_name
            logger.info(
                "已加载 [%s/%s] 阵型快照: %s (监控格子数=%d)",
                scope,
                target_name,
                snapshot_file,
                len(snapshot.cells),
            )
            return snapshot
        return None

    # 兜底：若未指定且无 .last_lineup.txt，兼容读取旧版根目录快照
    legacy_file = get_profile_dir(profile_name, scope=scope, root=root) / "lineup_snapshot.json"
    if not legacy_file.exists():
        return None
    with legacy_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    snapshot = LineupSnapshot.from_dict(data)
    logger.info("已加载 [%s] 阵型快照: %s (监控格子数=%d)", scope, legacy_file, len(snapshot.cells))
    return snapshot


def save_lineup_snapshot(
    snapshot: LineupSnapshot,
    scope: str = "endless",
    root: Optional[Path] = None,
    lineup_name: str = "",
) -> Path:
    """保存指定世界阵容快照到 profiles/<name>/<scope>/lineups/<世界名>/lineup_snapshot.json。"""
    safe_name = sanitize_lineup_name(lineup_name or snapshot.lineup_name)
    snapshot.lineup_name = safe_name
    target_dir = get_lineup_dir(snapshot.profile_name, safe_name, scope=scope, root=root)
    snapshot_file = target_dir / "lineup_snapshot.json"
    with snapshot_file.open("w", encoding="utf-8") as f:
        json.dump(snapshot.to_dict(), f, ensure_ascii=False, indent=2)
    save_last_lineup_name(snapshot.profile_name, safe_name, scope=scope, root=root)
    logger.info("[%s/%s] 阵型快照已保存至: %s", scope, safe_name, snapshot_file)
    return snapshot_file


# ==============================================================================
# 无尽模式三层结构存储（设备 -> 多存档 -> 多世界），以及全世界共享底图与卡片图库
# ==============================================================================

# 常见 PVZ2 中文版无尽世界预设名称，供新建世界时快捷挑选
PRESET_ENDLESS_WORLDS: List[str] = [
    "神秘埃及",
    "海盗港湾",
    "狂野西部",
    "功夫世界",
    "未来世界",
    "黑暗时代",
    "巨浪沙滩",
    "冰河世界",
    "天空之城",
    "失落之城",
    "摇滚年代",
    "恐龙危机",
    "摩登世界",
    "蒸汽时代",
    "复兴时代",
    "平安时代",
]


def get_world_maps_dir(profile_name: str, root: Optional[Path] = None) -> Path:
    """返回设备共享世界底图目录（profiles/<设备>/endless/world_maps/；每个世界仅需存一张底图，所有存档共用）。"""
    maps_dir = get_profile_dir(profile_name, scope="endless", root=root) / "world_maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    return maps_dir


def get_world_map_path(profile_name: str, world_name: str, root: Optional[Path] = None) -> Path:
    """返回指定无尽世界的共享底图路径（所有存档复用同一张地图画面）。"""
    safe_world = sanitize_lineup_name(world_name, default="默认世界")
    return get_world_maps_dir(profile_name, root=root) / f"{safe_world}.png"


def get_shared_default_map_path(profile_name: str, root: Optional[Path] = None) -> Path:
    """返回设备级通用兜底底图路径（新世界未单独截图时直接复用该图指定位置）。"""
    return get_world_maps_dir(profile_name, root=root) / "_shared_default.png"


def resolve_world_map_path(
    profile_name: str,
    world_name: str,
    root: Optional[Path] = None,
) -> Tuple[Optional[Path], str]:
    """按复用优先级解析可用于界面编阵的底图路径，返回 (文件路径或None, 来源中文说明)。"""
    # 优先级 1：该世界专属共享底图（所有存档共用，每个世界只需截一次）
    specific = get_world_map_path(profile_name, world_name, root=root)
    if specific.is_file():
        return specific, f"本世界共享底图 ({specific.name})"

    # 优先级 2：设备通用复用底图（网格与卡槽位置一致，可直接在其上指定位置）
    shared_default = get_shared_default_map_path(profile_name, root=root)
    if shared_default.is_file():
        return shared_default, "通用复用底图（网格/卡槽位置一致，可直接指定位置）"

    # 优先级 3：复用其他任意已有世界底图
    maps_dir = get_world_maps_dir(profile_name, root=root)
    for png in sorted(maps_dir.glob("*.png")):
        if png.is_file():
            return png, f"复用底图 ({png.stem}，位置一致免重截)"

    # 优先级 4：兼容已有旧版校准预览图
    calib_preview = get_profile_dir(profile_name, scope="endless", root=root) / "calibration_preview.png"
    if calib_preview.is_file():
        return calib_preview, "复用校准预览图（网格位置一致）"

    return None, "尚未截图（已显示按校准坐标生成的 5×9 标准位置示意图，可直接指定位置）"


def get_card_bank_dir(profile_name: str, root: Optional[Path] = None) -> Path:
    """返回设备共享选卡植物模板库目录（profiles/<设备>/endless/card_bank/；所有存档与世界共用）。"""
    bank_dir = get_profile_dir(profile_name, scope="endless", root=root) / "card_bank"
    bank_dir.mkdir(parents=True, exist_ok=True)
    return bank_dir


def list_card_bank(profile_name: str, root: Optional[Path] = None) -> List[str]:
    """列出共享卡片图库中所有已截取的植物卡名称。"""
    bank_dir = get_card_bank_dir(profile_name, root=root)
    return [p.stem for p in sorted(bank_dir.glob("*.png")) if p.is_file()]


def get_saves_root(profile_name: str, root: Optional[Path] = None) -> Path:
    """返回无尽多存档根目录（profiles/<设备>/endless/saves/）。"""
    saves_dir = get_profile_dir(profile_name, scope="endless", root=root) / "saves"
    saves_dir.mkdir(parents=True, exist_ok=True)
    return saves_dir


def get_save_dir(profile_name: str, save_name: str, root: Optional[Path] = None) -> Path:
    """返回指定存档的目录（profiles/<设备>/endless/saves/<存档名>/）。"""
    safe_save = sanitize_lineup_name(save_name, default="默认存档")
    target = get_saves_root(profile_name, root=root) / safe_save
    (target / "worlds").mkdir(parents=True, exist_ok=True)
    return target


def get_world_dir(
    profile_name: str,
    save_name: str,
    world_name: str,
    root: Optional[Path] = None,
    create: bool = True,
) -> Path:
    """返回指定「存档 × 世界」独立目录（profiles/<设备>/endless/saves/<存档名>/worlds/<世界名>/）。"""
    safe_save = sanitize_lineup_name(save_name, default="默认存档")
    safe_world = sanitize_lineup_name(world_name, default="默认世界")
    target = get_saves_root(profile_name, root=root) / safe_save / "worlds" / safe_world
    if create:
        target.mkdir(parents=True, exist_ok=True)
    return target


def get_world_patches_dir(
    profile_name: str,
    save_name: str,
    world_name: str,
    root: Optional[Path] = None,
) -> Path:
    """返回指定「存档 × 世界」视觉基准小图目录（patches/）。"""
    pdir = get_world_dir(profile_name, save_name, world_name, root=root, create=True) / "patches"
    pdir.mkdir(parents=True, exist_ok=True)
    return pdir


def get_last_endless_selection(profile_name: str, root: Optional[Path] = None) -> Tuple[str, str]:
    """读取上次选中的 (存档名, 世界名)；未记录时返回 ('', '')。"""
    marker = get_profile_dir(profile_name, scope="endless", root=root) / ".last_selection.json"
    if not marker.is_file():
        return "", ""
    try:
        with marker.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return str(data.get("save_name", "")).strip(), str(data.get("world_name", "")).strip()
    except Exception:
        return "", ""


def save_last_endless_selection(
    profile_name: str,
    save_name: str,
    world_name: str,
    root: Optional[Path] = None,
) -> None:
    """持久化记住最近使用的无尽存档与世界名称，下次启动可视化界面自动定位。"""
    marker = get_profile_dir(profile_name, scope="endless", root=root) / ".last_selection.json"
    try:
        with marker.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "save_name": sanitize_lineup_name(save_name, default="默认存档"),
                    "world_name": sanitize_lineup_name(world_name, default="默认世界"),
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
    except OSError as exc:
        logger.warning("保存上次无尽存档/世界记忆失败: %s", exc)


def migrate_legacy_lineups_to_saves(
    profile_name: str,
    root: Optional[Path] = None,
    base_app_cfg: Optional[Dict[str, Any]] = None,
) -> int:
    """将旧版 lineups/<世界名>/ 阵型数据无损迁移至三层结构 saves/默认存档/worlds/<世界名>/。

    仅在 saves/ 目录尚无任何存档时触发一次，原旧目录保持不动，保证零数据丢失。
    返回成功迁移的世界数量。
    """
    saves_root = get_saves_root(profile_name, root=root)
    existing_saves = [d for d in saves_root.iterdir() if d.is_dir()]
    if existing_saves:
        return 0

    legacy_list = list_saved_lineups(profile_name, scope="endless", root=root)
    if not legacy_list:
        return 0

    default_save = "默认存档"
    migrated_count = 0
    default_start_level = int((base_app_cfg or {}).get("bot", {}).get("start_level", 1))
    default_max_level = int((base_app_cfg or {}).get("bot", {}).get("max_level", 149))

    for world_name, snap in legacy_list:
        world_dir = get_world_dir(profile_name, default_save, world_name, root=root, create=True)
        patches_dst = world_dir / "patches"
        legacy_dir = get_lineups_root(profile_name, scope="endless", root=root) / world_name
        legacy_patches = legacy_dir / "lineup_patches"
        if legacy_patches.is_dir():
            shutil.copytree(legacy_patches, patches_dst, dirs_exist_ok=True)

        snap.profile_name = profile_name
        snap.lineup_name = world_name
        world_cfg = EndlessWorldConfig(
            profile_name=profile_name,
            save_name=default_save,
            world_name=world_name,
            current_level=max(1, default_start_level),
            max_level=max(0, default_max_level),
            snapshot=snap,
            normal_feed_use_boss_cells=True,
            updated_at=snap.captured_at or datetime.now().isoformat(timespec="seconds"),
            patches_captured_at=snap.captured_at if legacy_patches.is_dir() else "",
        )
        save_world_config(world_cfg, root=root, update_last_selection=False)
        migrated_count += 1

    if migrated_count > 0:
        last_legacy = get_last_lineup_name(profile_name, scope="endless", root=root) or legacy_list[0][0]
        save_last_endless_selection(profile_name, default_save, last_legacy, root=root)
        logger.info("已将旧版 %d 套无尽世界阵容无损迁移至三层结构 saves/%s/worlds/", migrated_count, default_save)
    return migrated_count


def list_saves(
    profile_name: str,
    root: Optional[Path] = None,
    base_app_cfg: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """列出指定设备 Profile 下的全部无尽存档名称（自动执行旧版无损迁移）。"""
    migrate_legacy_lineups_to_saves(profile_name, root=root, base_app_cfg=base_app_cfg)
    saves_root = get_saves_root(profile_name, root=root)
    return [d.name for d in sorted(saves_root.iterdir()) if d.is_dir()]


def create_save(profile_name: str, save_name: str, root: Optional[Path] = None) -> str:
    """新建指定名称的无尽存档目录，返回规范化后的存档名。"""
    safe_name = sanitize_lineup_name(save_name, default="默认存档")
    get_save_dir(profile_name, safe_name, root=root)
    logger.info("已创建无尽存档: %s/%s", profile_name, safe_name)
    return safe_name


def rename_save(profile_name: str, old_name: str, new_name: str, root: Optional[Path] = None) -> str:
    """重命名无尽存档并同步更新内部全部 world_config.json 的 save_name 字段。"""
    safe_old = sanitize_lineup_name(old_name, default="")
    safe_new = sanitize_lineup_name(new_name, default="")
    if not safe_old or not safe_new:
        raise ValueError("存档名称不能为空。")
    if safe_old == safe_new:
        return safe_new

    saves_root = get_saves_root(profile_name, root=root)
    src = saves_root / safe_old
    dst = saves_root / safe_new
    if not src.is_dir():
        raise FileNotFoundError(f"未找到原存档: {safe_old}")
    if dst.exists():
        raise FileExistsError(f"目标存档名【{safe_new}】已存在，请换一个名称。")

    src.rename(dst)
    # 同步刷新新存档下所有世界配置文件中的 save_name
    for _, wcfg in list_worlds(profile_name, safe_new, root=root):
        wcfg.save_name = safe_new
        save_world_config(wcfg, root=root, update_last_selection=False)

    last_save, last_world = get_last_endless_selection(profile_name, root=root)
    if last_save == safe_old:
        save_last_endless_selection(profile_name, safe_new, last_world, root=root)
    logger.info("已重命名无尽存档: %s -> %s", safe_old, safe_new)
    return safe_new


def duplicate_save(profile_name: str, src_name: str, dst_name: str, root: Optional[Path] = None) -> str:
    """复制整个无尽存档（含旗下所有世界阵型与参数配置）为新存档。"""
    safe_src = sanitize_lineup_name(src_name, default="")
    safe_dst = sanitize_lineup_name(dst_name, default="")
    if not safe_src or not safe_dst:
        raise ValueError("存档名称不能为空。")
    saves_root = get_saves_root(profile_name, root=root)
    src = saves_root / safe_src
    dst = saves_root / safe_dst
    if not src.is_dir():
        raise FileNotFoundError(f"未找到源存档: {safe_src}")
    if dst.exists():
        raise FileExistsError(f"目标存档【{safe_dst}】已存在，请换一个名称。")

    shutil.copytree(src, dst)
    for _, wcfg in list_worlds(profile_name, safe_dst, root=root):
        wcfg.save_name = safe_dst
        save_world_config(wcfg, root=root, update_last_selection=False)
    logger.info("已复制无尽存档: %s -> %s", safe_src, safe_dst)
    return safe_dst


def delete_save(profile_name: str, save_name: str, root: Optional[Path] = None) -> None:
    """删除指定无尽存档目录（调用前须由界面执行二次确认）。"""
    safe_name = sanitize_lineup_name(save_name, default="")
    target = get_saves_root(profile_name, root=root) / safe_name
    if target.is_dir():
        shutil.rmtree(target)
        logger.info("已删除无尽存档: %s/%s", profile_name, safe_name)


def list_worlds(
    profile_name: str,
    save_name: str,
    root: Optional[Path] = None,
) -> List[Tuple[str, EndlessWorldConfig]]:
    """列出指定存档下的全部无尽世界配置列表 [(world_name, EndlessWorldConfig), ...]。"""
    worlds_root = get_save_dir(profile_name, save_name, root=root) / "worlds"
    if not worlds_root.is_dir():
        return []

    result: List[Tuple[str, EndlessWorldConfig]] = []
    for sub in sorted(worlds_root.iterdir()):
        if not sub.is_dir():
            continue
        cfg_file = sub / "world_config.json"
        if not cfg_file.is_file():
            continue
        try:
            with cfg_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
            wcfg = EndlessWorldConfig.from_dict(data)
            wcfg.profile_name = profile_name
            wcfg.save_name = sanitize_lineup_name(save_name, default="默认存档")
            wcfg.world_name = sub.name
            wcfg.snapshot.lineup_name = sub.name
            result.append((sub.name, wcfg))
        except Exception as exc:
            logger.warning("跳过损坏的世界配置 %s: %s", cfg_file, exc)
    return result


def load_world_config(
    profile_name: str,
    save_name: str,
    world_name: str,
    root: Optional[Path] = None,
) -> Optional[EndlessWorldConfig]:
    """加载指定「存档 × 世界」的完整无尽配置，不存在返回 None。"""
    world_dir = get_world_dir(profile_name, save_name, world_name, root=root, create=False)
    cfg_file = world_dir / "world_config.json"
    if not cfg_file.is_file():
        return None
    with cfg_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    wcfg = EndlessWorldConfig.from_dict(data)
    wcfg.profile_name = profile_name
    wcfg.save_name = sanitize_lineup_name(save_name, default="默认存档")
    wcfg.world_name = world_dir.name
    wcfg.snapshot.lineup_name = world_dir.name
    return wcfg


def save_world_config(
    world_cfg: EndlessWorldConfig,
    root: Optional[Path] = None,
    update_last_selection: bool = True,
) -> Path:
    """线程安全地原子持久化指定「存档 × 世界」的完整配置到 world_config.json。"""
    with _WORLD_SAVE_LOCK:
        # 步骤 1：标准化存档名、世界名与快照元信息，并写入最新修改时间戳
        safe_save = sanitize_lineup_name(world_cfg.save_name, default="默认存档")
        safe_world = sanitize_lineup_name(world_cfg.world_name, default="默认世界")
        world_cfg.save_name = safe_save
        world_cfg.world_name = safe_world
        world_cfg.snapshot.profile_name = world_cfg.profile_name
        world_cfg.snapshot.lineup_name = safe_world
        world_cfg.updated_at = datetime.now().isoformat(timespec="seconds")

        # 步骤 2：先完整写入同目录临时文件再原子替换，杜绝并发写入或直接关黑框中断导致 JSON 半截损坏
        world_dir = get_world_dir(world_cfg.profile_name, safe_save, safe_world, root=root, create=True)
        cfg_file = world_dir / "world_config.json"
        tmp_file = world_dir / f"world_config.{os.getpid()}.{threading.get_ident()}.tmp"
        payload = world_cfg.to_dict()
        try:
            with tmp_file.open("w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_file, cfg_file)
        finally:
            if tmp_file.exists():
                try:
                    tmp_file.unlink()
                except OSError:
                    pass

        # 步骤 3：同步记住当前选中的存档与世界，供下次启动自动定位
        if update_last_selection:
            save_last_endless_selection(world_cfg.profile_name, safe_save, safe_world, root=root)
        logger.info(
            "已保存无尽世界配置: [%s / %s] (换植物=%d条, 选卡换卡=%d条) -> %s",
            safe_save,
            safe_world,
            len(world_cfg.cell_swaps),
            len(world_cfg.card_swap_rules),
            cfg_file,
        )
        return cfg_file


def create_default_world_config(
    profile_name: str,
    save_name: str,
    world_name: str,
    base_app_cfg: Optional[Dict[str, Any]] = None,
) -> EndlessWorldConfig:
    """创建一套新的空白世界配置（继承全局默认关数上限，可立即在复用底图上编阵与调参）。"""
    safe_save = sanitize_lineup_name(save_name, default="默认存档")
    safe_world = sanitize_lineup_name(world_name, default="默认世界")
    max_lvl = int((base_app_cfg or {}).get("bot", {}).get("max_level", 149))
    now_iso = datetime.now().isoformat(timespec="seconds")
    snap = LineupSnapshot(
        profile_name=profile_name,
        captured_at="",
        lineup_name=safe_world,
    )
    return EndlessWorldConfig(
        profile_name=profile_name,
        save_name=safe_save,
        world_name=safe_world,
        current_level=1,
        max_level=max(0, max_lvl),
        snapshot=snap,
        normal_feed_use_boss_cells=True,
        updated_at=now_iso,
        patches_captured_at="",
    )


def rename_world(
    profile_name: str,
    save_name: str,
    old_world: str,
    new_world: str,
    root: Optional[Path] = None,
) -> str:
    """重命名同一存档下的指定世界目录并更新配置中的 world_name。"""
    safe_old = sanitize_lineup_name(old_world, default="")
    safe_new = sanitize_lineup_name(new_world, default="")
    if not safe_old or not safe_new:
        raise ValueError("世界名称不能为空。")
    if safe_old == safe_new:
        return safe_new

    worlds_root = get_save_dir(profile_name, save_name, root=root) / "worlds"
    src = worlds_root / safe_old
    dst = worlds_root / safe_new
    if not src.is_dir():
        raise FileNotFoundError(f"未找到原世界: {safe_old}")
    if dst.exists():
        raise FileExistsError(f"世界【{safe_new}】已存在，请换一个名称。")

    src.rename(dst)
    wcfg = load_world_config(profile_name, save_name, safe_new, root=root)
    if wcfg is not None:
        wcfg.world_name = safe_new
        wcfg.snapshot.lineup_name = safe_new
        save_world_config(wcfg, root=root, update_last_selection=False)

    last_save, last_world = get_last_endless_selection(profile_name, root=root)
    if last_save == sanitize_lineup_name(save_name, default="默认存档") and last_world == safe_old:
        save_last_endless_selection(profile_name, save_name, safe_new, root=root)
    logger.info("已重命名无尽世界: [%s] %s -> %s", save_name, safe_old, safe_new)
    return safe_new


def duplicate_world(
    profile_name: str,
    save_name: str,
    src_world: str,
    dst_world: str,
    root: Optional[Path] = None,
    dst_save: Optional[str] = None,
) -> str:
    """复制指定世界配置（支持同存档或跨存档复制到目标世界）。"""
    target_save = dst_save or save_name
    safe_src = sanitize_lineup_name(src_world, default="")
    safe_dst = sanitize_lineup_name(dst_world, default="")
    if not safe_src or not safe_dst:
        raise ValueError("世界名称不能为空。")
    src = get_world_dir(profile_name, save_name, safe_src, root=root, create=False)
    dst = get_world_dir(profile_name, target_save, safe_dst, root=root, create=False)
    if not src.is_dir():
        raise FileNotFoundError(f"未找到源世界: {safe_src}")
    if dst.exists():
        raise FileExistsError(f"目标世界【{safe_dst}】已存在，请换一个名称。")

    shutil.copytree(src, dst)
    wcfg = load_world_config(profile_name, target_save, safe_dst, root=root)
    if wcfg is not None:
        wcfg.save_name = sanitize_lineup_name(target_save, default="默认存档")
        wcfg.world_name = safe_dst
        wcfg.snapshot.lineup_name = safe_dst
        save_world_config(wcfg, root=root, update_last_selection=False)
    logger.info("已复制无尽世界: [%s/%s] -> [%s/%s]", save_name, safe_src, target_save, safe_dst)
    return safe_dst


def delete_world(
    profile_name: str,
    save_name: str,
    world_name: str,
    root: Optional[Path] = None,
) -> None:
    """删除指定存档下的某个世界配置目录（保留共享底图，调用前须由界面二次确认）。"""
    target = get_world_dir(profile_name, save_name, world_name, root=root, create=False)
    if target.is_dir():
        shutil.rmtree(target)
        logger.info("已删除无尽世界配置: [%s / %s]", save_name, world_name)


def merge_world_app_config(
    base_app_cfg: Dict[str, Any],
    world_cfg: EndlessWorldConfig,
) -> Dict[str, Any]:
    """将全局 config.yaml 与指定「存档 × 世界」专属覆盖参数合并为运行期生效配置字典。"""
    merged = copy.deepcopy(base_app_cfg or {})
    for section, sec_overrides in (world_cfg.overrides or {}).items():
        if isinstance(sec_overrides, dict):
            base_sec = merged.setdefault(section, {})
            if isinstance(base_sec, dict):
                base_sec.update(copy.deepcopy(sec_overrides))

    # 同步当前世界关数、目标关数与普通关喂豆格复用标志
    merged.setdefault("bot", {})["start_level"] = max(1, int(world_cfg.current_level))
    merged.setdefault("bot", {})["max_level"] = max(0, int(world_cfg.max_level))
    merged.setdefault("normal_feed", {})["use_boss_feed_cells"] = bool(world_cfg.normal_feed_use_boss_cells)
    return merged
