"""主线指定困难关循环刷「本周盆栽」（默认上限 15，支持自定义上限与目标达成数）自动化脚本核心模块（脚本 2）。

核心能力：
1. 指定世界大地图上的某一主线关卡，自动切【困难模式】进入，重复挑战；
2. 同一套 5x9 有序种植队列自动适配两种主线关：
   - 开局给阳光直接布阵关（出现“开始战斗”按钮）：一次性铺满阵容再开打；
   - 普通主线关（直接进战斗）：自动收阳光 + 按顺序等卡槽就绪逐棵种植（支持消耗卡循环放）；
3. 过关成功结算页通过本地 OCR 实时识别「本周盆栽：当前/上限」，达到用户设定的目标数量（默认 15/15）精准停机并发飞书纯文本通知；
4. 闯关失败界面视为正常流程，自动点击重新开始继续刷；
5. 极简防卡死：10 分钟内检测到任一预期流转画面即继续，超过 10 分钟未检测到则保存现场截图并发飞书告警。
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.adb_client import AdbClient, AdbError
from src.config import DeviceProfile, Point, get_profile_dir, get_project_root
from src.feishu import FeishuNotifier
from src.ui_helpers import (
    edit_zen_planting_plan_chinese,
    select_point_chinese,
    select_roi_chinese,
)
from src.vision import (
    TemplateMatcher,
    crop_rect,
    find_ready_plant_food_rect,
    find_sun_points,
    imwrite_unicode,
    is_ocr_available,
    is_seed_slot_ready,
    read_weekly_pot_progress,
    verify_white_text_exact_match,
)

logger = logging.getLogger(__name__)

# 主世界刷盆栽专用界面模板清单（独立保存在 profiles/<配置名>/main_world/templates/，绝不与无尽混用）
ZEN_FARM_TEMPLATES: List[Tuple[str, str]] = [
    ("btn_main_continue", "过关成功画面底部的紫色【继续】按钮（必填）"),
    ("world_map_marker", "世界大地图上的固定标志（如左上角世界标题或返回图标，用于识别回到大地图，必填）"),
    ("btn_main_mode_hard", "关卡弹窗里未选中状态的【困难】切换按钮（若默认已是困难可不截）"),
    ("btn_main_enter_level", "关卡弹窗里的【开始游戏/挑战】进入按钮（必填）"),
    ("select_cards_banner", "选卡界面独有标志【选择你的植物】标题或左下角绿色【清空卡牌】（必填，防止与布阵混淆）"),
    ("btn_lets_rock", "选卡界面右下角紫色【开始战斗 / 一起摇滚吧】按钮（必填）"),
    ("btn_last_selection", "选卡界面【上次选择】按钮（若游戏已自动记住上次 8 张卡可不截）"),
    ("btn_start_battle", "真正进入 5×9 草坪布阵界面后的右上角【开始战斗】按钮（开局给阳光布阵关必填）"),
    ("btn_pause", "战斗界面右上角【暂停】按钮（必填）"),
    ("btn_speed_off", "战斗界面【未开启二倍速】按钮（可选，自动加速）"),
    ("btn_defeat_retry", "闯关失败界面里的【重新开始/再试一次】按钮（推荐，失败按正常重开）"),
    ("btn_defeat_back", "闯关失败界面里的【返回地图/继续】按钮（备用，无重开按钮时使用）"),
    ("defeat_banner", "闯关失败界面标志（辅助识别失败页）"),
    ("zen_pot_full", "（可选备用）整行【本周盆栽：满额】模板；已内置本地 OCR 直接识字并支持自定义上限/目标，无需提前截取！"),
]


class ZenState(str, Enum):
    """主线刷盆栽状态机枚举。"""

    WORLD_MAP = "WORLD_MAP"
    LEVEL_ENTER_DIALOG = "LEVEL_ENTER_DIALOG"
    SELECT_CARDS = "SELECT_CARDS"
    PREPARE_LAWN = "PREPARE_LAWN"
    IN_BATTLE = "IN_BATTLE"
    MAIN_STAGE_CLEAR = "MAIN_STAGE_CLEAR"
    DEFEAT = "DEFEAT"
    UNKNOWN = "UNKNOWN"


@dataclass
class PlantStep:
    """单条按顺序执行的种植动作。"""

    # 目标行号（0~4）
    row: int
    # 目标列号（0~8）
    col: int
    # 对应卡槽编号（1~N）
    slot_index: int
    # 是否为可重复释放的消耗卡（如窝瓜、三叶草等，主队列铺完后冷却好继续放）
    repeat: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 JSON 字典。"""
        return {
            "row": int(self.row),
            "col": int(self.col),
            "slot_index": int(self.slot_index),
            "repeat": bool(self.repeat),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlantStep":
        """从 JSON 字典还原种植动作。"""
        return cls(
            row=int(data["row"]),
            col=int(data["col"]),
            slot_index=int(data["slot_index"]),
            repeat=bool(data.get("repeat", False)),
        )


@dataclass
class ZenFarmPlan:
    """指定主线困难关循环刷盆栽的完整方案配置。"""

    # 所属设备 Profile 名称
    profile_name: str
    # 目标主线关卡备注名（如“未来世界-第2天”）
    level_name: str = "指定主线困难关"
    # 世界大地图上目标关卡图标的点击坐标
    level_entry_point: Optional[Point] = None
    # 关卡弹窗里【困难】按钮的兜底点击坐标（可选）
    mode_hard_point: Optional[Point] = None
    # 关卡弹窗里【开始游戏】按钮的兜底点击坐标（可选）
    enter_level_point: Optional[Point] = None
    # 选牌界面右下角【开始战斗/确认选卡】兜底点击坐标（可选）
    select_confirm_point: Optional[Point] = None
    # 过关成功页【继续】按钮的兜底点击坐标（可选）
    continue_point: Optional[Point] = None
    # 闯关失败页【重新开始】按钮的兜底点击坐标（可选）
    defeat_retry_point: Optional[Point] = None
    # 按种植先后顺序排列的 5x9 阵容动作队列
    plant_steps: List[PlantStep] = field(default_factory=list)
    # 战斗中可选自动喂能量豆的目标格坐标列表 (row, col)
    feed_cells: List[Tuple[int, int]] = field(default_factory=list)
    # 本周盆栽上限（分母，默认 15；可随时按游戏调整自由修改）
    pot_max_limit: int = 15
    # 要求达到多少个盆栽后自动停机（1~pot_max_limit，默认 15 即刷满上限）
    pot_target_count: int = 15

    def to_dict(self) -> Dict[str, Any]:
        """序列化为可写入 zen_farm_plan.json 的字典。"""
        max_lim = max(1, int(self.pot_max_limit))
        tgt = max(1, min(max_lim, int(self.pot_target_count)))
        return {
            "profile_name": self.profile_name,
            "level_name": self.level_name,
            "level_entry_point": self.level_entry_point.to_dict() if self.level_entry_point else None,
            "mode_hard_point": self.mode_hard_point.to_dict() if self.mode_hard_point else None,
            "enter_level_point": self.enter_level_point.to_dict() if self.enter_level_point else None,
            "select_confirm_point": self.select_confirm_point.to_dict() if self.select_confirm_point else None,
            "continue_point": self.continue_point.to_dict() if self.continue_point else None,
            "defeat_retry_point": self.defeat_retry_point.to_dict() if self.defeat_retry_point else None,
            "plant_steps": [s.to_dict() for s in self.plant_steps],
            "feed_cells": [[int(r), int(c)] for r, c in self.feed_cells],
            "pot_max_limit": max_lim,
            "pot_target_count": tgt,
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        default_max_limit: int = 15,
        default_target_count: int = 0,
    ) -> "ZenFarmPlan":
        """从 JSON 字典反序列化 ZenFarmPlan（兼容旧版不含盆栽上限/目标字段的配置，默认升级为 15/15）。"""
        def _pt(key: str) -> Optional[Point]:
            val = data.get(key)
            return Point.from_dict(val) if val else None

        raw_max = data.get("pot_max_limit", default_max_limit)
        try:
            max_lim = max(1, int(raw_max))
        except (TypeError, ValueError):
            max_lim = max(1, int(default_max_limit))

        fallback_tgt = max_lim if int(default_target_count) <= 0 else min(max_lim, int(default_target_count))
        raw_tgt = data.get("pot_target_count", fallback_tgt)
        try:
            tgt_val = int(raw_tgt)
            tgt = max_lim if tgt_val <= 0 else max(1, min(max_lim, tgt_val))
        except (TypeError, ValueError):
            tgt = fallback_tgt

        return cls(
            profile_name=str(data["profile_name"]),
            level_name=str(data.get("level_name", "指定主线困难关")),
            level_entry_point=_pt("level_entry_point"),
            mode_hard_point=_pt("mode_hard_point"),
            enter_level_point=_pt("enter_level_point"),
            select_confirm_point=_pt("select_confirm_point"),
            continue_point=_pt("continue_point"),
            defeat_retry_point=_pt("defeat_retry_point"),
            plant_steps=[PlantStep.from_dict(x) for x in data.get("plant_steps", [])],
            feed_cells=[(int(p[0]), int(p[1])) for p in data.get("feed_cells", [])],
            pot_max_limit=max_lim,
            pot_target_count=tgt,
        )


def prompt_zen_pot_goal(default_max: int = 15, default_target: int = 15) -> Tuple[int, int]:
    """交互式询问用户设置【本周盆栽上限】与【要求刷到多少个停机】，回车沿用当前值。"""
    cur_max = max(1, int(default_max))
    cur_tgt = cur_max if int(default_target) <= 0 else max(1, min(cur_max, int(default_target)))
    print(f"\n当前本周盆栽设置：上限 = {cur_max}，要求达到 = {cur_tgt}（刷到 {cur_tgt}/{cur_max} 自动停机）")

    # 步骤 1：询问本周盆栽上限（分母，如 15/20）
    while True:
        raw_max = input(f"请输入【本周盆栽上限】（正整数，直接回车保持 {cur_max}）: ").strip()
        if not raw_max:
            new_max = cur_max
            break
        if raw_max.isdigit() and int(raw_max) >= 1:
            new_max = int(raw_max)
            break
        print("输入无效，请输入大于 0 的整数（例如 15）。")

    # 若原目标原本等于原上限（刷满模式），改了上限后默认目标自动同步为新上限，减少重复输入
    suggested_tgt = new_max if (cur_tgt == cur_max) else min(new_max, cur_tgt)

    # 步骤 2：询问要求达到多少个盆栽后停机（1~new_max）
    while True:
        raw_tgt = input(
            f"请输入【要求达到多少个盆栽停机】（1~{new_max}，直接回车保持 {suggested_tgt}）: "
        ).strip()
        if not raw_tgt:
            new_tgt = suggested_tgt
            break
        if raw_tgt.isdigit() and 1 <= int(raw_tgt) <= new_max:
            new_tgt = int(raw_tgt)
            break
        print(f"输入无效，请输入 1 ~ {new_max} 之间的整数。")

    print(f"已确认本次目标：本周盆栽上限 = {new_max}，达到 {new_tgt}/{new_max} 自动停机！")
    return new_max, new_tgt


def load_zen_farm_plan(
    profile_name: str,
    root_dir: Optional[Path] = None,
    default_max_limit: int = 15,
    default_target_count: int = 0,
) -> Optional[ZenFarmPlan]:
    """加载已保存的主世界刷盆栽方案（独立位于 profiles/<name>/main_world/），不存在返回 None。"""
    plan_file = get_profile_dir(profile_name, scope="main_world", root=root_dir) / "zen_farm_plan.json"
    if not plan_file.exists():
        return None
    with plan_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    plan = ZenFarmPlan.from_dict(
        data,
        default_max_limit=default_max_limit,
        default_target_count=default_target_count,
    )
    logger.info(
        "已加载主世界刷盆栽方案: %s (关卡=%s, 种植步数=%d, 盆栽目标=%d/%d)",
        plan_file,
        plan.level_name,
        len(plan.plant_steps),
        plan.pot_target_count,
        plan.pot_max_limit,
    )
    return plan


def save_zen_farm_plan(plan: ZenFarmPlan, root_dir: Optional[Path] = None) -> Path:
    """原子保存主世界刷盆栽方案到 profiles/<name>/main_world/zen_farm_plan.json。"""
    plan_dir = get_profile_dir(plan.profile_name, scope="main_world", root=root_dir)
    plan_file = plan_dir / "zen_farm_plan.json"
    tmp_file = plan_dir / f"zen_farm_plan.{os.getpid()}.tmp"
    try:
        with tmp_file.open("w", encoding="utf-8") as f:
            json.dump(plan.to_dict(), f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_file, plan_file)
    finally:
        if tmp_file.exists():
            try:
                tmp_file.unlink()
            except OSError:
                pass
    logger.info(
        "主世界刷盆栽方案已保存至: %s (盆栽目标=%d/%d)",
        plan_file,
        plan.pot_target_count,
        plan.pot_max_limit,
    )
    return plan_file


def run_zen_template_wizard(adb: AdbClient, profile: DeviceProfile, root_dir: Optional[Path] = None) -> None:
    """纯中文交互式截取主世界刷盆栽专用模板图，独立存入 profiles/<name>/main_world/templates/。"""
    tpl_dir = get_profile_dir(profile.name, scope="main_world", root=root_dir) / "templates"
    tpl_dir.mkdir(parents=True, exist_ok=True)

    print("\n================ 【主世界刷盆栽】专用模板截取工具 ================")
    print(f"保存位置: {tpl_dir}（与无尽挑战模板完全隔离）")
    for idx, (name, desc) in enumerate(ZEN_FARM_TEMPLATES, start=1):
        flag = "[已截取]" if (tpl_dir / f"{name}.png").exists() else "[未截取]"
        print(f"  {idx:2d}. {name:<22s} {flag} - {desc}")
    print("==================================================================")

    while True:
        raw = input("\n请输入要截取的主世界模板序号或名称（直接回车或输入 q 结束）: ").strip()
        if not raw or raw.lower() == "q":
            break
        if raw.isdigit() and 1 <= int(raw) <= len(ZEN_FARM_TEMPLATES):
            tpl_name, tpl_desc = ZEN_FARM_TEMPLATES[int(raw) - 1]
        else:
            tpl_name, tpl_desc = raw, f"自定义模板 {raw}"

        input(f"请将游戏切到包含【{tpl_desc}】的画面，按回车键立即截屏...")
        frame = adb.screencap()
        rect = select_roi_chinese(
            frame,
            window_title=f"【主世界模板截取】{tpl_name}",
            step_hint=f"请用鼠标拖拽框选目标区域：{tpl_desc}（紧贴文字或图标边缘，避开动态背景）",
            allow_skip=True,
        )
        if rect is None:
            print(f"已跳过 [{tpl_name}]。")
            continue
        patch = crop_rect(frame, rect)
        out_path = tpl_dir / f"{tpl_name}.png"
        imwrite_unicode(out_path, patch)
        print(f"主世界模板已保存: {out_path} ({patch.shape[1]}x{patch.shape[0]})")


def run_zen_plan_wizard(
    adb: AdbClient,
    profile: DeviceProfile,
    root_dir: Optional[Path] = None,
) -> ZenFarmPlan:
    """纯中文交互式配置主世界目标关卡点位（含困难模式与选牌确认）及 5x9 有序种植阵容。"""
    plan = load_zen_farm_plan(profile.name, root_dir) or ZenFarmPlan(profile_name=profile.name)

    print("\n================ 【主世界刷盆栽】关卡点位与阵容配置 ================")
    level_name = input(f"目标关卡备注名（默认 {plan.level_name}，如 平安时代-第23天）: ").strip()
    if level_name:
        plan.level_name = level_name

    # 步骤 0：自定义本周盆栽上限与要求达成的目标数量（默认 15 / 15）
    plan.pot_max_limit, plan.pot_target_count = prompt_zen_pot_goal(
        default_max=plan.pot_max_limit,
        default_target=plan.pot_target_count,
    )

    # 步骤 1：标定世界大地图目标关卡位置与弹窗里的困难/开始/选牌确认兜底点
    if input("\n是否标定【世界大地图】上的目标关卡位置？(y/N): ").strip().lower() == "y":
        input("请把游戏停留在【世界大地图】（能看到要刷的那一关），按回车键截屏...")
        map_frame = adb.screencap()
        pt = select_point_chinese(
            map_frame,
            window_title="【主世界】第 1 步：点选世界大地图目标关卡",
            step_hint="请点击你要重复刷的那一关（如第 23 天）圆圈图标的中心位置，点完点击下方【确认所选点位】。",
            allow_skip=True,
        )
        if pt is not None:
            plan.level_entry_point = pt
            print(f"已记录目标关卡坐标: ({pt.x}, {pt.y})")

        if input("是否顺手标定【关卡弹窗里的 困难按钮 与 开始按钮】？(y/N): ").strip().lower() == "y":
            input("请在游戏里点开该关卡的弹窗，按回车键截屏...")
            dlg_frame = adb.screencap()
            hard_pt = select_point_chinese(
                dlg_frame,
                window_title="【主世界】第 2a 步：点选【困难模式】按钮",
                step_hint="请点击关卡弹窗里的【困难】模式切换按钮中心（如果默认就是困难可点跳过）。",
                allow_skip=True,
            )
            if hard_pt is not None:
                plan.mode_hard_point = hard_pt
            enter_pt = select_point_chinese(
                dlg_frame,
                window_title="【主世界】第 2b 步：点选【开始游戏/挑战】按钮",
                step_hint="请点击关卡弹窗里进入关卡的【开始游戏/挑战】按钮中心。",
                allow_skip=True,
            )
            if enter_pt is not None:
                plan.enter_level_point = enter_pt

        if input("是否顺手标定【选牌界面（选择你的植物）右下角开始战斗按钮】？(y/N): ").strip().lower() == "y":
            input("请让游戏停在【选择你的植物】选牌界面，按回车键截屏...")
            sel_frame = adb.screencap()
            sel_pt = select_point_chinese(
                sel_frame,
                window_title="【主世界】第 2c 步：点选选牌界面右下角【开始战斗】按钮",
                step_hint="请点击【选择你的植物】界面右下角确认选牌进入草坪的紫色【开始战斗】按钮中心。",
                allow_skip=True,
            )
            if sel_pt is not None:
                plan.select_confirm_point = sel_pt

    # 步骤 2：在 5x9 草坪界面通过纯中文弹窗按顺序编排种植阵容
    if input("\n是否重新编排【5x9 自动种植阵容队列】？(Y/n): ").strip().lower() != "n":
        input("请先点过选牌页，让游戏停在露出完整【5x9 草坪和左侧卡槽】的布阵画面，按回车键截屏...")
        base_frame = adb.screencap()
        init_steps = [(s.row, s.col, s.slot_index, s.repeat) for s in plan.plant_steps]
        edited = edit_zen_planting_plan_chinese(
            base_frame=base_frame,
            profile=profile,
            initial_steps=init_steps,
            initial_feed_cells=list(plan.feed_cells),
        )
        if edited is not None:
            new_steps, new_feeds = edited
            plan.plant_steps = [
                PlantStep(row=r, col=c, slot_index=s, repeat=rep) for r, c, s, rep in new_steps
            ]
            plan.feed_cells = new_feeds

    save_zen_farm_plan(plan, root_dir)
    return plan


class ZenFarmBot:
    """主线指定困难关循环刷「本周盆栽」（支持自定义上限与目标数量）自动状态机。"""

    def __init__(
        self,
        adb: AdbClient,
        profile: DeviceProfile,
        plan: ZenFarmPlan,
        notifier: FeishuNotifier,
        app_cfg: Dict[str, Any],
        root_dir: Optional[Path] = None,
    ) -> None:
        """初始化主线刷盆栽状态机、盆栽上限/目标配置与 10 分钟预期画面看门狗。"""
        # ADB 客户端
        self.adb = adb
        # 设备坐标布局配置
        self.profile = profile
        # 目标关卡与种植队列方案
        self.plan = plan
        # 飞书纯文本通知器
        self.notifier = notifier
        # 配置段
        self.app_cfg = app_cfg
        self.zen_cfg: Dict[str, Any] = app_cfg.get("zen_farm", {})
        self.bot_cfg: Dict[str, Any] = app_cfg.get("bot", {})
        self.lineup_cfg: Dict[str, Any] = app_cfg.get("lineup", {})
        self.boss_cfg: Dict[str, Any] = app_cfg.get("boss", {})
        self.safety_cfg: Dict[str, Any] = app_cfg.get("safety", {})
        self.adb_cfg: Dict[str, Any] = app_cfg.get("adb", {})

        # 本次生效的本周盆栽上限（分母，默认 15）与要求达到的停机目标数量（1~上限）
        cfg_max = int(self.zen_cfg.get("pot_max_limit", 15) or 15)
        cfg_tgt = int(self.zen_cfg.get("pot_target_count", 0) or 0)
        self.pot_max_limit: int = max(1, int(plan.pot_max_limit or cfg_max))
        raw_tgt = int(plan.pot_target_count or cfg_tgt or self.pot_max_limit)
        self.pot_target_count: int = (
            self.pot_max_limit if raw_tgt <= 0 else max(1, min(self.pot_max_limit, raw_tgt))
        )

        # 预加载主世界刷盆栽专属模板图（profiles/<配置名>/main_world/templates，不与无尽混用）
        templates_dir = get_profile_dir(profile.name, scope="main_world", root=root_dir) / "templates"
        self.matcher = TemplateMatcher(
            templates_dir=templates_dir,
            default_threshold=float(self.safety_cfg.get("template_match_threshold", 0.80)),
        )

        # 运行统计与 10 分钟看门狗状态
        self.runs_completed: int = 0
        self.defeat_count: int = 0
        self._consecutive_defeats: int = 0
        self._loop_tick: int = 0
        self._session_started_at: float = 0.0
        self._last_expected_screen_at: float = 0.0
        self._last_expected_state_name: str = "启动初始化"
        self._completed_goal: bool = False

        # 单局内种植与结算防重入状态
        self._step_cursor: int = 0
        self._repeat_cursor: int = 0
        self._prepared_current_run: bool = False
        self._last_feed_at: float = 0.0
        self._feed_cursor: int = 0
        self._clear_dedup_until: float = 0.0

    def _reset_run_runtime(self) -> None:
        """重置单局内种植队列指针，准备开始下一局。"""
        self._step_cursor = 0
        self._repeat_cursor = 0
        self._prepared_current_run = False
        self._last_feed_at = 0.0

    def _mark_expected_screen(self, state_name: str) -> None:
        """刷新 10 分钟预期画面看门狗计时器。"""
        self._last_expected_screen_at = time.time()
        self._last_expected_state_name = state_name

    def _format_elapsed(self) -> str:
        """返回本次启动至今的中文耗时描述。"""
        elapsed = max(0, int(time.time() - self._session_started_at)) if self._session_started_at > 0 else 0
        h, rem = divmod(elapsed, 3600)
        m, s = divmod(rem, 60)
        return f"{h}小时{m}分{s}秒" if h > 0 else f"{m}分{s}秒"

    def _save_stuck_screenshot(self, frame: Optional[np.ndarray]) -> str:
        """超时触发告警时留存一张现场截图到 logs/ 目录。"""
        if frame is None:
            return ""
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        out_path = get_project_root() / "logs" / f"stuck_zen_{ts}.png"
        if imwrite_unicode(out_path, frame):
            return str(out_path)
        return ""

    def _detect_state(self, frame: np.ndarray) -> Tuple[ZenState, Dict[str, Any]]:
        """按优先级识别当前界面状态。"""
        # 1. 闯关失败界面（优先识别失败重开/返回按钮或失败标题）
        defeat_hit = self.matcher.match_any(frame, ["btn_defeat_retry", "btn_defeat_back", "defeat_banner"])
        if defeat_hit is not None:
            return ZenState.DEFEAT, {"hit": defeat_hit}

        # 2. 过关成功结算界面（仅依赖继续按钮模板，避免受可选旧版 zen_pot_full 干扰）
        clear_hit = self.matcher.match_any(frame, ["btn_main_continue", "btn_continue", "btn_next_level"])
        if clear_hit is not None:
            return ZenState.MAIN_STAGE_CLEAR, {"hit": clear_hit}

        # 3. 关卡弹窗（含困难模式按钮或开始进入按钮）
        enter_hit = self.matcher.match_any(frame, ["btn_main_enter_level", "btn_main_mode_hard"])
        if enter_hit is not None:
            return ZenState.LEVEL_ENTER_DIALOG, {"hit": enter_hit}

        # 4. 世界大地图界面
        map_hit = self.matcher.match_any(frame, ["world_map_marker"])
        if map_hit is not None:
            return ZenState.WORLD_MAP, {"hit": map_hit}

        # 5. 选卡界面优先于布阵界面判断（通过独有的“选择你的植物/清空卡牌”标志防止与布阵“开始战斗”混淆！）
        select_hit = self.matcher.match_any(frame, ["select_cards_banner", "btn_last_selection", "btn_lets_rock"])
        if select_hit is not None:
            return ZenState.SELECT_CARDS, {"hit": select_hit}

        # 6. 开局给阳光直接布阵界面（此时选牌面板已关闭，仅剩草坪和右上角“开始战斗”按钮，放宽阈值至 0.74 兼容按钮微光）
        start_hit = self.matcher.match(frame, "btn_start_battle", threshold=0.74)
        if start_hit is not None:
            return ZenState.PREPARE_LAWN, {"hit": start_hit}

        # 7. 战斗进行中
        battle_hit = self.matcher.match_any(frame, ["btn_pause", "btn_speed_off", "btn_speed_on"])
        if battle_hit is not None:
            return ZenState.IN_BATTLE, {"hit": battle_hit}

        return ZenState.UNKNOWN, {}

    def _pause_and_alert(self, title: str, detail: str, alert_key: str) -> bool:
        """发送飞书纯文本通知并暂停等待人工处理；回车继续，q 退出。"""
        content = (
            f"目标关卡: {self.plan.level_name}（困难模式）\n"
            f"已完成通关数: {self.runs_completed} 局 | 闯关失败重开数: {self.defeat_count} 次\n"
            f"已耗时: {self._format_elapsed()} | 设备: {self.adb.serial}\n"
            f"详情: {detail}"
        )
        self.notifier.send_text(title=title, content=content, alert_key=alert_key, force=True)
        print(f"\n[告警暂停] {title}\n{content}")
        while True:
            cmd = input("处理完成后按 [回车] 继续刷盆栽，输入 [q] 安全退出: ").strip().lower()
            if cmd == "":
                self._last_expected_screen_at = time.time()
                self._consecutive_defeats = 0
                return True
            if cmd == "q":
                return False

    def _plant_single_step(self, step: PlantStep, frame: np.ndarray, check_slot_ready: bool) -> bool:
        """执行单步种植：普通关检查卡槽亮起后再种；布阵关直接按坐标点种。"""
        slot_rect = self.profile.get_seed_slot_rect(step.slot_index)
        if check_slot_ready:
            min_sat = float(self.lineup_cfg.get("slot_ready_min_saturation", 45.0))
            min_val = float(self.lineup_cfg.get("slot_ready_min_brightness", 65.0))
            if not is_seed_slot_ready(frame, slot_rect, min_sat, min_val):
                return False

        sx, sy = slot_rect.center
        cx, cy = self.profile.get_cell_rect(step.row, step.col).center
        logger.info("种植卡槽 #%d -> (%d行%d列)", step.slot_index, step.row + 1, step.col + 1)
        self.adb.tap(sx, sy, delay=False)
        time.sleep(0.18)
        self.adb.tap(cx, cy, delay=False)
        time.sleep(0.18)
        return True

    def _handle_world_map(self) -> bool:
        """在世界大地图点击已标定的目标关卡图标。"""
        if self.plan.level_entry_point is None:
            return self._pause_and_alert(
                title="未标定世界大地图关卡坐标",
                detail="已回到世界大地图，但尚未标定目标关卡点击位置，请先运行 5_主线刷盆栽校准与编阵.bat。",
                alert_key="zen_no_map_point",
            )
        pt = self.plan.level_entry_point
        logger.info("世界大地图点击目标关卡 [%s] -> (%d, %d)", self.plan.level_name, pt.x, pt.y)
        self.adb.tap(pt.x, pt.y)
        time.sleep(1.0)
        return True

    def _handle_level_enter(self, frame: np.ndarray) -> None:
        """在关卡弹窗固定选择【困难模式】，然后点击【开始游戏】进入选卡。"""
        # 步骤 1：如果检测到未选中的【困难】按钮（或配置了兜底困难点位），先切换到困难模式
        hard_hit = self.matcher.match(frame, "btn_main_mode_hard")
        if hard_hit is not None:
            logger.info("关卡弹窗切换【困难模式】-> (%d, %d)", hard_hit.cx, hard_hit.cy)
            self.adb.tap(hard_hit.cx, hard_hit.cy)
            time.sleep(0.5)
            frame = self.adb.screencap()
        elif self.plan.mode_hard_point is not None:
            pt = self.plan.mode_hard_point
            logger.info("关卡弹窗点击【困难模式】兜底坐标 -> (%d, %d)", pt.x, pt.y)
            self.adb.tap(pt.x, pt.y)
            time.sleep(0.5)
            frame = self.adb.screencap()

        # 步骤 2：点击【开始游戏/挑战】进入关卡
        enter_hit = self.matcher.match(frame, "btn_main_enter_level")
        if enter_hit is not None:
            logger.info("点击进入关卡 [btn_main_enter_level] -> (%d, %d)", enter_hit.cx, enter_hit.cy)
            self.adb.tap(enter_hit.cx, enter_hit.cy)
        elif self.plan.enter_level_point is not None:
            pt = self.plan.enter_level_point
            logger.info("点击进入关卡兜底坐标 -> (%d, %d)", pt.x, pt.y)
            self.adb.tap(pt.x, pt.y)

        self._reset_run_runtime()
        time.sleep(1.2)

    def _handle_select_cards(self, frame: np.ndarray) -> None:
        """在选卡界面自动点【上次选择】+【一起摇滚吧】。"""
        self._reset_run_runtime()
        last_hit = self.matcher.match(frame, "btn_last_selection")
        if last_hit is not None:
            self.adb.tap(last_hit.cx, last_hit.cy)
            time.sleep(0.5)
            frame = self.adb.screencap()
        elif "last_selection" in self.profile.buttons:
            pt = self.profile.buttons["last_selection"]
            self.adb.tap(pt.x, pt.y)
            time.sleep(0.5)
            frame = self.adb.screencap()

        rock_hit = self.matcher.match_any(frame, ["btn_lets_rock", "btn_start_battle"])
        if rock_hit is not None:
            logger.info("选卡界面点击确认进入 [%s] -> (%d, %d)", rock_hit.name, rock_hit.cx, rock_hit.cy)
            self.adb.tap(rock_hit.cx, rock_hit.cy)
        elif self.plan.select_confirm_point is not None:
            pt = self.plan.select_confirm_point
            logger.info("选卡界面点击确认兜底坐标 -> (%d, %d)", pt.x, pt.y)
            self.adb.tap(pt.x, pt.y)
        elif "lets_rock" in self.profile.buttons:
            pt = self.profile.buttons["lets_rock"]
            self.adb.tap(pt.x, pt.y)
        elif "start_battle" in self.profile.buttons:
            pt = self.profile.buttons["start_battle"]
            self.adb.tap(pt.x, pt.y)
        time.sleep(1.2)

    def _handle_prepare_lawn(self, frame: np.ndarray) -> None:
        """自适应处理开局给阳光直接布阵关：按预设队列一次性铺满阵容，然后点击【开始战斗】。"""
        if not self._prepared_current_run and self.plan.plant_steps:
            logger.info("检测到开局布阵界面：一次性布置 %d 步预设阵容...", len(self.plan.plant_steps))
            for st in self.plan.plant_steps:
                self._plant_single_step(st, frame, check_slot_ready=False)
            self._prepared_current_run = True
            self._step_cursor = len(self.plan.plant_steps)
            time.sleep(0.5)
            frame = self.adb.screencap()

        start_hit = self.matcher.match(frame, "btn_start_battle")
        if start_hit is not None:
            self.adb.tap(start_hit.cx, start_hit.cy)
        elif "start_battle" in self.profile.buttons:
            pt = self.profile.buttons["start_battle"]
            self.adb.tap(pt.x, pt.y)
        time.sleep(1.0)

    def _handle_in_battle(self, frame: np.ndarray) -> None:
        """处理战斗进行中循环：自动二倍速、普通关自动收阳光并按序种植、可选喂豆。"""
        # 步骤 1：自动开启二倍速
        if bool(self.bot_cfg.get("auto_speed_up", True)):
            speed_off = self.matcher.match(frame, "btn_speed_off")
            if speed_off is not None:
                self.adb.tap(speed_off.cx, speed_off.cy)

        # 步骤 2：普通主线关（未在布阵期铺满阵时）自动点击收集草坪掉落的阳光
        if not self._prepared_current_run and bool(self.zen_cfg.get("auto_collect_sun", True)):
            sun_pts = find_sun_points(frame, self.profile.lawn_rect, max_points=3)
            for sx, sy in sun_pts:
                self.adb.tap(sx, sy, delay=False)
                time.sleep(0.08)

        # 步骤 3：按顺序检查并种植下一棵植物；全部种完后循环释放 repeat=True 的消耗卡
        if self.plan.plant_steps:
            if self._step_cursor < len(self.plan.plant_steps):
                step = self.plan.plant_steps[self._step_cursor]
                if self._plant_single_step(step, frame, check_slot_ready=True):
                    self._step_cursor += 1
                    logger.info("主线种植进度: %d / %d", self._step_cursor, len(self.plan.plant_steps))
            else:
                # 兜底：若全部种完后画面仍停留在带“开始战斗”按钮的布阵界面，立即补点开战
                late_start = self.matcher.match(frame, "btn_start_battle", threshold=0.72)
                if late_start is not None:
                    logger.info("全部植物已种完，检测到【开始战斗】按钮，自动点击开战 -> (%d, %d)", late_start.cx, late_start.cy)
                    self.adb.tap(late_start.cx, late_start.cy)
                    self._prepared_current_run = True
                    return
                repeat_steps = [s for s in self.plan.plant_steps if s.repeat]
                if repeat_steps:
                    r_step = repeat_steps[self._repeat_cursor % len(repeat_steps)]
                    if self._plant_single_step(r_step, frame, check_slot_ready=True):
                        self._repeat_cursor += 1

        # 步骤 4：可选自动喂能量豆
        if bool(self.zen_cfg.get("auto_feed_plant_food", False)) and self.plan.feed_cells:
            now = time.time()
            interval = float(self.zen_cfg.get("feed_interval_sec", 5.0))
            if now - self._last_feed_at >= interval:
                green_th = float(self.boss_cfg.get("plant_food_green_ratio_threshold", 0.14))
                pf_rect = find_ready_plant_food_rect(frame, self.profile.plant_food_rects, green_th)
                if pf_rect is not None:
                    row, col = self.plan.feed_cells[self._feed_cursor % len(self.plan.feed_cells)]
                    self._feed_cursor += 1
                    tx, ty = self.profile.get_cell_rect(row, col).center
                    px, py = pf_rect.center
                    logger.info("主线自动喂能量豆 -> (%d行%d列)", row + 1, col + 1)
                    self.adb.tap(px, py, delay=False)
                    time.sleep(0.18)
                    self.adb.tap(tx, ty)
                    self._last_feed_at = time.time()

    def _handle_defeat(self, frame: np.ndarray) -> bool:
        """处理闯关失败界面：默认当作正常流程点击重新开始继续刷，不打扰用户。"""
        self.defeat_count += 1
        self._consecutive_defeats += 1
        logger.info("检测到闯关失败界面（累计第 %d 次，连续 %d 次），按正常流程重新开始", self.defeat_count, self._consecutive_defeats)

        if not bool(self.zen_cfg.get("retry_on_defeat", True)):
            return self._pause_and_alert(
                title="主线刷盆栽闯关失败",
                detail="配置为失败不自动重开，已暂停等待人工处理。",
                alert_key="zen_defeat_stop",
            )

        max_defeats = int(self.zen_cfg.get("max_consecutive_defeats", 0))
        if max_defeats > 0 and self._consecutive_defeats >= max_defeats:
            return self._pause_and_alert(
                title=f"主线刷盆栽连续失败 {self._consecutive_defeats} 次",
                detail="已超过配置的连续失败上限，请检查困难模式阵容。",
                alert_key="zen_defeat_limit",
            )

        # 优先点击失败页的【重新开始】，其次【返回地图】，再其次兜底坐标
        retry_hit = self.matcher.match_any(frame, ["btn_defeat_retry", "btn_defeat_back"])
        if retry_hit is not None:
            logger.info("点击失败页重开/返回按钮 [%s] -> (%d, %d)", retry_hit.name, retry_hit.cx, retry_hit.cy)
            self.adb.tap(retry_hit.cx, retry_hit.cy)
        elif self.plan.defeat_retry_point is not None:
            pt = self.plan.defeat_retry_point
            logger.info("点击失败页重开兜底坐标 -> (%d, %d)", pt.x, pt.y)
            self.adb.tap(pt.x, pt.y)
        else:
            return self._pause_and_alert(
                title="检测到闯关失败但未找到重开按钮",
                detail="命中失败标志，但尚未截取 btn_defeat_retry（或 btn_defeat_back）模板，请截一下失败页重开按钮后再继续。",
                alert_key="zen_defeat_no_btn",
            )

        self._reset_run_runtime()
        time.sleep(1.5)
        return True

    def _handle_stage_clear(self) -> bool:
        """处理过关成功结算页：按自定义目标数量（如 15/15 或 12/15）精准停机并发飞书，否则点继续刷下一把。"""
        now = time.time()
        if now < self._clear_dedup_until:
            time.sleep(1.0)
            return True

        # 步骤 1：等待结算弹窗与底部“本周盆栽：X/上限”文字完全稳定
        wait_sec = float(self.zen_cfg.get("settlement_wait_sec", 1.5))
        time.sleep(wait_sec)
        frame = self.adb.screencap()

        self._clear_dedup_until = time.time() + 8.0
        self.runs_completed += 1
        self._consecutive_defeats = 0

        # 步骤 2（主力方案）：用本地 OCR 读取「本周盆栽：当前/上限」，并传入设定上限精准锚定分母
        pot_progress, ocr_texts = read_weekly_pot_progress(frame, expected_total=self.pot_max_limit)
        continue_hit = self.matcher.match_any(frame, ["btn_main_continue", "btn_continue", "btn_next_level"])

        is_reached = False
        judge_desc = ""
        reached_label = f"{self.pot_target_count}/{self.pot_max_limit}"

        if pot_progress is not None:
            cur_pot, total_pot = pot_progress
            # 达到用户要求的目标数量，或已达到游戏实际显示的本周上限均视为达标停机（防止游戏上限缩小时死循环）
            is_reached = (cur_pot >= self.pot_target_count) or (total_pot > 0 and cur_pot >= total_pot)
            reached_label = f"{cur_pot}/{total_pot}"
            judge_desc = (
                f"OCR 实时识别到「本周盆栽：{cur_pot}/{total_pot}」"
                f"（目标要求 >={self.pot_target_count}，配置上限 {self.pot_max_limit}）"
            )
            logger.info(
                "第 %d 局 [%s] 过关结算 [OCR]：本周盆栽进度 = %d/%d（目标 >=%d / 上限 %d，已达标=%s）| 识别文本=%s",
                self.runs_completed,
                self.plan.level_name,
                cur_pot,
                total_pot,
                self.pot_target_count,
                self.pot_max_limit,
                is_reached,
                ocr_texts,
            )
        else:
            # 兜底方案：仅当 OCR 未读出分数且目标为刷满上限时，才回退使用可选模板 zen_pot_full.png
            logger.warning("结算画面 OCR 未读出本周盆栽分数（识别文本=%s），尝试备用模板校验", ocr_texts)
            if self.pot_target_count >= self.pot_max_limit:
                locate_th = min(0.84, float(self.zen_cfg.get("pot_full_match_threshold", 0.90)))
                full_hit = self.matcher.match(frame, "zen_pot_full", threshold=locate_th)
                if full_hit is not None:
                    tpl_img = self.matcher.get_template("zen_pot_full")
                    cur_patch = crop_rect(frame, full_hit.rect)
                    if tpl_img is not None:
                        is_reached, verify_metrics = verify_white_text_exact_match(cur_patch, tpl_img)
                        judge_desc = (
                            f"备用模板匹配到「本周盆栽：{self.pot_max_limit}/{self.pot_max_limit}」"
                            f"(模板分 {full_hit.score:.3f}, 校验 {verify_metrics})"
                        )
                        logger.info(
                            "第 %d 局 [%s] 过关结算 [备用模板]：是否已达标=%s (%s)",
                            self.runs_completed,
                            self.plan.level_name,
                            is_reached,
                            judge_desc,
                        )

        # 步骤 3：确认已达到目标盆栽数 -> 点继续、发飞书纯文本完成通知、自动停机
        if is_reached:
            self._completed_goal = True
            if continue_hit is not None:
                self.adb.tap(continue_hit.cx, continue_hit.cy)
            self.notifier.send_text(
                title=f"恭喜！本周禅境花园盆栽已达标 {reached_label}（目标 {self.pot_target_count}/{self.pot_max_limit}）",
                content=(
                    f"目标关卡: {self.plan.level_name}（困难模式）\n"
                    f"设定目标: 上限 {self.pot_max_limit}，要求达到 {self.pot_target_count}\n"
                    f"命中判定: {judge_desc}\n"
                    f"本次共过关: {self.runs_completed} 局 | 失败重开: {self.defeat_count} 次\n"
                    f"本次总耗时: {self._format_elapsed()}\n"
                    f"设备: {self.adb.serial} ({self.profile.name})\n"
                    f"脚本已自动停止。"
                ),
                alert_key="zen_farm_done",
                force=True,
            )
            return False

        # 步骤 4：尚未达到目标 -> 点【继续】退回世界大地图开始下一把
        if continue_hit is not None:
            self.adb.tap(continue_hit.cx, continue_hit.cy)
        elif self.plan.continue_point is not None:
            self.adb.tap(self.plan.continue_point.x, self.plan.continue_point.y)

        self._reset_run_runtime()
        time.sleep(1.5)
        return True

    def run_forever(self) -> None:
        """启动主线困难关循环刷「本周盆栽」（按自定义上限与目标达成数自动停机）主循环。"""
        poll_interval = float(self.bot_cfg.get("poll_interval_sec", 1.8))
        watchdog_sec = float(self.zen_cfg.get("expected_screen_timeout_sec", 600))
        self._session_started_at = time.time()
        self._last_expected_screen_at = self._session_started_at
        goal_desc = f"{self.pot_target_count}/{self.pot_max_limit}"

        if not is_ocr_available() and not self.matcher.has_template("zen_pot_full"):
            logger.warning(
                "本地 OCR 未就绪且未截取 zen_pot_full.png，请先运行 0_环境检测与一键安装.bat 补装 rapidocr-onnxruntime！"
            )

        self.notifier.send_text(
            title=f"主线刷盆栽脚本已启动（目标：本周盆栽 {goal_desc}）",
            content=(
                f"目标关卡: {self.plan.level_name}（困难模式）\n"
                f"盆栽目标: 上限 {self.pot_max_limit}，达到 {self.pot_target_count} 自动停机\n"
                f"预设阵容步数: {len(self.plan.plant_steps)} 步\n"
                f"防卡死看门狗: {int(watchdog_sec // 60)} 分钟内未检测到预期流转画面自动发飞书\n"
                f"设备: {self.adb.serial} ({self.profile.name})"
            ),
            force=True,
        )
        logger.info("主线刷盆栽循环启动（目标=本周盆栽 %s，按 Ctrl+C 退出）...", goal_desc)

        while True:
            self._loop_tick += 1
            try:
                frame = self.adb.screencap()
                state, _ = self._detect_state(frame)
                logger.debug("ZenTick #%d -> %s (已通关 %d 局)", self._loop_tick, state.value, self.runs_completed)

                # 只要在 10 分钟内检测到任一预期流转画面（含闯关失败重开），刷新看门狗继续跑
                if state in (
                    ZenState.WORLD_MAP,
                    ZenState.LEVEL_ENTER_DIALOG,
                    ZenState.SELECT_CARDS,
                    ZenState.PREPARE_LAWN,
                    ZenState.MAIN_STAGE_CLEAR,
                    ZenState.DEFEAT,
                ):
                    self._mark_expected_screen(state.value)

                # 极简 10 分钟预期画面防卡死看门狗：超过 10 分钟未检测到上述画面则留图并发飞书
                since_expected = time.time() - self._last_expected_screen_at
                if since_expected >= watchdog_sec:
                    shot_path = self._save_stuck_screenshot(frame)
                    shot_hint = f"\n现场截图已保存: {shot_path}" if shot_path else ""
                    if not self._pause_and_alert(
                        title=f"主线刷盆栽超过 {int(watchdog_sec // 60)} 分钟未检测到预期画面",
                        detail=(
                            f"已连续 {int(since_expected)} 秒未检测到大地图/弹窗/选卡/布阵/结算/失败等预期画面"
                            f"（上次预期状态: {self._last_expected_state_name}，当前状态: {state.value}）。{shot_hint}"
                        ),
                        alert_key="zen_watchdog_timeout",
                    ):
                        break
                    continue

                if state == ZenState.UNKNOWN:
                    time.sleep(poll_interval)
                    continue

                if state == ZenState.DEFEAT:
                    if not self._handle_defeat(frame):
                        break
                elif state == ZenState.MAIN_STAGE_CLEAR:
                    if not self._handle_stage_clear():
                        break
                elif state == ZenState.LEVEL_ENTER_DIALOG:
                    self._handle_level_enter(frame)
                elif state == ZenState.WORLD_MAP:
                    if not self._handle_world_map():
                        break
                elif state == ZenState.PREPARE_LAWN:
                    self._handle_prepare_lawn(frame)
                elif state == ZenState.SELECT_CARDS:
                    self._handle_select_cards(frame)
                elif state == ZenState.IN_BATTLE:
                    self._handle_in_battle(frame)

            except AdbError as exc:
                logger.error("ADB 通信异常: %s", exc)
                if not self._pause_and_alert(
                    title="ADB 设备连接异常",
                    detail=str(exc),
                    alert_key="zen_adb_err",
                ):
                    break
            except KeyboardInterrupt:
                logger.info("用户手动终止主线刷盆栽脚本。")
                break
            except Exception as exc:
                logger.exception("主线刷盆栽主循环异常: %s", exc)
                if not self._pause_and_alert(
                    title="主线刷盆栽脚本运行异常",
                    detail=str(exc),
                    alert_key="zen_unexpected",
                ):
                    break

            time.sleep(poll_interval)

        if not self._completed_goal:
            self.notifier.send_text(
                title="主线刷盆栽脚本已停止",
                content=(
                    f"目标关卡: {self.plan.level_name}\n"
                    f"已通关: {self.runs_completed} 局 | 失败重开: {self.defeat_count} 次 | 耗时: {self._format_elapsed()}"
                ),
                force=True,
            )
