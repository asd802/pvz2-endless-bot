"""无尽挑战自动化轮询状态机主控模块。

负责：
1. 识别当前游戏界面状态（选卡、Boss 前抽卡、布阵准备、战斗中、过关结算、失败、异常弹窗）。
2. 自动驱动普通关与 Boss 关循环：选卡 -> Boss 免费抽卡 -> 局间自动补阵 -> 开打 -> Boss 自动喂豆 -> 下一关。
3. 异常实时防护（小推车失守即时暂停、单关超时/画面卡死、游戏闪退、补阵失败或熔断）并通过飞书发送纯文本告警。
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.adb_client import AdbClient, AdbError
from src.config import (
    CellLineupSpec,
    CellSwapTask,
    DeviceProfile,
    EndlessWorldConfig,
    Rect,
    get_card_bank_dir,
    get_profile_dir,
    get_project_root,
    get_shared_default_map_path,
    get_world_map_path,
    save_world_config,
)
from src.feishu import FeishuNotifier
from src.lineup import LineupManager, MissingCell, ReplantReport
from src.vision import (
    MatchResult,
    OcrTextBox,
    TemplateMatcher,
    compare_patch_similarity,
    compare_slot_with_card,
    compute_frame_diff_score,
    compute_patch_detail_ratio,
    crop_rect,
    detect_boss_hp_bar_layout,
    find_dropped_plant_food_points,
    find_ocr_button,
    get_ready_plant_food_rects,
    has_slot_number_decreased,
    imwrite_unicode,
    is_seed_slot_ready,
    measure_boss_hp_bar,
    measure_plant_food_ratios,
    measure_seed_slot_hsv,
    ocr_detect_text_boxes,
    read_level_progress_percent,
    read_seed_slot_numbers,
)

logger = logging.getLogger(__name__)


class BotState(str, Enum):
    """游戏界面状态枚举。"""

    SELECT_CARDS = "SELECT_CARDS"
    BOSS_BUFF_PICK = "BOSS_BUFF_PICK"
    PREPARE_LAWN = "PREPARE_LAWN"
    IN_BATTLE = "IN_BATTLE"
    STAGE_CLEAR = "STAGE_CLEAR"
    ALL_CLEAR = "ALL_CLEAR"
    DEFEAT = "DEFEAT"
    POPUP_ERROR = "POPUP_ERROR"
    UNKNOWN = "UNKNOWN"


@dataclass
class _PendingReplantItem:
    """战斗开局检出的单个待补种任务项（支持卡槽冷却期间非阻塞排队补种）。"""

    # 开局检出的缺失格子信息
    missing: MissingCell
    # 加入待补种队列的时间戳（用于计算等待超时）
    enqueued_at: float
    # 实际点击种植却未通过复检的失败次数（冷却等待不计入失败）
    fail_attempts: int = 0


class EndlessBot:
    """植物大战僵尸2无尽挑战全自动挂机主控制器。"""

    def __init__(
        self,
        adb: AdbClient,
        profile: DeviceProfile,
        lineup_manager: LineupManager,
        notifier: FeishuNotifier,
        app_cfg: Dict[str, Any],
        root_dir: Optional[Path] = None,
        world_cfg: Optional[EndlessWorldConfig] = None,
        stop_event: Optional[threading.Event] = None,
        pause_event: Optional[threading.Event] = None,
        on_status: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_alert: Optional[Callable[[str, str], str]] = None,
        on_world_config_changed: Optional[Callable[[EndlessWorldConfig], None]] = None,
    ) -> None:
        """初始化状态机、模板匹配器、共享卡片库与 GUI 交互钩子。"""
        # ADB 设备客户端
        self.adb = adb
        # 当前设备分辨率布局配置
        self.profile = profile
        # 阵型快照与自动补阵管理器
        self.lineup_manager = lineup_manager
        # 飞书纯文本通知器
        self.notifier = notifier
        # 项目根目录
        self.root_dir: Path = root_dir or get_project_root()
        # 当前激活的「存档 × 世界」完整无尽配置（可选，用于持久化关数、换植物与选卡换卡）
        self.world_cfg: Optional[EndlessWorldConfig] = world_cfg
        # 可视化界面协作控制事件与回调函数（CLI 模式下均为 None）
        self.stop_event: Optional[threading.Event] = stop_event
        self.pause_event: Optional[threading.Event] = pause_event
        self.on_status: Optional[Callable[[Dict[str, Any]], None]] = on_status
        self.on_alert: Optional[Callable[[str, str], str]] = on_alert
        self.on_world_config_changed: Optional[Callable[[EndlessWorldConfig], None]] = on_world_config_changed
        # 全局配置字典
        self.app_cfg = app_cfg
        self.bot_cfg: Dict[str, Any] = app_cfg.get("bot", {})
        self.lineup_cfg: Dict[str, Any] = app_cfg.get("lineup", {})
        self.boss_cfg: Dict[str, Any] = app_cfg.get("boss", {})
        self.normal_feed_cfg: Dict[str, Any] = app_cfg.get("normal_feed", {})
        self.safety_cfg: Dict[str, Any] = app_cfg.get("safety", {})
        self.adb_cfg: Dict[str, Any] = app_cfg.get("adb", {})

        # 预加载无尽挑战专属模板图（profiles/<配置名>/endless/templates，不与主世界混用）
        templates_dir = get_profile_dir(profile.name, scope="endless", root=self.root_dir) / "templates"
        self.matcher = TemplateMatcher(
            templates_dir=templates_dir,
            default_threshold=float(self.safety_cfg.get("template_match_threshold", 0.80)),
        )
        # 预加载设备共享选卡植物图库（profiles/<配置名>/endless/card_bank，所有存档与世界共用）
        card_bank_dir = get_card_bank_dir(profile.name, root=self.root_dir)
        self._card_matcher = TemplateMatcher(templates_dir=card_bank_dir, default_threshold=0.72)

        # 运行时关卡与状态追踪
        self.current_level: int = int(self.bot_cfg.get("start_level", 1))
        self.levels_cleared: int = 0
        self.is_boss_level: bool = self._is_scheduled_boss_level(self.current_level)
        self._boss_buff_picked_level: int = -1
        self._battle_started_at: float = 0.0
        self._last_feed_at: float = 0.0
        self._feed_target_cursor: int = 0
        self._loop_tick: int = 0
        # 10 分钟预期画面看门狗：记录最近一次命中核心流转画面的时间戳
        self._last_expected_screen_at: float = 0.0
        self._last_expected_state_name: str = "启动初始化"
        # 小推车存活基线（本关开始时记录）
        self._battle_initial_mowers: Optional[List[int]] = None
        # 本关是否已完成过一次局间补阵，避免同一关重复触发
        self._replanted_for_level: int = -1
        # 本关是否已完成过一次场上换植物（铲旧种新），避免同一关重复执行
        self._cell_swaps_done_for_level: int = -1
        # 记录本关 Boss 开局已执行临时换植物的格子列表（若本关 Boss 战失败重开，游戏会回退草坪，需同步回滚状态以便重试再次换上）
        self._boss_swapped_cells_this_level: List[Tuple[int, int]] = []
        # 记录已提示过“缺少恢复卡槽”的格子集合，防止刷屏
        self._warned_missing_restore_slot_cells: set = set()
        # 结算页防重入截止时间戳，避免界面淡出慢导致关数重复 +1
        self._stage_clear_dedup_until: float = 0.0
        # 当前关卡连续未通过次数（过关或人工接管恢复后清零）
        self._level_fail_streak: int = 0
        # 战斗中各监控行连续“存活植物数不足”命中帧数计数: 行号(1~5) -> 连续命中帧数
        self._battle_row_damage_hits: Dict[int, int] = {}
        # 监控行已有部分受损但尚未跌破阈值时的节流诊断日志时间戳（便于排查墓碑/紫瓷砖边界值）
        self._last_row_watch_diag_at: float = 0.0
        # 战斗中各行小推车连续低于阈值的命中次数映射: row -> 连续命中数（防单帧横幅/阳光/特效误判）
        self._battle_mower_miss_hits: Dict[int, int] = {}
        # 标记本关小推车基线是否已在开局画面稳定后锁定
        self._mowers_baseline_locked: bool = False
        # 缓存最近一次确认存活的游戏包名（供 force_stop 重开模式使用）
        self._last_game_package: str = ""
        # 标记是否已全部通关目标关数（默认 149 关），用于触发全通通知并避免重复发停止消息
        self._all_levels_cleared: bool = False
        # 本次挂机启动时间戳，用于全通播报统计总耗时
        self._session_started_at: float = 0.0
        # 标记是否已因缺少 Boss 喂豆目标格或铲子坐标发过提醒，避免反复提示
        self._warned_no_boss_target: bool = False
        self._warned_no_shovel: bool = False
        # 战斗开局检出的待补种队列（用于无静态布阵页、选卡直接开打时等卡槽冷却补种）
        self._pending_replant_cells: List[_PendingReplantItem] = []
        # 本关开局已成功补种的格子数统计
        self._battle_replanted_count: int = 0
        # 最近一次成功/尝试种下能量花的时间戳（冷却防重入保护）
        self._last_power_lily_at: float = 0.0
        # 自动种能量花候选空地轮询游标（某空地受阻时自动轮换下一格）
        self._power_lily_cell_cursor: int = 0
        # 当前 Boss 关已成功喂能量豆次数统计
        self._boss_feeds_this_level: int = 0
        # 当前普通关按进度条区间已成功喂能量豆次数统计（总次数与按区域独立计数）
        self._normal_feeds_this_level: int = 0
        self._normal_range_feed_counts: Dict[int, int] = {}
        self._last_matched_range_idx: int = -1
        # 普通关波次进度节流日志时间戳与多帧防抖状态（防单帧回落/暴涨误喂）
        self._last_progress_log_at: float = 0.0
        self._last_logged_progress: Optional[float] = None
        self._last_raw_progress: Optional[float] = None
        self._last_stable_progress: Optional[float] = None
        self._pending_progress_spike: Optional[float] = None
        self._progress_drop_streak: int = 0
        self._progress_range_hits: int = 0
        # 普通关能量花补豆滞回状态（豆数跌破开始补豆阈值后持续补至目标颗数再停）
        self._normal_lily_refilling: bool = False
        # 喂豆下次允许尝试时间戳与各喂豆格连续失败次数（用于区分成功冷却与失败快速重试/补种被吃目标）
        self._next_feed_try_at: float = 0.0
        self._feed_cell_fail_counts: Dict[Tuple[int, int], int] = {}
        # 本关场上换植物重试计数、冷却等待起算时间戳及最近一次动作时间戳（用于单拍互斥，绝不与喂豆/补阵/补豆混在同一拍）
        self._cell_swap_attempts_for_level: int = 0
        self._cell_swap_cooldown_wait_since: float = 0.0
        self._last_cell_swap_action_at: float = 0.0
        self._last_feed_action_at: float = 0.0
        # 本关换植物时已确认铲空但新植物暂未种上的格子集合（下拍重试免重复点铲子，种上或重置战斗态时清理）
        self._shoveled_empty_cells: set = set()
        # 本关换植物目标卡槽的就绪亮度基准与动态冷却阈值（防止高亮度5阶卡在冷却中途被静态 min_val 误判就绪而提前铲空）
        self._cell_swap_slot_ready_val: Dict[int, float] = {}
        self._cell_swap_slot_dynamic_min_val: Dict[int, float] = {}
        # 本关 Boss 后普通关是否已执行过一次“残留 Boss 植物视觉自检”（单关仅检一次，自愈漏恢复场景）
        self._post_boss_restore_checked_level: int = -1
        # 下一次允许尝试种能量花的最早时间戳（成功种下用全冷却保护，失败按指数退避防止冷却期刷屏）
        self._next_power_lily_try_at: float = 0.0
        # 每个能量花卡槽的独立冷却保护截止时间与连续失败计数
        self._power_lily_slot_cooldown_until: Dict[int, float] = {}
        self._power_lily_slot_fail_streak: Dict[int, int] = {}
        # 是否已提示未配置能量花卡槽/未标定空地/未校准豆槽/未校准进度条，避免日志与飞书刷屏
        self._warned_no_power_lily_slot: bool = False
        self._warned_no_power_lily_empty_cell: bool = False
        self._warned_no_pf_rects: bool = False
        self._warned_no_progress_bar: bool = False
        # Boss 关未检测到可用豆时，上次打印各豆槽绿占比诊断日志的时间戳（防刷屏）
        self._last_pf_diag_log_at: float = 0.0
        # 本关是否已打印过一次能量豆状态诊断摘要（普通关/Boss 关各打一次）
        self._logged_pf_status_this_level: bool = False
        # 能量花等待冷却/就绪时的节流日志时间戳
        self._last_lily_wait_log_at: float = 0.0
        # 自适应记录每个能量花卡槽的动态最低就绪亮度（解决金/紫卡冷却后 val 仍高于 65 导致反复误判就绪的问题）
        self._power_lily_dynamic_min_val: Dict[int, float] = {}
        # 最近一次检测到的可用豆数（用于 GUI 状态栏展示）
        self._last_pf_count: int = 0
        # 本关二倍速确认开启的时间戳、真正确认标志（区别于超时放行）与尝试次数（先开二倍速再检豆补花，防止开局过场误判满豆为缺豆）
        self._speed_up_confirmed_at: float = 0.0
        self._speed_up_really_confirmed: bool = False
        self._speed_up_attempts: int = 0
        # 本关开局过场结束、战斗 HUD 真正就绪的时间戳（供开局右侧旗子按真实开战时刻计时，避免在过场里提前盲点）
        self._battle_hud_ready_at: float = 0.0
        # 是否已提示过缺少 btn_speed_on 模板（关闭二倍速主动切回 1 倍速或临时切 1x 时需要）
        self._warned_no_speed_on_tpl: bool = False
        # 记忆最近一次匹配到的变速按钮中心坐标 (cx, cy)，无 btn_speed_on 模板时也能复用坐标+校验 btn_speed_off 切回 1x（跨关保留）
        self._speed_btn_pt: Optional[Tuple[int, int]] = None
        # 本关是否已点击过开局右侧旗子、本关尝试次数、下次补点最早时间与缺标定一次性提醒标志
        self._right_flag_clicked_for_level: int = -1
        self._right_flag_attempts: int = 0
        self._next_right_flag_try_at: float = 0.0
        self._warned_no_right_flag: bool = False
        # 非战斗 UNKNOWN 画面 OCR 兜底识别节流时间戳（战斗中不触发，零性能影响）
        self._last_state_ocr_at: float = 0.0
        # 本局 Boss 血条自动追踪状态（锁定顶部血条与骷髅锚点，确认血条清空/消失后本关停止继续喂豆）
        self._boss_hp_bar_rect: Optional[Rect] = None
        self._boss_hp_anchor_rect: Optional[Rect] = None
        self._boss_hp_anchor_patch: Optional[np.ndarray] = None
        self._boss_hp_peak_fill: float = 0.0
        self._boss_hp_last_fill: Optional[float] = None
        self._boss_hp_empty_hits: int = 0
        self._boss_hp_gone_hits: int = 0
        self._boss_hp_depleted: bool = False
        self._last_boss_hp_log_at: float = 0.0
        # 最近一次识别到 IN_BATTLE 界面的时间戳（用于拦截战斗中单帧遮挡误触发 OCR 补给选卡）
        self._last_battle_seen_at: float = 0.0
        # 连续处于 UNKNOWN 状态的起始时间戳、上次诊断日志时间与最近 OCR 摘要（防止界面卡住时静默无日志）
        self._unknown_since: float = 0.0
        self._last_unknown_diag_at: float = 0.0
        self._last_unknown_ocr_text: str = ""
        # 参数热更新并发保护锁（保护 GUI 主线程热更新与后台状态机读取一致）
        self._config_lock = threading.RLock()

    def _reset_battle_runtime_state(self) -> None:
        """重置单局战斗级运行时状态（在过关、重开、暂停恢复或进入新战斗时统一调用）。"""
        self._battle_started_at = 0.0
        self._battle_initial_mowers = None
        self._mowers_baseline_locked = False
        self._battle_row_damage_hits.clear()
        self._last_row_watch_diag_at = 0.0
        self._battle_mower_miss_hits.clear()
        self._pending_replant_cells.clear()
        self._battle_replanted_count = 0
        self._last_feed_at = 0.0
        self._last_power_lily_at = 0.0
        self._next_power_lily_try_at = 0.0
        self._power_lily_slot_cooldown_until.clear()
        self._power_lily_slot_fail_streak.clear()
        self._boss_feeds_this_level = 0
        self._normal_feeds_this_level = 0
        self._normal_range_feed_counts.clear()
        self._last_matched_range_idx = -1
        self._last_progress_log_at = 0.0
        self._last_logged_progress = None
        self._last_raw_progress = None
        self._last_stable_progress = None
        self._pending_progress_spike = None
        self._progress_drop_streak = 0
        self._progress_range_hits = 0
        self._normal_lily_refilling = False
        self._next_feed_try_at = 0.0
        self._feed_cell_fail_counts.clear()
        self._cell_swap_attempts_for_level = 0
        self._cell_swap_cooldown_wait_since = 0.0
        self._last_cell_swap_action_at = 0.0
        self._last_feed_action_at = 0.0
        self._shoveled_empty_cells.clear()
        self._cell_swap_slot_ready_val.clear()
        self._cell_swap_slot_dynamic_min_val.clear()
        self._post_boss_restore_checked_level = -1
        self._last_pf_diag_log_at = 0.0
        self._logged_pf_status_this_level = False
        self._last_lily_wait_log_at = 0.0
        self._speed_up_confirmed_at = 0.0
        self._speed_up_really_confirmed = False
        self._speed_up_attempts = 0
        self._battle_hud_ready_at = 0.0
        self._right_flag_clicked_for_level = -1
        self._right_flag_attempts = 0
        self._next_right_flag_try_at = 0.0
        self._boss_swapped_cells_this_level.clear()
        self._boss_hp_bar_rect = None
        self._boss_hp_anchor_rect = None
        self._boss_hp_anchor_patch = None
        self._boss_hp_peak_fill = 0.0
        self._boss_hp_last_fill = None
        self._boss_hp_empty_hits = 0
        self._boss_hp_gone_hits = 0
        self._boss_hp_depleted = False
        self._last_boss_hp_log_at = 0.0

    def _is_stopped(self) -> bool:
        """判断外部控制端是否已请求停止挂机。"""
        return self.stop_event is not None and self.stop_event.is_set()

    def _sleep_interruptible(self, seconds: float) -> bool:
        """可被 GUI 停止按钮快速中断的等待方法，返回 False 表示已触发停止。"""
        end_at = time.time() + max(0.0, float(seconds))
        while time.time() < end_at:
            if self._is_stopped():
                return False
            time.sleep(min(0.2, max(0.02, end_at - time.time())))
        return not self._is_stopped()

    def _format_context_label(self) -> str:
        """返回当前「存档 / 世界」组合展示名，供飞书通知与日志复用。"""
        if self.world_cfg is not None:
            return f"{self.world_cfg.save_name} / {self.world_cfg.world_name}"
        return self.lineup_manager.lineup_name

    def _get_watch_row_min_alive(self) -> Dict[int, int]:
        """解析按行配置的最少存活植物数映射 {行号(1~5): 最少存活棵数(1~9)}。

        规则说明：
        - 配置存在 safety.watch_row_min_alive 时，按各行设定值生效（0 或缺省表示不监控，空字典 {} 表示全部关闭）；
        - 旧配置尚无此字段时，默认监控全部 1~5 行，每行最少存活 3 棵（运行时自动按该行实际有效植物总数封顶）。
        """
        raw_map = self.safety_cfg.get("watch_row_min_alive", None)
        result: Dict[int, int] = {}
        if isinstance(raw_map, dict):
            for k, v in raw_map.items():
                try:
                    row = int(k)
                    min_alive = int(v)
                except (TypeError, ValueError):
                    continue
                if 1 <= row <= 5 and min_alive >= 1:
                    result[row] = min(9, min_alive)
            return result

        # 旧版或未配置此项时，默认 1~5 行每行存活少于 3 棵触发重开
        return {r: 3 for r in range(1, 6)}

    def _format_watch_row_rules(self) -> str:
        """将按行最少存活重开规则格式化为紧凑中文摘要（如 '1-5行<3'、'2行<4,4行<3' 或 '关'）。"""
        rules = self._get_watch_row_min_alive()
        if not rules:
            return "关"
        unique_vals = set(rules.values())
        if len(rules) == 5 and len(unique_vals) == 1:
            body = f"1-5行<{next(iter(unique_vals))}"
        else:
            body = ",".join(f"{row}行<{cnt}" for row, cnt in sorted(rules.items()))
        if bool(self.safety_cfg.get("watch_damage_boss_only", False)):
            return f"仅Boss({body})"
        return body

    def _should_use_speed_up(self) -> bool:
        """判断当前关卡是否应开启二倍速（总开关关闭，或 Boss 关开启「Boss 关不开启二倍速」时返回 False）。"""
        if not bool(self.bot_cfg.get("auto_speed_up", True)):
            return False
        if self.is_boss_level and bool(self.bot_cfg.get("boss_disable_speed_up", False)):
            return False
        return True

    def _format_active_config_summary(self) -> str:
        """生成当前内存生效的关键运行参数摘要，供启动日志与热更新日志核对。"""
        snap = self.lineup_manager.snapshot
        boss_cells = [(r + 1, c + 1) for r, c in snap.get_boss_feed_cells()] if snap else []
        use_boss_for_norm = bool(self.normal_feed_cfg.get("use_boss_feed_cells", True))
        norm_cells = (
            [(r + 1, c + 1) for r, c in snap.get_normal_feed_cells(use_boss_fallback=use_boss_for_norm)]
            if snap
            else []
        )
        lily_slots = self._get_power_lily_slots()
        raw_res = int(self.boss_cfg.get("plant_food_target_reserve", 0))
        res_desc = "满" if raw_res <= 0 else f"{raw_res}颗"
        norm_trig = self.boss_cfg.get("normal_power_lily_trigger_at_or_below", None)
        norm_trig_desc = "不满即补" if norm_trig is None or int(norm_trig) < 0 else f"<={int(norm_trig)}颗"
        boss_trig = int(self.boss_cfg.get("boss_power_lily_trigger_at_or_below", 0))
        stop_pct = int(round(float(self.boss_cfg.get("power_lily_stop_progress_pct", 92))))
        norm_ranges = self._parse_normal_feed_ranges()
        norm_ranges_txt = ",".join(f"{int(lo)}-{int(hi)}%" for lo, hi in norm_ranges) if norm_ranges else "无"
        replant_cols = list(self.lineup_cfg.get("replant_columns", []))
        boss_replant_on = bool(self.lineup_cfg.get("boss_replant_columns_enabled", False))
        boss_replant_cols = list(self.lineup_cfg.get("boss_replant_columns", []))
        boss_replant_txt = (
            f",Boss列={boss_replant_cols or '过关再补'}" if boss_replant_on else ""
        )
        ign_slots = list(self.lineup_cfg.get("ignore_replant_slots", []))
        watch_desc = self._format_watch_row_rules()
        if not bool(self.bot_cfg.get("auto_speed_up", True)):
            speed_desc = "关(1x)"
        elif bool(self.bot_cfg.get("boss_disable_speed_up", False)):
            speed_desc = "开(Boss关1x)"
        else:
            speed_desc = "开"
        return (
            f"第{self.current_level}/{int(self.bot_cfg.get('max_level', 149))}关"
            f"(每{int(self.bot_cfg.get('boss_every_n_levels', 5))}关Boss) | "
            f"Boss喂豆={'开' if self.boss_cfg.get('auto_feed_plant_food', True) else '关'}"
            f"(优先={bool(self.boss_cfg.get('boss_feed_first', True))},"
            f"延迟={float(self.boss_cfg.get('boss_feed_start_delay_sec', 2.0)):.1f}s,"
            f"冷却={float(self.boss_cfg.get('feed_interval_sec', 4.5)):.1f}s,"
            f"空血停喂={'开' if self.boss_cfg.get('stop_feed_on_boss_hp_empty', True) else '关'},"
            f"格={boss_cells}) | "
            f"普通喂豆={'开' if self.normal_feed_cfg.get('enabled', False) else '关'}"
            f"(区=[{norm_ranges_txt}],延迟={float(self.normal_feed_cfg.get('start_delay_sec', 5.0)):.1f}s,"
            f"每区={int(self.normal_feed_cfg.get('feeds_per_range', 1))}次,格={norm_cells}) | "
            f"能量花={'开' if self.boss_cfg.get('enable_power_lily', True) else '关'}"
            f"(槽={lily_slots},普{norm_trig_desc}补至{res_desc},Boss<={boss_trig}颗,>={stop_pct}%停,"
            f"收豆1x={'开' if self.boss_cfg.get('power_lily_slow_down_1x', False) else '关'}) | "
            f"补阵={'开' if self.lineup_cfg.get('enabled', True) else '关'}"
            f"(延迟={float(self.lineup_cfg.get('battle_start_replant_delay_sec', 5.0)):.1f}s,"
            f"列={replant_cols or '全部'}{boss_replant_txt},免槽={ign_slots}) | "
            f"安全(二倍速={speed_desc},"
            f"右侧旗子={'开' if self.bot_cfg.get('click_right_flag_on_start', False) else '关'},"
            f"推车={'开' if self.safety_cfg.get('monitor_lawnmowers', True) else '关'},"
            f"行重开={watch_desc},"
            f"重开={'强退APP' if str(self.safety_cfg.get('restart_method', 'pause_restart')).strip().lower() == 'force_stop' else '局内重开'},"
            f"轮询={float(self.bot_cfg.get('poll_interval_sec', 2.0)):.1f}s)"
        )

    def apply_runtime_config(
        self,
        eff_cfg: Dict[str, Any],
        world_cfg: Optional[EndlessWorldConfig] = None,
        sync_level: bool = False,
    ) -> None:
        """实时热更新运行中状态机与阵型管理器的全部参数（无需停止重启挂机即可立即生效）。"""
        with self._config_lock:
            old_ranges = self._parse_normal_feed_ranges()

            # 步骤 1：切换主控各分节配置引用（merge_world_app_config 已返回独立深拷贝字典）
            self.app_cfg = eff_cfg
            self.bot_cfg = eff_cfg.get("bot", {})
            self.lineup_cfg = eff_cfg.get("lineup", {})
            self.boss_cfg = eff_cfg.get("boss", {})
            self.normal_feed_cfg = eff_cfg.get("normal_feed", {})
            self.safety_cfg = eff_cfg.get("safety", {})
            self.adb_cfg = eff_cfg.get("adb", {})

            # 步骤 2：同步更新 LineupManager 与飞书通知器配置，并保留已加载的内存基准图
            self.lineup_manager.lineup_cfg = self.lineup_cfg
            self.lineup_manager.safety_cfg = self.safety_cfg
            if world_cfg is not None:
                self.world_cfg = world_cfg
                self.lineup_manager.snapshot = world_cfg.snapshot
                # 界面实时新增/修改了场上换植物规则时，允许本关重新检查并执行未完成的换植物
                self._cell_swaps_done_for_level = -1
                self._cell_swap_attempts_for_level = 0
                # 若用户在界面改绑了某格卡槽（patch_file 被置空），清掉内存中对应的旧植物基准图，避免误对比
                for key, spec in world_cfg.snapshot.cells.items():
                    if not spec.patch_file and key in self.lineup_manager._cell_patches:
                        self.lineup_manager._cell_patches.pop(key, None)

            fs_cfg = eff_cfg.get("feishu", {})
            if isinstance(fs_cfg, dict) and fs_cfg:
                self.notifier.enabled = bool(fs_cfg.get("enabled", self.notifier.enabled))
                if "webhook_url" in fs_cfg:
                    self.notifier.webhook_url = str(fs_cfg.get("webhook_url", "")).strip()
                if "secret" in fs_cfg:
                    self.notifier.secret = str(fs_cfg.get("secret", "")).strip()
                if "keyword_prefix" in fs_cfg:
                    self.notifier.keyword_prefix = str(fs_cfg.get("keyword_prefix", "")).strip()

            # 步骤 3：按需同步关数并重算 Boss 关判定（涵盖修改 current_level 或 boss_every_n_levels）
            if sync_level and world_cfg is not None:
                new_level = max(1, int(world_cfg.current_level))
                if new_level != self.current_level:
                    self.current_level = new_level
            self.is_boss_level = self._is_scheduled_boss_level(self.current_level)

            # 步骤 4：重置一次性提醒、冷却等待与变动后的普通关区间计数，确保新参数下一拍即刻生效
            new_ranges = self._parse_normal_feed_ranges()
            if new_ranges != old_ranges:
                self._normal_range_feed_counts.clear()
                self._last_matched_range_idx = -1
                self._progress_range_hits = 0

            self._warned_no_boss_target = False
            self._warned_no_power_lily_slot = False
            self._warned_no_power_lily_empty_cell = False
            self._warned_no_progress_bar = False
            self._warned_no_shovel = False
            self._warned_no_speed_on_tpl = False
            self._warned_no_right_flag = False
            self._warned_missing_restore_slot_cells.clear()
            self._logged_pf_status_this_level = False
            self._normal_lily_refilling = False
            self._next_feed_try_at = 0.0
            self._next_power_lily_try_at = 0.0

            summary = self._format_active_config_summary()
        logger.info("🔥 可视化参数已实时热更新生效: %s", summary)
        self._emit_status("参数已热更新")

    def _notify_world_cfg_changed(self) -> None:
        """在当前关数推进、一次性换植物完成或静默采样基准后持久化世界配置并通知界面刷新。"""
        if self.world_cfg is None:
            return
        try:
            save_world_config(self.world_cfg, root=self.root_dir, update_last_selection=True)
        except Exception as exc:
            logger.warning("自动保存世界配置失败: %s", exc)
        if self.on_world_config_changed is not None:
            try:
                self.on_world_config_changed(self.world_cfg)
            except Exception as exc:
                logger.debug("通知界面刷新世界配置异常: %s", exc)

    def _emit_status(self, state_name: str, paused: bool = False) -> None:
        """向可视化控制界面推送当前运行状态快照。"""
        if self.on_status is None:
            return
        try:
            self.on_status(
                {
                    "state": state_name,
                    "level": self.current_level,
                    "max_level": int(self.bot_cfg.get("max_level", 149)),
                    "is_boss": self.is_boss_level,
                    "levels_cleared": self.levels_cleared,
                    "pf_count": self._last_pf_count,
                    "pf_max": len(self.profile.plant_food_rects),
                    "progress_pct": self._last_stable_progress,
                    "paused": paused,
                }
            )
        except Exception as exc:
            logger.debug("推送 GUI 状态快照异常: %s", exc)

    def _ensure_visual_baselines(self, frame: np.ndarray) -> bool:
        """若当前世界尚未采集格子或小推车视觉基准（如复用底图新建世界），用当前完整画面静默自动采样。

        返回 True 表示本帧刚刚完成首次基准采样（本关无需再对自己做补阵对比），False 表示已有基准或无需采样。
        """
        need_replant = bool(self.lineup_cfg.get("enabled", True))
        need_mower = bool(self.safety_cfg.get("monitor_lawnmowers", True)) and bool(self.profile.lawnmower_rects)
        need_watch = bool(self._get_watch_row_min_alive())
        if not (need_replant or need_mower or need_watch):
            return False

        has_cells, has_mowers = self.lineup_manager.has_visual_baselines()
        need_capture_cells = (need_replant or need_watch) and not has_cells and bool(
            self.lineup_manager.snapshot and self.lineup_manager.snapshot.cells
        )
        need_capture_mowers = need_mower and not has_mowers
        if not (need_capture_cells or need_capture_mowers):
            return False

        # 记录采样前是否原本没有任何植物基准（只有全新世界首次全量采样时才跳过本关开局补阵扫描）
        had_any_cell_patches = bool(self.lineup_manager._cell_patches)

        world_map_path = (
            get_world_map_path(self.profile.name, self.lineup_manager.lineup_name, root=self.root_dir)
            if not get_world_map_path(self.profile.name, self.lineup_manager.lineup_name, root=self.root_dir).is_file()
            else None
        )
        shared_map_path = get_shared_default_map_path(self.profile.name, root=self.root_dir)
        # 仅补采缺失的格子/小推车基准（only_missing=True），严禁覆盖已存完好基准防止把被吃空的格当正常植物！
        c_cnt, e_cnt, m_cnt = self.lineup_manager.capture_patches_from_frame(
            frame=frame,
            world_map_path=world_map_path,
            shared_default_map_path=shared_map_path,
            only_missing=True,
        )
        if self.world_cfg is not None and self.lineup_manager.snapshot is not None:
            self.world_cfg.snapshot = self.lineup_manager.snapshot
            self.world_cfg.patches_captured_at = self.lineup_manager.snapshot.captured_at
            self._notify_world_cfg_changed()
        logger.info(
            "世界【%s】已静默补采缺失视觉基准（新采监控格=%d, 空地=%d, 小推车=%d），原有完好基准已保留。",
            self.lineup_manager.lineup_name,
            c_cnt,
            e_cnt,
            m_cnt,
        )
        # 若此前完全没有基准（全新世界第一次进战），本关跳过对自己补阵；若只是补了 1~2 个新改格，其余旧格仍照常扫描补种
        return not had_any_cell_patches

    def _is_scheduled_boss_level(self, level: int) -> bool:
        """按中文版无尽规则（默认逢 5 关）判断指定关数是否为 Boss 关。"""
        every_n = max(1, int(self.bot_cfg.get("boss_every_n_levels", 5)))
        return level > 0 and (level % every_n == 0)

    def _tap_template_or_fallback(
        self,
        frame: np.ndarray,
        template_names: List[str],
        fallback_button_key: str,
        ocr_keywords: Optional[Tuple[str, ...]] = None,
    ) -> bool:
        """优先点击匹配到的模板中心；未命中时依次尝试 OCR 文字按钮定位与 Profile 固定兜底坐标。"""
        hit = self.matcher.match_any(frame, template_names)
        if hit is not None:
            logger.info("点击模板 [%s] (score=%.3f) -> (%d, %d)", hit.name, hit.score, hit.cx, hit.cy)
            self.adb.tap(hit.cx, hit.cy)
            return True

        if ocr_keywords:
            ocr_btn = find_ocr_button(ocr_detect_text_boxes(frame), ocr_keywords)
            if ocr_btn is not None:
                logger.info(
                    "模板 %s 未命中，OCR 定位按钮 [%s] (score=%.2f) -> (%d, %d)",
                    template_names,
                    ocr_btn.text,
                    ocr_btn.score,
                    ocr_btn.cx,
                    ocr_btn.cy,
                )
                self.adb.tap(ocr_btn.cx, ocr_btn.cy)
                return True

        pt = self.profile.buttons.get(fallback_button_key)
        if pt is not None:
            logger.info("点击兜底按钮 [%s] -> (%d, %d)", fallback_button_key, pt.x, pt.y)
            self.adb.tap(pt.x, pt.y)
            return True

        logger.warning("无法点击操作: 模板 %s、OCR 与兜底按钮 [%s] 均不可用", template_names, fallback_button_key)
        return False

    def _detect_state(self, frame: np.ndarray) -> Tuple[BotState, Dict[str, Any]]:
        """按优先级识别当前截图所处的游戏界面状态（模板优先，UNKNOWN 时自动启用本地 OCR 全流程兜底防漏）。"""
        # 优先级 1：异常弹窗与失败界面（最高优先级，第一时间拦停）
        popup_hit = self.matcher.match_any(frame, ["popup_network", "popup_error"])
        if popup_hit is not None:
            return BotState.POPUP_ERROR, {"hit": popup_hit}

        defeat_hit = self.matcher.match_any(frame, ["defeat_banner", "btn_retry_endless"])
        if defeat_hit is not None:
            return BotState.DEFEAT, {"hit": defeat_hit}

        # 优先级 2：全关卡通关最终结算界面（可选模板兜底）
        all_clear_hit = self.matcher.match_any(frame, ["all_clear_banner"])
        if all_clear_hit is not None:
            return BotState.ALL_CLEAR, {"hit": all_clear_hit}

        # 优先级 3：Boss 关前免费抽卡补给界面（优先于通用结算页，避免误判继续按钮）
        # 非战斗状态下对 boss_buff_banner 适当放宽至 0.65，兼容 3 位数关数（如 100/115 关）或微弱动效偏移（实测 0.69）
        buff_hit = self.matcher.match(frame, "btn_buff_confirm")
        if buff_hit is None:
            out_of_battle = (self._battle_started_at <= 0) or (time.time() - self._last_battle_seen_at >= 2.5)
            banner_th = min(self.matcher.default_threshold, 0.65) if out_of_battle else self.matcher.default_threshold
            buff_hit = self.matcher.match(frame, "boss_buff_banner", threshold=banner_th)
        if buff_hit is not None:
            return BotState.BOSS_BUFF_PICK, {"hit": buff_hit}

        # 优先级 4：过关结算界面
        clear_hit = self.matcher.match_any(frame, ["btn_next_level", "btn_continue"])
        if clear_hit is not None:
            return BotState.STAGE_CLEAR, {"hit": clear_hit}

        # 优先级 5：选卡界面优先于布阵界面判定（若截取了 select_cards_banner 独有标志如“选择你的植物/清空卡牌”，可彻底避免与布阵“开始战斗”混淆）
        select_hit = self.matcher.match_any(frame, ["select_cards_banner", "btn_lets_rock", "btn_last_selection"])
        if select_hit is not None:
            return BotState.SELECT_CARDS, {"hit": select_hit}

        # 优先级 6：开打前静态布阵准备界面（看到“开始战斗”按钮且选牌面板已关闭）
        start_hit = self.matcher.match_any(frame, ["btn_start_battle"])
        if start_hit is not None:
            return BotState.PREPARE_LAWN, {"hit": start_hit}

        # 优先级 7：战斗进行中（Boss 血条会随扣血变短，适当放宽匹配阈值至 0.72 防止漏认 Boss 关）
        boss_bar_hit = self.matcher.match(
            frame, "boss_hp_bar", threshold=min(self.matcher.default_threshold, 0.72)
        )
        battle_hit = self.matcher.match_any(
            frame, ["btn_pause", "btn_speed_off", "btn_speed_on"]
        )
        if boss_bar_hit is not None or battle_hit is not None:
            self._last_battle_seen_at = time.time()
            if battle_hit is not None and battle_hit.name in ("btn_speed_off", "btn_speed_on"):
                self._speed_btn_pt = (battle_hit.cx, battle_hit.cy)
            return BotState.IN_BATTLE, {
                "boss_bar_hit": boss_bar_hit,
                "battle_hit": battle_hit,
            }

        # 优先级 8：所有模板均未命中时，按 2.0s 节流使用本地 OCR 兜底识别流转界面，彻底避免“漏截某个弹窗/按钮图就卡死”
        now = time.time()
        ocr_preview = ""
        if now - self._last_state_ocr_at >= 2.0:
            self._last_state_ocr_at = now
            boxes = ocr_detect_text_boxes(frame)
            if boxes:
                joined = " ".join(b.text for b in boxes)
                preview_txt = joined[:80]
                ocr_preview = preview_txt
                self._last_unknown_ocr_text = preview_txt
                dummy_rect = Rect(0, 0, 1, 1)
                if any(k in joined for k in ("网络异常", "重新连接", "连接超时", "登录失效")):
                    return BotState.POPUP_ERROR, {
                        "hit": MatchResult(name="ocr_popup_error", score=1.0, cx=0, cy=0, rect=dummy_rect),
                        "ocr_boxes": boxes,
                    }
                is_pause_menu = "继续游戏" in joined
                is_buff_screen = any(k in joined for k in ("选择你想带上场的能力", "带上场的能力", "上场的能力"))
                if (not is_pause_menu) and (not is_buff_screen) and (
                    any(k in joined for k in ("吃掉了你的脑子", "吃掉了", "你的脑子", "挑战失败", "关卡失败", "防守失败", "游戏失败"))
                    or ("失败" in joined and any(k in joined for k in ("重试", "再试", "重新", "返回", "结束", "复活")))
                    or any(k in joined for k in ("再试一次", "重新挑战", "再次挑战"))
                ):
                    logger.warning("OCR 全流程兜底识别为【关卡失败】界面 (OCR=%s)", preview_txt)
                    return BotState.DEFEAT, {
                        "hit": MatchResult(name="ocr_defeat", score=1.0, cx=0, cy=0, rect=dummy_rect),
                        "ocr_boxes": boxes,
                    }
                if ("下一关" in joined) or (("过关" in joined or "胜利" in joined) and "继续" in joined):
                    logger.info("OCR 全流程兜底识别为【过关结算】界面 (OCR=%s)", preview_txt)
                    return BotState.STAGE_CLEAR, {"ocr_boxes": boxes}
                if any(k in joined for k in ("选择你的植物", "清空卡牌", "上次选择", "一起摇滚", "摇滚吧")):
                    logger.info("OCR 全流程兜底识别为【选择植物卡片】界面 (OCR=%s)", preview_txt)
                    return BotState.SELECT_CARDS, {"ocr_boxes": boxes}
                # 仅在确实已离开战斗界面超过 2.5s 后才允许 OCR 兜底触发 Boss 补给选卡，防止战斗中暂停键单帧被遮挡误判
                boss_item_hits = sum(
                    1
                    for k in ("能量豆", "金卡", "紫卡", "全植物", "额外阳光", "阳光", "战术黄瓜", "换一批", "刷新", "跳过", "装扮", "小推车", "碎片", "钻石")
                    if k in joined
                )
                if (now - self._last_battle_seen_at >= 2.5) and (
                    any(k in joined for k in ("选择你想带上场的能力", "带上场的能力", "上场的能力", "选择你想带"))
                    or (
                        any(k in joined for k in ("上限", "溢出", "是否继续", "你选择", "已选择"))
                        and any(k in joined for k in ("确认", "确定", "继续"))
                    )
                    or (
                        any(k in joined for k in ("免费", "补给", "请选择", "挑选", "选择奖励", "奖励", "换一批", "刷新", "增益", "祝福", "抽卡", "选卡"))
                        and any(k in joined for k in ("选择", "确认", "确定", "继续", "领取", "跳过", "卡", "能量豆", "阳光", "植物", "免费", "钻石"))
                    )
                    or boss_item_hits >= 2
                ):
                    logger.info("OCR 全流程兜底识别为【Boss 补给选卡/二次确认】界面 (OCR=%s)", preview_txt)
                    return BotState.BOSS_BUFF_PICK, {"ocr_boxes": boxes}
                if "开始战斗" in joined and "选择你的植物" not in joined:
                    logger.info("OCR 全流程兜底识别为【布阵准备】界面 (OCR=%s)", preview_txt)
                    return BotState.PREPARE_LAWN, {"ocr_boxes": boxes}
            else:
                self._last_unknown_ocr_text = ""

        return BotState.UNKNOWN, {"ocr_text": ocr_preview}

    def _pause_and_alert(self, title: str, detail: str, alert_key: str, try_pause_game: bool = True) -> bool:
        """触发紧急保护：按需先暂停游戏防判负，再发送飞书纯文本通知，并等待人工决策。

        返回 True 表示用户处理完毕并选择继续挂机；返回 False 表示停止整个脚本。
        """
        if try_pause_game:
            try:
                frame = self.adb.screencap()
                self._tap_template_or_fallback(frame, ["btn_pause"], "pause")
                logger.warning("已尝试触发游戏暂停保护。")
            except Exception as exc:
                logger.error("尝试暂停游戏失败: %s", exc)

        full_msg = (
            f"存档/世界: {self._format_context_label()}\n"
            f"当前关数: 第 {self.current_level} 关 ({'Boss关' if self.is_boss_level else '普通关'})\n"
            f"累计已通过: {self.levels_cleared} 关\n"
            f"设备: {self.adb.serial} ({self.profile.name})\n"
            f"详情: {detail}"
        )
        self.notifier.send_text(title=title, content=full_msg, alert_key=alert_key, force=True)

        # 分支 1：GUI 可视化模式，通过弹窗回调等待用户点击【继续/刷新视觉基准/停止】，绝不阻塞 stdin
        if self.on_alert is not None:
            self._emit_status(f"告警暂停: {title}", paused=True)
            action = str(self.on_alert(title, full_msg) or "stop").strip().lower()
            if action == "continue":
                self._reset_battle_runtime_state()
                self._last_expected_screen_at = time.time()
                self._level_fail_streak = 0
                return True
            if action == "refresh":
                try:
                    live_frame = self.adb.screencap()
                    self.lineup_manager.capture_patches_from_frame(
                        live_frame,
                        world_map_path=get_world_map_path(self.profile.name, self.lineup_manager.lineup_name, root=self.root_dir),
                        shared_default_map_path=get_shared_default_map_path(self.profile.name, root=self.root_dir),
                    )
                    if self.world_cfg is not None and self.lineup_manager.snapshot is not None:
                        self.world_cfg.snapshot = self.lineup_manager.snapshot
                        self.world_cfg.patches_captured_at = self.lineup_manager.snapshot.captured_at
                        self._notify_world_cfg_changed()
                except Exception as exc:
                    logger.error("刷新当前世界视觉基准失败: %s", exc)
                self._reset_battle_runtime_state()
                self._replanted_for_level = -1
                self._warned_no_boss_target = False
                self._warned_no_power_lily_slot = False
                self._warned_no_power_lily_empty_cell = False
                self._last_expected_screen_at = time.time()
                self._level_fail_streak = 0
                return True
            return False

        # 分支 2：传统命令行模式
        print(f"\n[告警暂停] {title}\n{full_msg}")
        print("请在设备端处理问题后选择后续操作：")
        print("  [回车] 继续自动轮询")
        print(f"  [r]    以当前画面重新捕获【{self.lineup_manager.lineup_name}】基准阵容后再继续")
        print("  [q]    安全退出脚本")
        while True:
            cmd = input("请输入指令 (回车/r/q): ").strip().lower()
            if cmd == "":
                self._reset_battle_runtime_state()
                self._last_expected_screen_at = time.time()
                self._level_fail_streak = 0
                return True
            if cmd == "r":
                self.lineup_manager.capture_interactive()
                self._reset_battle_runtime_state()
                self._replanted_for_level = -1
                self._warned_no_boss_target = False
                self._warned_no_power_lily_slot = False
                self._warned_no_power_lily_empty_cell = False
                self._last_expected_screen_at = time.time()
                self._level_fail_streak = 0
                return True
            if cmd == "q":
                return False

    def _mark_expected_screen(self, state_name: str) -> None:
        """刷新预期画面看门狗时间戳（仅在检测到核心流转画面时调用）。"""
        self._last_expected_screen_at = time.time()
        self._last_expected_state_name = state_name

    def _save_stuck_screenshot(self, frame: Optional[np.ndarray]) -> str:
        """超时触发告警时留存一张现场截图到 logs/ 目录，方便事后排查弹出了什么画面。"""
        if frame is None:
            return ""
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        out_path = get_project_root() / "logs" / f"stuck_endless_{ts}.png"
        if imwrite_unicode(out_path, frame):
            return str(out_path)
        return ""

    def _apply_card_swaps(self, frame: np.ndarray) -> np.ndarray:
        """在选卡界面按当前关卡类型（Boss关 / 普通关 / 每关）执行自动换卡规则。"""
        if self.world_cfg is None or not self.world_cfg.card_swap_enabled or not self.world_cfg.card_swap_rules:
            return frame

        cur_scope = "boss" if self.is_boss_level else "normal"
        scope_rules = [
            rule
            for rule in self.world_cfg.card_swap_rules
            if rule.enabled and rule.scope in (cur_scope, "always")
        ]
        active_rules = [r for r in scope_rules if self.current_level >= max(1, int(r.min_level))]
        deferred_rules = [r for r in scope_rules if self.current_level < max(1, int(r.min_level))]
        if deferred_rules:
            sample = ", ".join(
                f"槽#{r.slot_index}({r.card_name or '坐标'})>=第{max(1, int(r.min_level))}关"
                for r in deferred_rules[:3]
            )
            logger.info(
                "第 %d 关选卡换卡暂未达到起效关数，跳过 %d 条规则：%s",
                self.current_level,
                len(deferred_rules),
                sample,
            )
        if not active_rules:
            return frame

        # 刷新一次共享卡片图库以兼容运行前刚截取的新卡模板
        self._card_matcher.reload()

        # 仅在选卡面板区搜索目标卡片，排除左侧/顶部已选卡槽条防止自匹配
        sb = self.profile.seed_bar_rect
        if self.profile.seed_bar_orientation == "vertical":
            warehouse_roi = Rect(
                x1=min(self.profile.screen_width - 1, sb.x2 + 6),
                y1=0,
                x2=self.profile.screen_width,
                y2=self.profile.screen_height,
            )
        else:
            warehouse_roi = Rect(
                x1=0,
                y1=min(self.profile.screen_height - 1, sb.y2 + 6),
                x2=self.profile.screen_width,
                y2=self.profile.screen_height,
            )

        latest = frame
        for rule in active_rules:
            if self._is_stopped():
                break

            card_img = self._card_matcher.get_template(rule.card_name) if rule.card_name else None
            # 步骤 1：防重复换卡校验——若目标卡槽里当前已经是该植物，直接跳过避免误卸载
            if 1 <= rule.slot_index <= self.profile.seed_slot_count and card_img is not None:
                slot_rect = self.profile.get_seed_slot_rect(rule.slot_index)
                sim = compare_slot_with_card(latest, slot_rect, card_img)
                if sim >= 0.72:
                    logger.info(
                        "选卡换卡跳过：卡槽 #%d 已经是 [%s] (sim=%.2f)",
                        rule.slot_index,
                        rule.card_name,
                        sim,
                    )
                    continue

            # 步骤 2：先点击目标卡槽卸下旧卡（slot_index == 0 时表示直接补空槽不卸卡）
            if 1 <= rule.slot_index <= self.profile.seed_slot_count:
                sx, sy = self.profile.get_seed_slot_rect(rule.slot_index).center
                logger.info(
                    "第 %d 关 (%s) 选卡换卡：卸载卡槽 #%d 旧卡 -> (%d, %d)",
                    self.current_level,
                    "Boss关" if self.is_boss_level else "普通关",
                    rule.slot_index,
                    sx,
                    sy,
                )
                self.adb.tap(sx, sy, delay=False)
                time.sleep(0.35)
                latest = self.adb.screencap()

            # 步骤 3：优先通过共享卡片图库模板匹配点击新植物，未命中时回退至固定坐标
            hit = (
                self._card_matcher.match(latest, rule.card_name, threshold=0.72, roi=warehouse_roi)
                if rule.card_name
                else None
            )
            if hit is not None:
                logger.info(
                    "选卡换卡命中植物 [%s] (score=%.3f) -> 点击 (%d, %d)",
                    rule.card_name,
                    hit.score,
                    hit.cx,
                    hit.cy,
                )
                self.adb.tap(hit.cx, hit.cy, delay=False)
                time.sleep(0.35)
                latest = self.adb.screencap()
            elif rule.card_point is not None:
                logger.info(
                    "选卡换卡点击固定坐标 [%s] -> (%d, %d)",
                    rule.card_name or "自定义位置",
                    rule.card_point.x,
                    rule.card_point.y,
                )
                self.adb.tap(rule.card_point.x, rule.card_point.y, delay=False)
                time.sleep(0.35)
                latest = self.adb.screencap()
            else:
                logger.warning(
                    "选卡换卡未能找到植物 [%s]（共享卡片库未命中且未配置固定坐标），已跳过该规则。",
                    rule.card_name or f"槽#{rule.slot_index}",
                )

        return latest

    def _get_ignored_replant_slots_set(self) -> set:
        """读取当前配置的免补卡槽编号集合（如底层瓷砖萝卜），供换植物与补阵共用。"""
        ignored_slots = set()
        raw_ign = self.lineup_cfg.get("ignore_replant_slots", [])
        if isinstance(raw_ign, list):
            for s in raw_ign:
                try:
                    ignored_slots.add(int(s))
                except (TypeError, ValueError):
                    continue
        return ignored_slots

    def _get_cell_swap_work_items(
        self,
        ignored_slots: Optional[set] = None,
        emit_warnings: bool = False,
    ) -> Tuple[List[Tuple[str, CellSwapTask, int]], List[CellSwapTask]]:
        """汇总本关实际待执行的场上换植物/普通关恢复任务，并确保喂豆目标格 [豆] 排在最前面优先换完。"""
        if self.world_cfg is None or not self.world_cfg.cell_swaps:
            return [], []

        ign = self._get_ignored_replant_slots_set() if ignored_slots is None else ignored_slots
        cur_scope = "boss" if self.is_boss_level else "normal"
        snapshot = self.lineup_manager.snapshot

        # 汇总已达起效关数且需要实际动作的 (动作模式, 任务对象, 目标卡槽)
        work_items: List[Tuple[str, CellSwapTask, int]] = []
        deferred_cell_tasks: List[CellSwapTask] = []
        explicit_normal_cells = {
            (t.row, t.col)
            for t in self.world_cfg.cell_swaps
            if t.enabled and t.trigger == "normal" and self.current_level >= max(1, int(t.min_level))
        }
        for t in self.world_cfg.cell_swaps:
            if not t.enabled:
                continue
            level_ready = self.current_level >= max(1, int(t.min_level))
            key_str = f"{t.row},{t.col}"
            existing_spec = snapshot.cells.get(key_str) if snapshot is not None else None
            cur_eff = [s for s in existing_spec.slot_indices if s not in ign] if existing_spec is not None else []

            if t.trigger in ("once", "always", cur_scope):
                if not level_ready:
                    deferred_cell_tasks.append(t)
                    continue
                # 跳过已经处于目标状态的周期任务（非 once 且已绑定目标槽 / 已为空地）
                if t.trigger != "once":
                    if t.target_slot > 0 and cur_eff == [t.target_slot] and (t.trigger != "boss" or t.swapped_active):
                        continue
                    if t.target_slot == 0 and existing_spec is None and (t.trigger != "boss" or t.swapped_active):
                        continue
                work_items.append(("swap", t, t.target_slot))
            elif (
                (not self.is_boss_level)
                and t.trigger == "boss"
                and t.restore_on_other_level
                and (level_ready or t.swapped_active)
                and (t.row, t.col) not in explicit_normal_cells
            ):
                if t.restore_slot > 0:
                    if t.swapped_active or cur_eff != [t.restore_slot]:
                        work_items.append(("restore", t, t.restore_slot))
                elif t.restore_slot == 0:
                    if t.swapped_active or existing_spec is not None:
                        work_items.append(("restore", t, 0))
                elif emit_warnings:
                    # 兼容旧版配置：若旧 Boss 关已覆写过该格导致未记录原卡槽，提醒用户在界面一键设置恢复卡槽
                    if t.swapped_active or (t.target_slot > 0 and cur_eff == [t.target_slot]):
                        cell_key = (t.row, t.col)
                        if cell_key not in self._warned_missing_restore_slot_cells:
                            self._warned_missing_restore_slot_cells.add(cell_key)
                            logger.warning(
                                "第 %d 关普通关提示：(%d行%d列) 设有 Boss 关换植物任务，但尚未记录普通关原卡槽无法自动还原；"
                                "请在可视化界面【场上换植物】选中该条点击【⚙ 恢复/起效关】指定普通关植物！",
                                self.current_level,
                                t.row + 1,
                                t.col + 1,
                            )

        # 严格排序：喂豆目标格 [豆] 排在最前面优先换植物，随后再依次换完其余格子
        priority_feed_cells: set = set()
        if snapshot is not None:
            if self.is_boss_level:
                priority_feed_cells = set(snapshot.get_boss_feed_cells())
            else:
                use_boss_norm = bool(self.normal_feed_cfg.get("use_boss_feed_cells", True))
                priority_feed_cells = set(snapshot.get_normal_feed_cells(use_boss_fallback=use_boss_norm))

        work_items.sort(
            key=lambda item: (
                0 if (item[1].row, item[1].col) in priority_feed_cells else 1,
                0 if item[0] == "swap" else 1,
                item[1].col,
                item[1].row,
            )
        )
        return work_items, deferred_cell_tasks

    def _has_pending_cell_swaps(self) -> bool:
        """判断本关是否仍有未完成的场上换植物/普通关恢复任务（用于保证换完植物前绝不提前喂豆或补豆）。"""
        if self.world_cfg is None or not self.world_cfg.cell_swaps:
            return False
        if self._cell_swaps_done_for_level == self.current_level:
            return False
        work_items, _ = self._get_cell_swap_work_items(emit_warnings=False)
        return bool(work_items)

    def _run_cell_swaps(self, frame: np.ndarray, in_battle: bool = True, max_items: int = 0) -> np.ndarray:
        """在关卡开局快速、可靠地执行全部「场上自动换植物」任务（[豆]喂豆格排首位，全部换完后再喂豆）。

        可靠性保障（根治“铲掉了没种下植物”与空草坪覆盖基准问题）：
        - 分两段独立执行「点铲子→铲旧(落稳0.32s)」与「选卡槽→种新(落稳0.48s)」，彻底避免 4 点连发吞掉种卡点击；
        - 种下后自动学习目标卡槽动态冷却亮度阈值，防止高亮度卡槽在冷却中途被误判就绪而提前铲空下一格；
        - 截屏校验新植物是否真实落地（兼容普通沙地与紫瓷砖），检出“已铲空未种下”时立刻免铲补种最多 2 次；
        - 若仍未种下则严禁覆写基准小图、严禁标记 swapped_active，并记录已铲空格供下拍免铲续种，继续锁住喂豆。
        """
        if self.world_cfg is None or not self.world_cfg.cell_swaps:
            return frame
        if self._cell_swaps_done_for_level == self.current_level:
            return frame
        if in_battle and self._is_level_ending_or_not_battle(frame):
            return frame
        # 战斗中若已截取 btn_pause 模板但本帧尚未出现（仍在 Boss 开场过场动画），暂缓本拍不盲点铲子，下拍继续
        if in_battle and self.matcher.has_template("btn_pause") and self.matcher.match(frame, "btn_pause") is None:
            logger.debug("第 %d 关开局过场中（暂停键未出现），延后 1 拍再执行场上换植物", self.current_level)
            return frame

        ignored_slots = self._get_ignored_replant_slots_set()
        work_items, deferred_cell_tasks = self._get_cell_swap_work_items(ignored_slots, emit_warnings=True)

        if deferred_cell_tasks:
            sample = ", ".join(
                f"({t.row + 1}行{t.col + 1}列)>=第{max(1, int(t.min_level))}关"
                for t in deferred_cell_tasks[:4]
            )
            logger.info(
                "第 %d 关场上换植物暂未达到起效关数，跳过 %d 条任务：%s",
                self.current_level,
                len(deferred_cell_tasks),
                sample,
            )

        if not work_items:
            self._cell_swaps_done_for_level = self.current_level
            return frame

        # 步骤 0：预先定位一次铲子按钮坐标，整批连续铲换复用该坐标（免去每格重复匹配模板）
        shovel_pt: Optional[Tuple[int, int]] = None
        if self.matcher.has_template("btn_shovel"):
            sh_hit = self.matcher.match(frame, "btn_shovel")
            if sh_hit is not None:
                shovel_pt = (sh_hit.cx, sh_hit.cy)
        if shovel_pt is None and "shovel" in self.profile.buttons:
            sp = self.profile.buttons["shovel"]
            shovel_pt = (int(sp.x), int(sp.y))
        has_shovel = shovel_pt is not None

        latest = frame
        min_sat = float(self.lineup_cfg.get("slot_ready_min_saturation", 45.0))
        min_val = float(self.lineup_cfg.get("slot_ready_min_brightness", 65.0))
        changed_any = False
        incomplete_count = 0
        aborted_by_level_end = False
        executed_count = 0
        paused_by_budget = False
        paused_by_cooldown = False
        burst_started_at = time.time()

        order_desc = " -> ".join(
            f"({t.row + 1}行{t.col + 1}列:{'复' if m == 'restore' else '换'}#{ds if ds > 0 else '空'})"
            for m, t, ds in work_items
        )
        logger.info(
            "第 %d 关 (%s) 开始极速顺序执行 %d 项场上换植物（[豆]格优先，全部换完后再喂豆）：%s",
            self.current_level,
            "Boss关" if self.is_boss_level else "普通关",
            len(work_items),
            order_desc,
        )

        for idx_item, (mode, task, desired_slot) in enumerate(work_items):
            if self._is_stopped():
                incomplete_count += 1
                break
            if in_battle and self._is_level_ending_or_not_battle(latest):
                aborted_by_level_end = True
                logger.info("第 %d 关场上换植物中断：检测到关卡已结束/失败，停止后续换植物", self.current_level)
                break

            key_str = f"{task.row},{task.col}"
            existing_spec = (
                self.lineup_manager.snapshot.cells.get(key_str)
                if self.lineup_manager.snapshot is not None
                else None
            )
            cur_eff = (
                [s for s in existing_spec.slot_indices if s not in ignored_slots]
                if existing_spec is not None
                else []
            )

            # 步骤 1：跳过已处于目标状态的周期任务，并在 Boss 关换植物前自动记忆原普通关植物卡槽与 [豆] 标记
            if mode == "swap":
                if (
                    task.trigger != "once"
                    and desired_slot > 0
                    and cur_eff == [desired_slot]
                    and (task.trigger != "boss" or task.swapped_active)
                ):
                    logger.info(
                        "场上换植物跳过：(%d行%d列) 当前已绑定目标卡槽 #%d",
                        task.row + 1,
                        task.col + 1,
                        desired_slot,
                    )
                    continue
                if (
                    task.trigger != "once"
                    and desired_slot == 0
                    and existing_spec is None
                    and (task.trigger != "boss" or task.swapped_active)
                ):
                    logger.info("场上换植物跳过：(%d行%d列) 当前已为空地", task.row + 1, task.col + 1)
                    continue

                if task.trigger == "boss" and task.restore_on_other_level:
                    if task.restore_slot < 0:
                        if cur_eff and cur_eff[-1] != desired_slot:
                            task.restore_slot = int(cur_eff[-1])
                            changed_any = True
                            logger.info(
                                "Boss 关换植物前自动记忆原普通关植物：(%d行%d列) 原卡槽=#%d（打完 Boss 回到普通关将自动恢复）",
                                task.row + 1,
                                task.col + 1,
                                task.restore_slot,
                            )
                        elif existing_spec is None:
                            task.restore_slot = 0
                            changed_any = True
                            logger.info(
                                "Boss 关换植物前自动记忆：(%d行%d列) 原为空地（打完 Boss 回到普通关将自动铲除还原）",
                                task.row + 1,
                                task.col + 1,
                            )
                    if existing_spec is not None and existing_spec.boss_feed_target:
                        task.restore_boss_feed = True
                        changed_any = True

            # 步骤 2：若需改种/恢复新植物，先结合动态冷却亮度确认目标卡槽真正就绪（未就绪绝不提前铲旧植物）
            # 战斗中单次最多等 2.5s 冷却；若仍冷却中则先让出本拍跑安全防线，不计入失败上限（持续超时 45s 才放弃防死锁）
            action_tag = "普通关自动恢复原植物" if mode == "restore" else "场上换植物"
            slot_rect = None
            before_slot_sat, before_slot_val = 0.0, 0.0
            eff_min_val = min_val
            if desired_slot > 0:
                if desired_slot > self.profile.seed_slot_count:
                    logger.warning("%s目标卡槽 #%d 越界，跳过", action_tag, desired_slot)
                    continue
                slot_rect = self.profile.get_seed_slot_rect(desired_slot)
                eff_min_val = max(min_val, self._cell_swap_slot_dynamic_min_val.get(desired_slot, 0.0))
                before_slot_sat, before_slot_val = measure_seed_slot_hsv(latest, slot_rect)
                ready = before_slot_sat >= min_sat and before_slot_val >= eff_min_val
                wait_sec = 2.5 if in_battle else 12.0
                wait_deadline = time.time() + wait_sec
                while not ready and time.time() < wait_deadline and not self._is_stopped():
                    time.sleep(0.45 if in_battle else 0.8)
                    latest = self.adb.screencap_fast()
                    if in_battle and self._is_level_ending_or_not_battle(latest):
                        aborted_by_level_end = True
                        break
                    before_slot_sat, before_slot_val = measure_seed_slot_hsv(latest, slot_rect)
                    ready = before_slot_sat >= min_sat and before_slot_val >= eff_min_val
                if aborted_by_level_end:
                    logger.info("第 %d 关等待换植物卡槽冷却时检测到关卡结束/失败，立即中止", self.current_level)
                    break
                if not ready:
                    now_cd = time.time()
                    if self._cell_swap_cooldown_wait_since <= 0:
                        self._cell_swap_cooldown_wait_since = now_cd
                    waited_total = now_cd - self._cell_swap_cooldown_wait_since
                    # 防死锁自松弛：若已满足基础静态阈值但因动态学习亮度偏高连续等待超 10s，逐步回落动态阈值
                    if (
                        waited_total >= 10.0
                        and before_slot_sat >= min_sat
                        and before_slot_val >= min_val
                        and desired_slot in self._cell_swap_slot_dynamic_min_val
                    ):
                        relaxed = max(min_val, self._cell_swap_slot_dynamic_min_val[desired_slot] - 12.0)
                        self._cell_swap_slot_dynamic_min_val[desired_slot] = relaxed
                        logger.info(
                            "%s 卡槽 #%d 动态冷却亮度阈值自松弛至 %.0f（当前 sat=%.0f/val=%.0f）",
                            action_tag,
                            desired_slot,
                            relaxed,
                            before_slot_sat,
                            before_slot_val,
                        )
                    if in_battle and waited_total < 45.0:
                        paused_by_cooldown = True
                        logger.info(
                            "%s (%d行%d列 -> 卡槽#%d) 等待卡槽冷却中（sat=%.0f/val=%.0f, 需>=%.0f, 已等 %.1fs/45s），先交还安全监测，下拍继续换完再喂豆",
                            action_tag,
                            task.row + 1,
                            task.col + 1,
                            desired_slot,
                            before_slot_sat,
                            before_slot_val,
                            eff_min_val,
                            waited_total,
                        )
                        break
                    incomplete_count += 1
                    logger.warning(
                        "%s (%d行%d列 -> 卡槽#%d) 卡槽持续冷却/阳光不足超过 %.0fs（sat=%.0f/val=%.0f），跳过本项",
                        action_tag,
                        task.row + 1,
                        task.col + 1,
                        desired_slot,
                        waited_total,
                        before_slot_sat,
                        before_slot_val,
                    )
                    continue

            # 步骤 3：判断是否需要先点铲子（已在上拍铲空待补种或原本为空地时直接免铲种植，避免空点铲子）
            cell_key_rc = (task.row, task.col)
            need_shovel = True
            if desired_slot > 0:
                if cell_key_rc in self._shoveled_empty_cells:
                    need_shovel = False
                elif mode == "restore" and task.target_slot == 0 and existing_spec is None:
                    need_shovel = False
                elif mode == "swap" and existing_spec is None and task.restore_slot == 0:
                    need_shovel = False

            cell_rect = self.profile.get_cell_rect(task.row, task.col)
            before_patch = crop_rect(latest, cell_rect) if desired_slot > 0 else None
            cx, cy = cell_rect.center
            if need_shovel:
                if not has_shovel or shovel_pt is None:
                    if not self._warned_no_shovel:
                        self._warned_no_shovel = True
                        logger.warning(
                            "存在 %d 条%s任务需要铲除旧植物，但尚未标定【铲子】按钮坐标或截取 btn_shovel 模板，已跳过！",
                            len(work_items),
                            action_tag,
                        )
                    break
                # 步骤 4A：先独立执行「点铲子 -> 铲旧植物」并落稳 0.32s，杜绝铲除过渡期吞掉后续选卡点击
                self._last_cell_swap_action_at = time.time()
                self.adb.tap(shovel_pt[0], shovel_pt[1], delay=False)
                time.sleep(0.18)
                self.adb.tap(cx, cy, delay=False)
                time.sleep(0.32 if desired_slot > 0 else 0.35)

            sx, sy = 0, 0
            if desired_slot > 0:
                # 步骤 4B：再独立执行「选卡槽 -> 种到目标格」并落稳 0.48s，确保植物落地动画与卡槽冷却遮罩均已刷新
                sx, sy = self.profile.get_seed_slot_rect(desired_slot).center
                self._last_cell_swap_action_at = time.time()
                self.adb.tap(sx, sy, delay=False)
                time.sleep(0.22)
                self.adb.tap(cx, cy, delay=False)
                time.sleep(0.48)

            # 步骤 5：极速截屏校验换植物是否真实落地（同时拦截“过场吞点击”与“已铲空但未种下植物”）
            latest = self.adb.screencap_fast()
            if in_battle and self._is_level_ending_or_not_battle(latest):
                aborted_by_level_end = True
                logger.info("第 %d 关换植物后检测到关卡已结束/失败，跳过异常帧基准更新", self.current_level)
                break

            empty_detail_max = float(self.lineup_cfg.get("empty_detail_ratio_max", 0.52))
            after_slot_sat, after_slot_val = (
                measure_seed_slot_hsv(latest, slot_rect) if (desired_slot > 0 and slot_rect is not None) else (0.0, 0.0)
            )
            det_vs_before = 1.0
            after_emp = 0.0
            same_sim = 0.0

            if desired_slot > 0 and before_patch is not None and slot_rect is not None:
                after_patch = crop_rect(latest, cell_rect)
                same_sim = compare_patch_similarity(after_patch, before_patch)
                det_vs_before = compute_patch_detail_ratio(after_patch, before_patch)
                after_emp = (
                    self.lineup_manager._compute_empty_similarity(after_patch)
                    if self.lineup_manager._empty_patches
                    else 0.0
                )
                slot_went_cooldown = (before_slot_val - after_slot_val) >= 18.0
                slot_still_ready = after_slot_sat >= min_sat and after_slot_val >= eff_min_val

                # 校验 5A：开局过场动画吞掉了铲子与种卡（旧植物原封不动且卡槽未冷却）
                if (
                    in_battle
                    and need_shovel
                    and (time.time() - self._battle_started_at) < 14.0
                    and self._cell_swap_attempts_for_level < 4
                    and same_sim >= 0.92
                    and slot_still_ready
                ):
                    incomplete_count += 1
                    logger.warning(
                        "第 %d 关%s (%d行%d列 -> 卡槽#%d) 点击后画面几乎无变化(sim=%.2f)且卡槽未进入冷却，"
                        "疑似开局过场吞点击，暂不标记完成，留待下拍重试（先不喂豆）！",
                        self.current_level,
                        action_tag,
                        task.row + 1,
                        task.col + 1,
                        desired_slot,
                        same_sim,
                    )
                    break

                # 校验 5B：检测“旧植物已铲掉但新植物未种下”（兼容普通沙地与紫瓷砖），检出后最多立刻免铲补种 2 次
                missed_plant = False
                for check_round in range(3):
                    if check_round > 0:
                        # 标记已铲空：无论立即补救还是下拍重试，绝不再重复点铲子
                        self._shoveled_empty_cells.add(cell_key_rc)
                        if self._is_stopped():
                            break
                        if not (after_slot_sat >= min_sat and after_slot_val >= eff_min_val):
                            break
                        logger.warning(
                            "第 %d 关%s (%d行%d列 -> 卡槽#%d) 检出已铲空但未种下"
                            "(det=%.2f, emp=%.2f, sim=%.2f, 卡槽sat=%.0f/val=%.0f)，立刻免铲补种第 %d/2 次！",
                            self.current_level,
                            action_tag,
                            task.row + 1,
                            task.col + 1,
                            desired_slot,
                            det_vs_before,
                            after_emp,
                            same_sim,
                            after_slot_sat,
                            after_slot_val,
                            check_round,
                        )
                        self._last_cell_swap_action_at = time.time()
                        self.adb.tap(sx, sy, delay=False)
                        time.sleep(0.24)
                        self.adb.tap(cx, cy, delay=False)
                        time.sleep(0.50)
                        latest = self.adb.screencap_fast()
                        if in_battle and self._is_level_ending_or_not_battle(latest):
                            aborted_by_level_end = True
                            break
                        after_patch = crop_rect(latest, cell_rect)
                        same_sim = compare_patch_similarity(after_patch, before_patch)
                        det_vs_before = compute_patch_detail_ratio(after_patch, before_patch)
                        after_emp = (
                            self.lineup_manager._compute_empty_similarity(after_patch)
                            if self.lineup_manager._empty_patches
                            else 0.0
                        )
                        after_slot_sat, after_slot_val = measure_seed_slot_hsv(latest, slot_rect)
                        slot_went_cooldown = (before_slot_val - after_slot_val) >= 18.0

                    if need_shovel:
                        if slot_went_cooldown:
                            missed_plant = det_vs_before <= 0.30 and (
                                (not self.lineup_manager._empty_patches) or after_emp >= 0.80
                            )
                        else:
                            missed_plant = (
                                det_vs_before <= min(empty_detail_max, 0.50)
                                or (
                                    bool(self.lineup_manager._empty_patches)
                                    and after_emp >= 0.78
                                    and det_vs_before <= empty_detail_max + 0.08
                                )
                                or (
                                    bool(self.lineup_manager._empty_patches)
                                    and after_emp >= 0.82
                                    and same_sim >= 0.90
                                )
                            )
                    else:
                        missed_plant = (not slot_went_cooldown) and (same_sim >= 0.86) and (det_vs_before <= 1.35)

                    if not missed_plant:
                        if check_round > 0:
                            logger.info(
                                "第 %d 关%s (%d行%d列 -> 卡槽#%d) 免铲补种第 %d 次补救成功！"
                                "(det=%.2f, emp=%.2f, 卡槽val %.0f->%.0f)",
                                self.current_level,
                                action_tag,
                                task.row + 1,
                                task.col + 1,
                                desired_slot,
                                check_round,
                                det_vs_before,
                                after_emp,
                                before_slot_val,
                                after_slot_val,
                            )
                        break

                if aborted_by_level_end:
                    logger.info("第 %d 关补救换植物时检测到关卡已结束/失败，跳过异常帧基准更新", self.current_level)
                    break

                if missed_plant:
                    # 绝不把空草坪保存为新植物基准小图，也不标记 swapped_active，保持严禁提前喂豆
                    self._shoveled_empty_cells.add(cell_key_rc)
                    slot_now_ready = after_slot_sat >= min_sat and after_slot_val >= eff_min_val
                    logger.warning(
                        "第 %d 关%s (%d行%d列 -> 卡槽#%d) 铲空后仍未能种下植物"
                        "(det=%.2f, emp=%.2f, sim=%.2f, 卡槽sat=%.0f/val=%.0f)，已保留原基准不覆盖，下拍免铲继续重试！",
                        self.current_level,
                        action_tag,
                        task.row + 1,
                        task.col + 1,
                        desired_slot,
                        det_vs_before,
                        after_emp,
                        same_sim,
                        after_slot_sat,
                        after_slot_val,
                    )
                    if in_battle and (not slot_now_ready):
                        now_cd = time.time()
                        if self._cell_swap_cooldown_wait_since <= 0:
                            self._cell_swap_cooldown_wait_since = now_cd
                        if now_cd - self._cell_swap_cooldown_wait_since < 45.0:
                            paused_by_cooldown = True
                            break
                    incomplete_count += 1
                    break

                # 确认新植物落地后：若卡槽亮度显著变暗，自动学习动态冷却阈值防止下一格提前铲空
                capped_ready = min(before_slot_val, 185.0)
                if desired_slot not in self._cell_swap_slot_ready_val:
                    self._cell_swap_slot_ready_val[desired_slot] = capped_ready
                else:
                    self._cell_swap_slot_ready_val[desired_slot] = min(
                        self._cell_swap_slot_ready_val[desired_slot], capped_ready
                    )
                base_ready_val = self._cell_swap_slot_ready_val[desired_slot]
                val_drop = base_ready_val - after_slot_val
                if val_drop >= 18.0:
                    learned_min = min(base_ready_val - 14.0, after_slot_val + max(12.0, val_drop * 0.68))
                    if learned_min > self._cell_swap_slot_dynamic_min_val.get(desired_slot, 0.0):
                        self._cell_swap_slot_dynamic_min_val[desired_slot] = learned_min
                        logger.debug(
                            "换植物卡槽 #%d 自动学习动态冷却亮度阈值: ready=%.0f -> cd=%.0f, 阈值=%.0f",
                            desired_slot,
                            base_ready_val,
                            after_slot_val,
                            learned_min,
                        )

            self._shoveled_empty_cells.discard(cell_key_rc)
            if desired_slot > 0:
                logger.info(
                    "第 %d 关极速%s完成：(%d行%d列) %s改种卡槽 #%d (det=%.2f, 卡槽val %.0f->%.0f)",
                    self.current_level,
                    action_tag,
                    task.row + 1,
                    task.col + 1,
                    "已铲旧并" if need_shovel else "免铲直接",
                    desired_slot,
                    det_vs_before,
                    before_slot_val,
                    after_slot_val,
                )
            else:
                logger.info(
                    "第 %d 关极速%s完成：(%d行%d列) 已铲除腾空",
                    self.current_level,
                    action_tag,
                    task.row + 1,
                    task.col + 1,
                )

            self._battle_row_damage_hits.pop(task.row + 1, None)
            self._cell_swap_attempts_for_level = 0
            self._cell_swap_cooldown_wait_since = 0.0
            if mode == "swap":
                is_temp_boss_empty = (task.trigger == "boss" and task.restore_on_other_level and desired_slot == 0)
                should_backup_normal = (
                    task.trigger == "boss"
                    and task.restore_on_other_level
                    and (not task.swapped_active)
                )
                self.lineup_manager.update_single_cell_after_swap(
                    latest,
                    task.row,
                    task.col,
                    desired_slot,
                    record_empty_sample=not is_temp_boss_empty,
                    backup_normal_patch=should_backup_normal,
                )
                if task.trigger == "boss":
                    task.swapped_active = True
                    if (task.row, task.col) not in self._boss_swapped_cells_this_level:
                        self._boss_swapped_cells_this_level.append((task.row, task.col))
                else:
                    # 若同一格存在显式 normal/once 规则完成了改种，同步清除该格 Boss 规则的临时状态标记，避免残留 [当前Boss状态]
                    for peer in self.world_cfg.cell_swaps:
                        if peer is not task and peer.row == task.row and peer.col == task.col and peer.trigger == "boss":
                            peer.swapped_active = False
                    if task.trigger == "once":
                        task.enabled = False
            else:
                self.lineup_manager.update_single_cell_after_swap(
                    latest,
                    task.row,
                    task.col,
                    desired_slot,
                    boss_feed_override=(True if task.restore_boss_feed else None),
                    record_empty_sample=True,
                )
                task.swapped_active = False
                self._warned_missing_restore_slot_cells.discard((task.row, task.col))
            changed_any = True
            executed_count += 1
            if max_items > 0 and executed_count >= max_items and idx_item < len(work_items) - 1:
                paused_by_budget = True
                break

        if executed_count > 0:
            logger.info(
                "第 %d 关极速换植物本轮完成 %d/%d 格（总耗时 %.2fs）%s",
                self.current_level,
                executed_count,
                len(work_items),
                time.time() - burst_started_at,
                "，全部换完即将进入喂豆" if (not paused_by_budget and not paused_by_cooldown and incomplete_count == 0) else "",
            )

        if not paused_by_budget and not paused_by_cooldown:
            if incomplete_count > 0:
                self._cell_swap_attempts_for_level += 1
            max_swap_attempts = 6 if (self.is_boss_level and incomplete_count > 0) else 3
            if (not aborted_by_level_end) and (
                incomplete_count == 0 or not has_shovel or self._cell_swap_attempts_for_level >= max_swap_attempts
            ):
                self._cell_swaps_done_for_level = self.current_level
                if incomplete_count > 0:
                    logger.warning(
                        "第 %d 关场上换植物已达最大重试轮数(%d)，仍有 %d 项未完成，已放行后续战斗流程",
                        self.current_level,
                        max_swap_attempts,
                        incomplete_count,
                    )

        if changed_any:
            if self.lineup_manager.snapshot is not None:
                self.world_cfg.snapshot = self.lineup_manager.snapshot
            self._notify_world_cfg_changed()
        return latest

    def _handle_select_cards(self, frame: np.ndarray) -> None:
        """处理选卡界面：重置单局战斗运行态，按配置点“上次选择”、执行选卡阶段自动换卡，再点“一起摇滚吧”（含 OCR 兜底）。"""
        # 无论是否经过结算页（含手动点下一关、失败重试或重开），进选卡即彻底重置本关补阵/换植物完成态
        self._reset_battle_runtime_state()
        self._replanted_for_level = -1
        self._cell_swaps_done_for_level = -1
        if self.is_boss_level:
            # 进入 Boss 关选卡页说明新一局 Boss 战尚未开始；若存在上次失败/手动重开残留的 swapped_active=True，自动回滚确保必先换 [豆] 格
            self._rollback_boss_swaps_this_level(rollback_all_active=True)
        logger.info(
            "第 %d 关 (%s)：进入选卡界面",
            self.current_level,
            "Boss关" if self.is_boss_level else "普通关",
        )
        should_click_last = (
            True if self.world_cfg is None else bool(self.world_cfg.card_swap_click_last_selection)
        )
        if should_click_last:
            last_hit = self.matcher.match(frame, "btn_last_selection")
            if last_hit is not None:
                self.adb.tap(last_hit.cx, last_hit.cy)
                time.sleep(0.5)
                frame = self.adb.screencap()
            else:
                ocr_last = find_ocr_button(ocr_detect_text_boxes(frame), ("上次选择", "上次阵容"))
                if ocr_last is not None:
                    logger.info("OCR 定位选卡按钮 [%s] -> (%d, %d)", ocr_last.text, ocr_last.cx, ocr_last.cy)
                    self.adb.tap(ocr_last.cx, ocr_last.cy)
                    time.sleep(0.5)
                    frame = self.adb.screencap()
                elif "last_selection" in self.profile.buttons:
                    pt = self.profile.buttons["last_selection"]
                    self.adb.tap(pt.x, pt.y)
                    time.sleep(0.5)
                    frame = self.adb.screencap()

        # 按当前关卡类型执行选卡阶段自动换卡（普通关/Boss关切卡组合）
        frame = self._apply_card_swaps(frame)

        self._tap_template_or_fallback(
            frame,
            ["btn_lets_rock", "btn_start_battle"],
            "lets_rock",
            ocr_keywords=("一起摇滚", "摇滚吧", "开始战斗", "开始挑战", "挑战"),
        )
        time.sleep(1.0)

    def _handle_boss_buff_pick(self, frame: np.ndarray) -> bool:
        """完整闭环处理 Boss 补给选卡全流程，直到真正进入【选择植物卡片 / 布阵 / 战斗】页面。

        覆盖全部 5 个真实流转环节（模板 + RapidOCR 双通道，绝不因漏截某个弹窗图卡死，且严防误花钻石）：
        1. 选卡主页面：按优先级/免费槽位选中 1 张免费卡；
        2. 出现确认按钮：点击第 1 次确认（若误判灰置确认导致画面无变化会自动回退先选免费卡）；
        3. 偶发【已超过上限，是否继续？】弹窗：OCR 精准点小【确认/确定】按钮（严避取消）；
        4. 【你选择的卡】结果展示页：OCR/模板自动完成第 2 次确认；
        5. 识别到进入【选择植物卡片】/【布阵】/【战斗】后立即退出本流程交回主循环。
        """
        # 防误判保护：若当前帧其实仍在战斗/选卡/布阵界面，直接退出且不破坏当前战斗状态与关卡类型
        if (
            self.matcher.match_any(frame, ["btn_pause", "btn_speed_off", "btn_speed_on"]) is not None
            or self.matcher.match(frame, "boss_hp_bar", threshold=min(self.matcher.default_threshold, 0.72)) is not None
        ):
            logger.info("第 %d 关：当前画面已回到战斗界面，跳过补给选卡流", self.current_level)
            return True

        self._reset_battle_runtime_state()
        self._replanted_for_level = -1
        self._cell_swaps_done_for_level = -1
        # 仅在当前确实是计划 Boss 关（如逢 5 关：85/90 关）进入选卡补给时，才标记 Boss 关并回滚上次失败残留的 Boss 换植物态；
        # 打完 Boss 后的普通关（如第 86 关）也会弹出免费补给选卡页，严禁误切 Boss 关或清空 swapped_active 导致普通关不自动恢复原植物！
        if self._is_scheduled_boss_level(self.current_level):
            self.is_boss_level = True
            self._rollback_boss_swaps_this_level(rollback_all_active=True)
        logger.info("第 %d 关：启动 Boss 补给选卡完整流程（自动衔接上限确认与二次确认，直至进入选植物卡界面）", self.current_level)

        cur_frame = frame
        flow_deadline = time.time() + 36.0
        card_selected = False
        confirm_blocked_need_pick = False
        confirm_taps = 0
        idle_ticks = 0

        for step_no in range(1, 17):
            if self._is_stopped() or time.time() > flow_deadline:
                break
            self._mark_expected_screen("Boss补给选卡完整流程")

            # 步骤 0：先检查是否已顺利离开补给流、进入【选择植物卡片 / 布阵 / 战斗】或异常页
            if (
                self.matcher.match_any(cur_frame, ["select_cards_banner", "btn_lets_rock", "btn_last_selection"]) is not None
                or self.matcher.match(cur_frame, "btn_start_battle") is not None
                or self.matcher.match_any(cur_frame, ["btn_pause", "btn_speed_off", "btn_speed_on"]) is not None
                or self.matcher.match(cur_frame, "boss_hp_bar", threshold=min(self.matcher.default_threshold, 0.72)) is not None
                or self.matcher.match_any(cur_frame, ["popup_network", "popup_error", "defeat_banner"]) is not None
            ):
                logger.info("✅ Boss 补给选卡完整流程完成（共 %d 步，确认 %d 次），已进入后续界面", step_no - 1, confirm_taps)
                return True

            boxes = ocr_detect_text_boxes(cur_frame)
            joined_text = " ".join(b.text for b in boxes)
            if boxes:
                logger.debug("[Boss选卡 步%d] OCR 文字: %s", step_no, " | ".join(b.text for b in boxes[:12]))

            # OCR 出口判定：即使未截取选植物卡模板，读到“选择你的植物 / 上次选择 / 一起摇滚”也立即交回主循环
            if any(k in joined_text for k in ("选择你的植物", "清空卡牌", "上次选择", "一起摇滚", "摇滚吧")):
                logger.info("✅ [Boss选卡 步%d] OCR 确认已进入【选择植物卡片】界面，结束补给选卡流", step_no)
                return True
            if "开始战斗" in joined_text and "选择" not in joined_text:
                logger.info("✅ [Boss选卡 步%d] OCR 确认已进入【布阵准备】界面，结束补给选卡流", step_no)
                return True

            # 情况 A（最高优先）：偶发【已超过上限，是否继续？】小确认弹窗（严格排除取消/钻石）
            is_limit_popup = any(
                k in joined_text for k in ("上限", "已满", "超过", "溢出", "是否继续", "无法获得", "已达最大")
            )
            if is_limit_popup:
                small_ok = find_ocr_button(
                    boxes,
                    ("确定", "确认", "继续", "好的", "是"),
                    prefer_lower=True,
                )
                if small_ok is not None:
                    logger.info(
                        "⚠ [Boss选卡 步%d] 检测到【超过上限/是否继续】弹窗，点击小确认 [%s] -> (%d, %d)",
                        step_no,
                        small_ok.text,
                        small_ok.cx,
                        small_ok.cy,
                    )
                    self.adb.tap(small_ok.cx, small_ok.cy, delay=False)
                    card_selected = True
                    confirm_blocked_need_pick = False
                    confirm_taps += 1
                    idle_ticks = 0
                    time.sleep(0.85)
                    cur_frame = self.adb.screencap()
                    continue

            # 情况 B：确认 / 二次确认按钮（选完1张卡后出现的确认按钮 + 展示「你选择的卡」后的 2 次确认按钮）
            tpl_confirm = self.matcher.match_any(cur_frame, ["btn_buff_confirm", "btn_continue"])
            ocr_confirm = find_ocr_button(
                boxes,
                ("确定", "确认", "继续", "领取", "好的", "知道了", "下一步", "完成", "点击任意", "点击继续", "点击屏幕"),
                prefer_lower=True,
            )

            # 区分「当前确实出现可用确认按钮」与「尚未选卡时的置灰假确认按钮」
            confirm_target: Optional[Tuple[int, int, str]] = None
            if not confirm_blocked_need_pick:
                if tpl_confirm is not None:
                    confirm_target = (tpl_confirm.cx, tpl_confirm.cy, f"模板:{tpl_confirm.name}")
                elif ocr_confirm is not None:
                    is_result_stage = (
                        card_selected
                        or confirm_taps > 0
                        or any(k in joined_text for k in ("你选择", "已选择", "恭喜获得", "获得奖励"))
                    )
                    if is_result_stage:
                        confirm_target = (ocr_confirm.cx, ocr_confirm.cy, f"OCR:{ocr_confirm.text}")
                    else:
                        # 首次进入尚未选卡时，检测 OCR 确认按钮周围颜色饱和度，避免误点白字灰底的未激活确认按钮
                        h_img, w_img = cur_frame.shape[:2]
                        pad_r = Rect(
                            x1=max(0, ocr_confirm.rect.x1 - 16),
                            y1=max(0, ocr_confirm.rect.y1 - 10),
                            x2=min(w_img, ocr_confirm.rect.x2 + 16),
                            y2=min(h_img, ocr_confirm.rect.y2 + 10),
                        )
                        sat, val = measure_seed_slot_hsv(cur_frame, pad_r)
                        if sat >= 45.0 and val >= 95.0:
                            confirm_target = (ocr_confirm.cx, ocr_confirm.cy, f"OCR亮起:{ocr_confirm.text}")
                        else:
                            logger.debug(
                                "[Boss选卡 步%d] 忽略未亮起的置灰按钮 [%s] (sat=%.0f/val=%.0f)，先执行选卡",
                                step_no,
                                ocr_confirm.text,
                                sat,
                                val,
                            )

            if confirm_target is not None:
                tx, ty, src_desc = confirm_target
                prev_frame = cur_frame
                logger.info(
                    "✅ [Boss选卡 步%d] 点击确认按钮 (%s) -> (%d, %d) [第 %d 次确认]",
                    step_no,
                    src_desc,
                    tx,
                    ty,
                    confirm_taps + 1,
                )
                self.adb.tap(tx, ty, delay=False)
                time.sleep(0.85)
                next_frame = self.adb.screencap()
                diff = compute_frame_diff_score(prev_frame, next_frame)
                # 自愈：若尚未选卡直接点了确认却发现画面毫无变化，说明必须先选中 1 张卡才能激活确认
                if not card_selected and diff < 3.0:
                    logger.info(
                        "[Boss选卡 步%d] 点击确认后画面无变化 (diff=%.2f)，判定尚未选卡，下一步先选免费补给卡",
                        step_no,
                        diff,
                    )
                    confirm_blocked_need_pick = True
                else:
                    card_selected = True
                    confirm_blocked_need_pick = False
                    confirm_taps += 1
                    idle_ticks = 0
                cur_frame = next_frame
                continue

            # 情况 C：初始选卡页（尚未选卡，或确认被拦截需先选卡）—— 严格只选 1 张免费卡，绝不碰钻石！
            if not card_selected or confirm_blocked_need_pick:
                picked = False
                priority_list: List[str] = list(self.boss_cfg.get("buff_priority", []))
                for tpl_name in priority_list:
                    hit = self.matcher.match(cur_frame, tpl_name)
                    if hit is not None:
                        logger.info("[Boss选卡 步%d] 免费补给命中优先模板 [%s] -> (%d, %d)", step_no, tpl_name, hit.cx, hit.cy)
                        self.adb.tap(hit.cx, hit.cy, delay=False)
                        picked = True
                        break

                if not picked:
                    slot_idx = max(1, int(self.boss_cfg.get("default_buff_slot_index", 1)))
                    if self.profile.buff_slot_rects and slot_idx <= len(self.profile.buff_slot_rects):
                        cx, cy = self.profile.buff_slot_rects[slot_idx - 1].center
                        logger.info("[Boss选卡 步%d] 使用校准的免费补给槽 #%d -> (%d, %d)", step_no, slot_idx, cx, cy)
                        self.adb.tap(cx, cy, delay=False)
                        picked = True

                if not picked:
                    # OCR 免费卡兜底：若用户尚未校准 buff_slot_rects，仅允许点带“免费”字样且远离“钻石”的选项
                    free_box = find_ocr_button(boxes, ("免费",), max_text_len=16, prefer_lower=False)
                    if free_box is not None:
                        pick_y = max(40, free_box.cy - 40)
                        logger.info(
                            "[Boss选卡 步%d] OCR 定位免费补给项 [%s] -> 点击卡片 (%d, %d)",
                            step_no,
                            free_box.text,
                            free_box.cx,
                            pick_y,
                        )
                        self.adb.tap(free_box.cx, pick_y, delay=False)
                        picked = True

                if not picked:
                    return self._pause_and_alert(
                        title="Boss 抽卡界面的免费选项坐标未配置",
                        detail="检测到 Boss 补给界面，但未匹配到补给模板、未校准 buff_slot_rects 且 OCR 未找到免费项，已暂停防误点钻石。",
                        alert_key="boss_buff_unconfigured",
                        try_pause_game=False,
                    )

                card_selected = True
                confirm_blocked_need_pick = False
                self._boss_buff_picked_level = self.current_level
                idle_ticks = 0
                time.sleep(0.75)
                cur_frame = self.adb.screencap()
                continue

            # 情况 D：结果展示页过渡动画或艺术字按钮未检出时的安全兜底
            idle_ticks += 1
            if idle_ticks == 2 and "buff_confirm" in self.profile.buttons:
                pt = self.profile.buttons["buff_confirm"]
                logger.info("[Boss选卡 步%d] 等待结果页无新按钮，补点校准确认位 -> (%d, %d)", step_no, pt.x, pt.y)
                self.adb.tap(pt.x, pt.y, delay=False)
                confirm_taps += 1
                time.sleep(0.85)
                cur_frame = self.adb.screencap()
                continue
            if idle_ticks == 3 and confirm_taps >= 1 and not any(bad in joined_text for bad in ("钻", "购买", "充值", "支付")):
                # 已完成选卡且已点过至少 1 次确认，且画面无任何付费文字时，安全轻点画面中下方跳过“你选择的卡”展示页
                safe_x = self.profile.screen_width // 2
                safe_y = int(self.profile.screen_height * 0.84)
                logger.info("[Boss选卡 步%d] 结果展示页无文字按钮，安全轻点中下方 (%d, %d) 继续", step_no, safe_x, safe_y)
                self.adb.tap(safe_x, safe_y, delay=False)
                time.sleep(0.85)
                cur_frame = self.adb.screencap()
                continue
            if idle_ticks >= 5:
                logger.warning(
                    "[Boss选卡 步%d] 连续未识别到后续按钮（当前画面文字: %s），退回主循环继续监控",
                    step_no,
                    joined_text or "无",
                )
                break

            time.sleep(0.7)
            cur_frame = self.adb.screencap()

        return True

    def _handle_prepare_lawn(self, frame: np.ndarray) -> bool:
        """处理静态布阵阶段：执行局间自动补阵与熔断检查，通过后点击“开始战斗”。"""
        logger.info(
            "第 %d 关 (%s)：进入布阵准备阶段",
            self.current_level,
            "Boss关" if self.is_boss_level else "普通关",
        )

        # 步骤 0：若本世界由共享底图新建尚未采样基准小图，静默采样当前画面
        just_bootstrapped = self._ensure_visual_baselines(frame)
        if just_bootstrapped:
            self._replanted_for_level = self.current_level

        # 步骤 0.5：先执行本关场上换植物任务（铲旧种新，[豆]格优先），避免与补阵冲突
        frame = self._run_cell_swaps(frame, in_battle=False)

        # 步骤 1：每关仅执行一次完整自动补阵巡检（Boss 关按需仅补指定列，其余列等回普通关再补）
        if self._replanted_for_level != self.current_level:
            report = self.lineup_manager.inspect_and_replant(is_boss_level=self.is_boss_level)
            if not report.ok:
                title = "阵型大面积受损（触发补阵熔断）" if report.fused else "自动补阵失败，需要人工处理"
                return self._pause_and_alert(
                    title=title,
                    detail=report.format_summary(),
                    alert_key=f"replant_fail_{self.current_level}",
                    try_pause_game=False,
                )

            if report.replanted:
                logger.info("第 %d 关自动补阵完成: %s", self.current_level, report.format_summary())
            self._replanted_for_level = self.current_level

        # 步骤 2：重置单局运行态并记录开战前小推车基线，再点击“开始战斗”
        latest_frame = self.adb.screencap()
        self._reset_battle_runtime_state()
        self._battle_initial_mowers = self.lineup_manager.check_alive_lawnmowers(latest_frame)
        self._mowers_baseline_locked = True
        self._battle_started_at = time.time()

        self._tap_template_or_fallback(latest_frame, ["btn_start_battle"], "start_battle")
        time.sleep(1.0)
        return True

    def _get_power_lily_slots(self) -> List[int]:
        """解析当前生效的能量花卡槽编号列表（优先读取采阵快照标记，未标记时回退全局配置）。"""
        fallback: List[int] = []
        raw_slots = self.boss_cfg.get("power_lily_slots", [])
        if isinstance(raw_slots, list):
            for s in raw_slots:
                try:
                    idx = int(s)
                    if idx >= 1 and idx not in fallback:
                        fallback.append(idx)
                except (TypeError, ValueError):
                    continue
        # 兼容单数字配置项 boss.power_lily_slot
        single_slot = self.boss_cfg.get("power_lily_slot")
        if single_slot is not None and str(single_slot).strip().isdigit():
            idx = int(single_slot)
            if idx >= 1 and idx not in fallback:
                fallback.append(idx)

        snapshot = self.lineup_manager.snapshot
        if self.world_cfg is not None and snapshot is not None:
            # 可视化世界配置模式下严格以面板勾选的能量花卡槽为准（全部取消时不回退 config.yaml 旧配置）
            return snapshot.get_power_lily_slots(fallback_slots=[])
        if snapshot is not None:
            return snapshot.get_power_lily_slots(fallback_slots=fallback)
        return fallback

    def _parse_normal_feed_ranges(self) -> List[Tuple[float, float]]:
        """解析普通关允许喂豆的顶部进度条区间列表（兼容单区间 [50, 95] 与多区间 [[35, 55], [75, 95]]）。"""
        raw = self.normal_feed_cfg.get("progress_ranges", [[50, 95]])
        if not isinstance(raw, list) or not raw:
            return []

        # 兼容单层写法的 [start, end]
        if len(raw) == 2 and all(isinstance(v, (int, float)) for v in raw):
            lo, hi = float(raw[0]), float(raw[1])
            return [(min(lo, hi), max(lo, hi))]

        result: List[Tuple[float, float]] = []
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                try:
                    lo, hi = float(item[0]), float(item[1])
                    result.append((min(lo, hi), max(lo, hi)))
                except (TypeError, ValueError):
                    continue
        return result

    def _read_stable_progress_percent(self, frame: np.ndarray) -> Optional[float]:
        """带防倒退与离谱跳变过滤的顶部进度条读取（单关进度单调递增，抗遮挡掉零与单帧误跳）。"""
        direction = str(self.normal_feed_cfg.get("progress_direction", "right_to_left"))
        raw_pct = read_level_progress_percent(frame, self.profile.progress_bar_rect, direction=direction)
        self._last_raw_progress = raw_pct
        if raw_pct is None:
            return None

        prev = self._last_stable_progress
        if prev is None:
            # 首次读数：若出现超过 25% 的较高值，要求连续 2 帧接近才确认，防止开局遮挡或特效误锁高值
            if raw_pct > 25.0:
                if self._pending_progress_spike is not None and abs(raw_pct - self._pending_progress_spike) <= 15.0:
                    self._last_stable_progress = min(raw_pct, self._pending_progress_spike)
                    self._pending_progress_spike = None
                    return self._last_stable_progress
                self._pending_progress_spike = raw_pct
                return None
            self._last_stable_progress = raw_pct
            return raw_pct

        # 单关内波次进度严格单调不减（仅在新关/重开重置）：遇大波横幅/旗帜遮挡读出 3.5%/5.7% 时始终保持 prev，
        # 彻底杜绝 99.1% 倒退回 3.5% 绕过 >=92% 停补能量花保护
        if raw_pct < prev:
            self._progress_drop_streak += 1
            logger.debug(
                "进度条疑似遮挡回落 %.1f%% -> %.1f%%（保持单调高水位，连续 %d 帧）",
                prev,
                raw_pct,
                self._progress_drop_streak,
            )
            return prev
        self._progress_drop_streak = 0

        # 过滤极端单帧暴涨（对 > 30% 的离谱突跳要求连续 2 帧确认防误喂）
        if raw_pct - prev > 30.0:
            if self._pending_progress_spike is not None and abs(raw_pct - self._pending_progress_spike) <= 18.0:
                self._last_stable_progress = min(raw_pct, self._pending_progress_spike)
                self._pending_progress_spike = None
                return self._last_stable_progress
            self._pending_progress_spike = raw_pct
            logger.debug("进度条单帧突跳 %.1f%% -> %.1f%%，等待下帧复核防误喂", prev, raw_pct)
            return prev

        self._pending_progress_spike = None
        self._last_stable_progress = max(prev, raw_pct)
        return self._last_stable_progress

    def _is_level_ending_or_not_battle(self, frame: np.ndarray) -> bool:
        """快速判断当前画面是否已出现过关结算/失败/选卡，或暂停图标已消失（过关动画阶段），用于立即中止补豆与收豆。"""
        if frame is None or frame.size == 0:
            return True
        if self.matcher.match_any(
            frame,
            [
                "btn_next_level",
                "btn_continue",
                "defeat_banner",
                "btn_retry_endless",
                "all_clear_banner",
                "boss_buff_banner",
                "btn_buff_confirm",
                "select_cards_banner",
                "btn_lets_rock",
            ],
        ) is not None:
            return True
        # 若已截取战斗界面标志模板但本帧全部消失，说明已进入过关动画/钱袋/切屏，绝不再种能量花拖慢节奏
        has_battle_tpl = any(
            self.matcher.has_template(n) for n in ("btn_pause", "btn_speed_off", "btn_speed_on", "boss_hp_bar")
        )
        if has_battle_tpl:
            in_battle_ui = (
                self.matcher.match_any(frame, ["btn_pause", "btn_speed_off", "btn_speed_on"]) is not None
                or self.matcher.match(frame, "boss_hp_bar", threshold=min(self.matcher.default_threshold, 0.72)) is not None
            )
            if not in_battle_ui:
                return True
        return False

    def _update_boss_hp_status(
        self,
        frame: np.ndarray,
        boss_bar_hit: Optional[MatchResult] = None,
    ) -> bool:
        """实时追踪 Boss 血条剩余填充率与左侧静态锚点，确认血条清空或整体消失后锁存本关停喂状态。

        返回 True 表示已确认 Boss 血条清空/消失（应停止喂豆）；False 表示 Boss 仍存活或尚未锁定血条。
        """
        if not self.is_boss_level:
            return False
        if not bool(self.boss_cfg.get("stop_feed_on_boss_hp_empty", True)):
            return False
        if self._boss_hp_depleted:
            return True
        if frame is None or frame.size == 0:
            return False

        now = time.time()

        # 步骤 1：尚未锁定本局 Boss 血条区域时，结合 boss_hp_bar 模板（或标准顶部 HUD 带）定位并校验活体血柱
        if self._boss_hp_bar_rect is None:
            hit = boss_bar_hit
            if hit is None and self.matcher.has_template("boss_hp_bar"):
                hit = self.matcher.match(frame, "boss_hp_bar", threshold=0.62)
            layout = detect_boss_hp_bar_layout(frame, hit.rect if hit is not None else None)
            if layout is None:
                return False
            bar_rect, anchor_rect = layout
            metrics = measure_boss_hp_bar(frame, bar_rect)
            # 仅在明确检出有效彩色血柱（整体>=15% 且左端血头>=35%）后才锁定，确保绝不误锁空白背景
            if metrics is None or metrics["fill_ratio"] < 0.15 or metrics["head_fill_ratio"] < 0.35:
                return False
            self._boss_hp_bar_rect = bar_rect
            self._boss_hp_anchor_rect = anchor_rect
            self._boss_hp_anchor_patch = crop_rect(frame, anchor_rect)
            self._boss_hp_peak_fill = metrics["fill_ratio"]
            self._boss_hp_last_fill = metrics["fill_ratio"]
            logger.info(
                "第 %d 关 (Boss关) 已自动锁定 Boss 血条区域 (%d,%d)-(%d,%d) | 初始填充=%.1f%% (头部=%.1f%%)，血条清空后将自动停喂",
                self.current_level,
                bar_rect.x1,
                bar_rect.y1,
                bar_rect.x2,
                bar_rect.y2,
                metrics["fill_ratio"] * 100.0,
                metrics["head_fill_ratio"] * 100.0,
            )
            return False

        # 步骤 2：每拍监测已锁定血条的填充率、左端残留血头、暗槽占比与静态骷髅锚点相似度
        metrics = measure_boss_hp_bar(frame, self._boss_hp_bar_rect)
        if metrics is None:
            return False
        fill_ratio = metrics["fill_ratio"]
        head_fill = metrics["head_fill_ratio"]
        dark_ratio = metrics["dark_ratio"]
        self._boss_hp_last_fill = fill_ratio
        if fill_ratio > self._boss_hp_peak_fill:
            self._boss_hp_peak_fill = fill_ratio

        anchor_sim = 1.0
        if self._boss_hp_anchor_rect is not None and self._boss_hp_anchor_patch is not None:
            cur_anchor = crop_rect(frame, self._boss_hp_anchor_rect)
            anchor_sim = compare_patch_similarity(cur_anchor, self._boss_hp_anchor_patch)

        # 路径 1：血条仍在屏幕上，但彩色血柱已扣减至见底（整条<=2.5% 且左端头部<=6% 且暗槽>=45%，抗单帧受击白闪）
        is_empty_trough = (fill_ratio <= 0.025) and (head_fill <= 0.06) and (dark_ratio >= 0.45)
        if is_empty_trough:
            self._boss_hp_empty_hits += 1
            self._boss_hp_gone_hits = 0
            logger.info(
                "第 %d 关 (Boss关) 疑似 Boss 血条清空 (fill=%.1f%%, 头部=%.1f%%, 暗槽=%.1f%%, 锚点=%.2f) | 连续确认=%d/2",
                self.current_level,
                fill_ratio * 100.0,
                head_fill * 100.0,
                dark_ratio * 100.0,
                anchor_sim,
                self._boss_hp_empty_hits,
            )
            if self._boss_hp_empty_hits >= 2:
                self._boss_hp_depleted = True
                logger.info(
                    "第 %d 关 (Boss关) 已确认 Boss 血条清空 (fill=%.1f%%, 头部=%.1f%%, 暗槽=%.1f%%)，本关停止继续喂豆！",
                    self.current_level,
                    fill_ratio * 100.0,
                    head_fill * 100.0,
                    dark_ratio * 100.0,
                )
                return True
            return False

        # 路径 2：Boss 被击杀后整个顶部血条与骷髅头 HUD 整体消失（锚点相似度骤降且模板消失，至少进战 10s 或已喂过豆防开局闪烁）
        tpl_still_visible = False
        if boss_bar_hit is not None:
            tpl_still_visible = True
        elif self.matcher.has_template("boss_hp_bar"):
            tpl_still_visible = self.matcher.match(frame, "boss_hp_bar", threshold=0.58) is not None

        elapsed_battle = (now - self._battle_started_at) if self._battle_started_at > 0 else 0.0
        is_hud_gone = (
            (not tpl_still_visible)
            and (elapsed_battle >= 10.0 or self._boss_feeds_this_level >= 1)
            and (anchor_sim < 0.48)
            and (head_fill <= 0.35 or anchor_sim < 0.40)
        )
        if is_hud_gone:
            self._boss_hp_gone_hits += 1
            self._boss_hp_empty_hits = 0
            logger.info(
                "第 %d 关 (Boss关) 疑似 Boss 血条整体消失 (锚点=%.2f, fill=%.1f%%, 头部=%.1f%%) | 连续确认=%d/3",
                self.current_level,
                anchor_sim,
                fill_ratio * 100.0,
                head_fill * 100.0,
                self._boss_hp_gone_hits,
            )
            if self._boss_hp_gone_hits >= 3:
                self._boss_hp_depleted = True
                logger.info(
                    "第 %d 关 (Boss关) 已确认 Boss 血条整体消失 (锚点=%.2f)，判定 Boss 已击杀，本关停止继续喂豆！",
                    self.current_level,
                    anchor_sim,
                )
                return True
            return False

        # Boss 血条仍明显存活：清零疑似计数，并低频记录血量变化供调试追踪
        self._boss_hp_empty_hits = 0
        self._boss_hp_gone_hits = 0
        if now - self._last_boss_hp_log_at >= 12.0:
            self._last_boss_hp_log_at = now
            logger.debug(
                "第 %d 关 Boss 血条追踪: fill=%.1f%% (峰值=%.1f%%, 头部=%.1f%%, 暗槽=%.1f%%, 锚点=%.2f)",
                self.current_level,
                fill_ratio * 100.0,
                self._boss_hp_peak_fill * 100.0,
                head_fill * 100.0,
                dark_ratio * 100.0,
                anchor_sim,
            )
        return False

    def _try_feed_plant_food(self, frame: np.ndarray) -> bool:
        """统一处理 Boss 关与普通关的独立喂豆时机，并在每次喂豆后实测校验豆数是否真正减少。

        - Boss 关：独立进战延迟（默认 2.0s），可一进战优先先喂豆；
        - 普通关：独立进战延迟（默认 5.0s）+ 顶部进度条多区域独立计数触发；
        - 喂豆后复检豆槽颗数：未减少则取消手中豆、不计已喂次数，自动尝试备选 [豆] 格，并可自动补种被吃掉的 [豆] 植物。
        """
        now = time.time()
        if now < self._next_feed_try_at:
            return False
        if self._is_level_ending_or_not_battle(frame):
            return False

        progress_note = ""
        matched_range_idx = -1

        # 步骤 1：区分 Boss 关与普通关各自的独立喂豆时机与上限控制
        if self.is_boss_level:
            if not bool(self.boss_cfg.get("auto_feed_plant_food", True)):
                return False
            # Boss 血条已确认清空/消失（或刚检出疑似清空等待下帧复核）时立即停喂，避免 Boss 爆炸/过关动画期浪费豆
            if bool(self.boss_cfg.get("stop_feed_on_boss_hp_empty", True)):
                if self._boss_hp_depleted or self._boss_hp_empty_hits > 0 or self._boss_hp_gone_hits > 0:
                    return False
            boss_start_delay = float(self.boss_cfg.get("boss_feed_start_delay_sec", 2.0))
            if now - self._battle_started_at < boss_start_delay:
                return False
            max_feeds = int(self.boss_cfg.get("boss_max_feeds_per_level", 0))
            if max_feeds > 0 and self._boss_feeds_this_level >= max_feeds:
                return False
            interval = float(self.boss_cfg.get("feed_interval_sec", 4.5))
            if now - self._last_feed_at < interval:
                return False
            min_keep_beans = max(0, int(self.boss_cfg.get("boss_min_keep_beans", 0)))
        else:
            if not bool(self.normal_feed_cfg.get("enabled", False)):
                return False
            # 普通关使用独立开局延迟（默认 5.0s，与 Boss 关完全分开）
            default_norm_delay = float(self.lineup_cfg.get("battle_start_replant_delay_sec", 5.0))
            start_delay = float(self.normal_feed_cfg.get("start_delay_sec", default_norm_delay))
            if now - self._battle_started_at < start_delay:
                return False

            max_feeds = int(self.normal_feed_cfg.get("max_feeds_per_level", 0))
            if max_feeds > 0 and self._normal_feeds_this_level >= max_feeds:
                return False
            interval = float(self.normal_feed_cfg.get("feed_interval_sec", 8.0))
            if now - self._last_feed_at < interval:
                return False

            ranges = sorted(self._parse_normal_feed_ranges(), key=lambda r: (r[0], r[1]))
            if not ranges:
                return False

            if self.profile.progress_bar_rect is None:
                if not self._warned_no_progress_bar:
                    self._warned_no_progress_bar = True
                    logger.warning(
                        "已开启普通关按进度条喂豆，但尚未框选顶部进度条！请在界面点【校准顶部进度条】完成框选。"
                    )
                return False

            pct = self._read_stable_progress_percent(frame)
            if pct is None:
                return False

            # 每个区域独立限制喂豆次数（默认 1 次，到达区域1喂1次后自动等待进入区域2再喂）
            feeds_per_range = max(0, int(self.normal_feed_cfg.get("feeds_per_range", 1)))
            matched_range: Optional[Tuple[float, float]] = None
            for idx, (lo, hi) in enumerate(ranges):
                if lo <= pct <= hi:
                    used_in_range = self._normal_range_feed_counts.get(idx, 0)
                    if feeds_per_range == 0 or used_in_range < feeds_per_range:
                        matched_range_idx = idx
                        matched_range = (lo, hi)
                        break

            confirm_needed = max(1, int(self.normal_feed_cfg.get("progress_confirm_frames", 2)))
            if matched_range is not None:
                if matched_range_idx == self._last_matched_range_idx:
                    self._progress_range_hits += 1
                else:
                    self._last_matched_range_idx = matched_range_idx
                    self._progress_range_hits = 1
            else:
                self._last_matched_range_idx = -1
                self._progress_range_hits = 0

            progress_jumped = (
                self._last_logged_progress is None or abs(pct - self._last_logged_progress) >= 10.0
            )
            if (now - self._last_progress_log_at >= 5.0) or progress_jumped or (matched_range is not None):
                self._last_progress_log_at = now
                self._last_logged_progress = pct
                raw_txt = f"{self._last_raw_progress:.1f}%" if self._last_raw_progress is not None else "N/A"
                zone_brief = ", ".join(
                    f"区{i + 1}[{lo:.0f}%~{hi:.0f}%:{self._normal_range_feed_counts.get(i, 0)}/{feeds_per_range or '∞'}]"
                    for i, (lo, hi) in enumerate(ranges)
                )
                logger.info(
                    "第 %d 关 (普通关) 波次进度: %.1f%% (原始=%s) | 喂豆区域: %s | 命中=%d/%d | 本关总喂=%d/%s",
                    self.current_level,
                    pct,
                    raw_txt,
                    zone_brief,
                    self._progress_range_hits,
                    confirm_needed,
                    self._normal_feeds_this_level,
                    str(max_feeds) if max_feeds > 0 else "不限",
                )
            if matched_range is None or self._progress_range_hits < confirm_needed:
                return False

            min_keep_beans = max(0, int(self.normal_feed_cfg.get("min_keep_beans", 0)))
            next_zone_cnt = self._normal_range_feed_counts.get(matched_range_idx, 0) + 1
            progress_note = (
                f" [区域#{matched_range_idx + 1} {matched_range[0]:.0f}%~{matched_range[1]:.0f}% "
                f"| 进度 {pct:.1f}% | 该区第{next_zone_cnt}/{feeds_per_range or '∞'}次]"
            )

        # 步骤 2：按 Boss 关 / 普通关解析喂豆目标格（支持普通关复用 Boss 格或单独标定）
        snapshot = self.lineup_manager.snapshot
        if snapshot is None:
            feed_cells: List[Tuple[int, int]] = []
        elif self.is_boss_level:
            feed_cells = snapshot.get_boss_feed_cells()
        else:
            use_boss = bool(self.normal_feed_cfg.get("use_boss_feed_cells", True))
            feed_cells = snapshot.get_normal_feed_cells(use_boss_fallback=use_boss)

        if not feed_cells:
            if not self._warned_no_boss_target:
                self._warned_no_boss_target = True
                logger.warning("当前需要自动喂豆（第 %d 关），但未标记任何喂豆目标格！", self.current_level)
                self.notifier.send_text(
                    title="未设置喂豆目标格",
                    content=f"当前第 {self.current_level} 关触发自动喂豆，但尚未标记任何喂豆目标格，脚本跳过自动喂豆。",
                    alert_key="missing_boss_feed_cell",
                )
            return False

        # 纵深防御硬锁：Boss 关只要还有任意待执行的场上换植物任务，严禁提前喂豆，必须全部极速换完后再喂豆
        if self.is_boss_level and self.world_cfg is not None and self.world_cfg.cell_swaps and self._cell_swaps_done_for_level != self.current_level:
            pending_items_now, _ = self._get_cell_swap_work_items(emit_warnings=False)
            if pending_items_now:
                logger.info(
                    "Boss 关仍有 %d 项待换植物 %s 未完成，本拍严禁提前喂豆，优先极速换完再喂豆",
                    len(pending_items_now),
                    [(t.row + 1, t.col + 1) for _, t, _ in pending_items_now],
                )
                return False

        if not self.profile.plant_food_rects:
            if not self._warned_no_pf_rects:
                self._warned_no_pf_rects = True
                logger.warning("当前设备 Profile 未校准底部能量豆槽（plant_food_rects 为空），无法检测与自动喂豆！")
                self.notifier.send_text(
                    title="未校准底部能量豆槽",
                    content=f"当前第 {self.current_level} 关需要自动喂豆，但设备 Profile [{self.profile.name}] 未校准底部能量豆槽，无法自动喂豆。",
                    alert_key="missing_pf_rects",
                )
            return False

        # 步骤 3：检测底部亮绿可用能量豆数量
        green_threshold = float(self.boss_cfg.get("plant_food_green_ratio_threshold", 0.12))
        ratios = measure_plant_food_ratios(frame, self.profile.plant_food_rects)
        ready_pf_rects = [
            rect for rect, ratio in zip(self.profile.plant_food_rects, ratios) if ratio >= green_threshold
        ]
        before_beans = len(ready_pf_rects)
        self._last_pf_count = before_beans
        if before_beans <= min_keep_beans:
            if self.is_boss_level and now - self._last_pf_diag_log_at >= 12.0:
                self._last_pf_diag_log_at = now
                logger.info(
                    "Boss 关喂豆检测：未识别到亮绿能量豆 (阈值=%.2f, 各槽绿占比=%s, 喂豆格=%s)",
                    green_threshold,
                    ratios,
                    [(r + 1, c + 1) for r, c in feed_cells],
                )
            return False

        # 步骤 4：依次尝试喂豆目标格并在喂后实测豆数是否减少（失败时取消手中豆、切备选格、必要时自动补种被吃的 [豆] 植物）
        mode = str(self.boss_cfg.get("feed_action_mode", "tap")).lower()
        replant_eaten_target = bool(self.boss_cfg.get("replant_eaten_feed_target", True))
        stage_tag = "Boss 关" if self.is_boss_level else "普通关"
        start_idx = self._feed_target_cursor % len(feed_cells)
        cur_frame = frame
        max_fail_seen = 0

        for step in range(len(feed_cells)):
            if self._is_stopped():
                return False
            cand_idx = (start_idx + step) % len(feed_cells)
            row, col = feed_cells[cand_idx]
            cur_ready_rects = get_ready_plant_food_rects(cur_frame, self.profile.plant_food_rects, green_threshold)
            cur_before_beans = len(cur_ready_rects)
            self._last_pf_count = cur_before_beans
            if cur_before_beans <= min_keep_beans:
                return False

            pf_rect = cur_ready_rects[0]
            pf_cx, pf_cy = pf_rect.center
            target_cx, target_cy = self.profile.get_cell_rect(row, col).center

            # 记录本拍喂豆已实际操作屏幕，防止喂豆失败取消/补种后同拍拿过期帧叠加触发能量花补豆
            self._last_feed_action_at = time.time()
            if mode == "drag":
                self.adb.swipe(pf_cx, pf_cy, target_cx, target_cy, duration_ms=260, delay=False)
            else:
                self.adb.tap(pf_cx, pf_cy, delay=False)
                time.sleep(0.16)
                self.adb.tap(target_cx, target_cy, delay=False)

            # 等待 0.38s 复查底部豆数：喂到活植物上豆槽会瞬间变暗 -1；喂到空地/过场/大招中则豆数不变
            time.sleep(0.38)
            verify_frame = self.adb.screencap()
            if self._is_level_ending_or_not_battle(verify_frame):
                return False

            after_beans = len(get_ready_plant_food_rects(verify_frame, self.profile.plant_food_rects, green_threshold))
            self._last_pf_count = after_beans

            if after_beans < cur_before_beans:
                # 实测确认豆数减少 -> 真正喂豆成功，才记入次数并进入喂豆冷却
                self._feed_target_cursor = (cand_idx + 1) % len(feed_cells)
                self._feed_cell_fail_counts[(row, col)] = 0
                if self.is_boss_level:
                    self._boss_feeds_this_level += 1
                    feed_no = self._boss_feeds_this_level
                else:
                    self._normal_feeds_this_level += 1
                    if matched_range_idx >= 0:
                        self._normal_range_feed_counts[matched_range_idx] = (
                            self._normal_range_feed_counts.get(matched_range_idx, 0) + 1
                        )
                    feed_no = self._normal_feeds_this_level
                self._last_feed_at = time.time()
                self._next_feed_try_at = self._last_feed_at + interval
                logger.info(
                    "%s确认喂豆成功%s（第 %d 次，豆数 %d -> %d 颗）-> (%d行%d列)",
                    stage_tag,
                    progress_note,
                    feed_no,
                    cur_before_beans,
                    after_beans,
                    row + 1,
                    col + 1,
                )
                return True

            # 喂豆未生效：先点回豆槽取消手中选中的能量豆，防止影响后续点击或乱喂其他植物
            if mode != "drag":
                self.adb.tap(pf_cx, pf_cy, delay=False)
                time.sleep(0.12)
            fail_cnt = self._feed_cell_fail_counts.get((row, col), 0) + 1
            self._feed_cell_fail_counts[(row, col)] = fail_cnt
            max_fail_seen = max(max_fail_seen, fail_cnt)
            logger.warning(
                "%s喂豆未生效 (%d行%d列)：豆数未减少 (%d -> %d)，疑似该格植物被吃空/大招中/开局过场（连续第 %d 次，未计入已喂次数）",
                stage_tag,
                row + 1,
                col + 1,
                cur_before_beans,
                after_beans,
                fail_cnt,
            )

            # 若开启「被吃自动补种喂豆植物」且该格已绑定卡槽，检测疑似被吃空时立刻尝试补回植物
            cur_frame = verify_frame
            if replant_eaten_target and snapshot is not None:
                spec = snapshot.cells.get(f"{row},{col}")
                if spec is not None and spec.slot_indices:
                    cell_missing_now = False
                    ref_patch = self.lineup_manager._cell_patches.get(f"{row},{col}")
                    if ref_patch is not None:
                        cur_patch = crop_rect(verify_frame, self.profile.get_cell_rect(row, col))
                        c_sim = compare_patch_similarity(cur_patch, ref_patch)
                        c_emp = self.lineup_manager._compute_empty_similarity(cur_patch)
                        from src.vision import compute_patch_detail_ratio

                        c_det = compute_patch_detail_ratio(cur_patch, ref_patch)
                        cell_missing_now = self.lineup_manager._is_patch_missing(c_sim, c_emp, c_det)
                    if cell_missing_now or fail_cnt >= 2:
                        rep_status, rep_reason, cur_frame = self.lineup_manager.try_replant_cell_once(
                            verify_frame, spec, in_battle=True
                        )
                        if rep_status == "ok":
                            logger.info(
                                "%s已自动补种被吃掉的喂豆目标格 (%d行%d列，卡槽 %s)，下轮将立即喂豆",
                                stage_tag,
                                row + 1,
                                col + 1,
                                spec.slot_indices,
                            )
                            self._feed_cell_fail_counts[(row, col)] = 0
                        else:
                            logger.info(
                                "%s尝试补种喂豆目标格 (%d行%d列) 未立即可用: %s",
                                stage_tag,
                                row + 1,
                                col + 1,
                                rep_reason,
                            )

        # 本轮所有候选 [豆] 格均未喂成功：不计已喂次数，短退避（1.8s ~ 4.5s）后快速重试
        retry_wait = min(4.5, 1.3 + 0.5 * max_fail_seen)
        self._next_feed_try_at = time.time() + retry_wait
        return False

    def _try_switch_to_1x_speed(self, frame: np.ndarray, reason: str) -> Tuple[bool, np.ndarray]:
        """将游戏当前二倍速切换回 1 倍速（有 btn_speed_on 直接匹配；无此模板时复用已记忆变速键坐标并验证 btn_speed_off 恢复）。

        返回 (是否确认由 2x 切回 1x, 最新画面帧)。
        """
        # 路径 1：存在 btn_speed_on 模板时直接匹配点击
        if self.matcher.has_template("btn_speed_on"):
            speed_on_hit = self.matcher.match(frame, "btn_speed_on")
            if speed_on_hit is None:
                return False, frame
            self._speed_btn_pt = (speed_on_hit.cx, speed_on_hit.cy)
            logger.info("%s：命中 btn_speed_on (%d, %d)，切换回 1 倍速", reason, speed_on_hit.cx, speed_on_hit.cy)
            self.adb.tap(speed_on_hit.cx, speed_on_hit.cy, delay=False)
            time.sleep(0.30)
            return True, self.adb.screencap_fast()

        # 路径 2：无 btn_speed_on 模板但有 btn_speed_off 模板（二倍速开/关按钮坐标完全一致）
        if not self.matcher.has_template("btn_speed_off"):
            return False, frame

        # 若当前已能匹配到 btn_speed_off，顺手记忆其坐标并确认当前已是 1 倍速，无需点击
        off_now = self.matcher.match(frame, "btn_speed_off")
        if off_now is not None:
            self._speed_btn_pt = (off_now.cx, off_now.cy)
            return False, frame

        # 优先复用会话中已记忆的变速按钮坐标，其次回退到 profile.buttons['speed_up']
        target_pt: Optional[Tuple[int, int]] = self._speed_btn_pt
        if target_pt is None and "speed_up" in self.profile.buttons:
            pt = self.profile.buttons["speed_up"]
            target_pt = (pt.x, pt.y)
        if target_pt is None:
            return False, frame

        # 安全校验：仅在正常战斗 HUD（暂停键可见且未进入过关/弹窗）下复用坐标点击，杜绝过场误点
        if self._is_level_ending_or_not_battle(frame):
            return False, frame
        if self.matcher.has_template("btn_pause") and self.matcher.match(frame, "btn_pause") is None:
            return False, frame

        self.adb.tap(target_pt[0], target_pt[1], delay=False)
        time.sleep(0.30)
        new_frame = self.adb.screencap_fast()
        off_after = self.matcher.match(new_frame, "btn_speed_off")
        if off_after is not None:
            self._speed_btn_pt = (off_after.cx, off_after.cy)
            logger.info(
                "%s：免 btn_speed_on 复用加速键坐标 (%d, %d) 切回 1 倍速成功（已确认 btn_speed_off 恢复）",
                reason,
                off_after.cx,
                off_after.cy,
            )
            return True, new_frame

        logger.debug("%s：点击记忆加速键坐标 (%d, %d) 后未检出 btn_speed_off，未确认切回 1 倍速", reason, target_pt[0], target_pt[1])
        return False, new_frame

    def _try_use_power_lily(self, frame: np.ndarray) -> np.ndarray:
        """在战斗中自动使用能量花补充能量豆：支持开关与起补豆数设置，并在关卡临近结束时自动停补防拖慢。"""
        if not bool(self.boss_cfg.get("enable_power_lily", True)):
            return frame

        # 过关防拖慢保护 1：若本帧已出现结算/暂停图标消失（过关动画阶段），立即跳过不检测也不种花
        if self._is_level_ending_or_not_battle(frame):
            return frame

        # 过关防拖慢保护 2：普通关进度条达到末段（默认 >= 92%）说明即将过关，不再种能量花浪费卡牌与时间
        if not self.is_boss_level:
            stop_pct = float(self.boss_cfg.get("power_lily_stop_progress_pct", 92.0))
            if stop_pct > 0 and self.profile.progress_bar_rect is not None:
                cur_prog = self._read_stable_progress_percent(frame)
                if cur_prog is not None and cur_prog >= stop_pct:
                    logger.debug("普通关进度 %.1f%% >= 停补阈值 %.0f%%，即将过关跳过能量花补豆", cur_prog, stop_pct)
                    return frame

        lily_slots = self._get_power_lily_slots()
        if not lily_slots:
            if not self._warned_no_power_lily_slot:
                self._warned_no_power_lily_slot = True
                logger.info(
                    "提示：当前未标记能量花卡槽，能量豆不满时不会自动种能量花（可在启动采阵窗口点击能量花卡槽或在 config.yaml 设置 boss.power_lily_slots）。"
                )
            return frame

        if not self.profile.plant_food_rects:
            if not self._warned_no_pf_rects:
                self._warned_no_pf_rects = True
                logger.warning("当前设备 Profile 未校准底部能量豆槽，无法检测能量豆不满并自动种能量花。")
            return frame

        # 步骤 0：严格遵守「开始游戏先开二倍速，再检测豆子满不满」
        # 开启自动二倍速（且非 Boss 关 1x 模式）并存在 btn_speed_off 模板时，先确认二倍速生效并等待 1.5s 让底部豆槽完全滑出稳定
        auto_speed = self._should_use_speed_up()
        if auto_speed and self.matcher.has_template("btn_speed_off"):
            if self._speed_up_confirmed_at <= 0:
                logger.debug("二倍速尚未确认开启，暂缓检测能量豆与种植能量花")
                return frame
            if self.matcher.match(frame, "btn_speed_off") is not None and self._speed_up_attempts < 4:
                logger.debug("本帧仍检测到未加速图标 btn_speed_off，暂缓检测能量豆与种植能量花")
                return frame
            if time.time() - self._speed_up_confirmed_at < 1.5:
                logger.debug("二倍速刚开启不足 1.5s，等待底部豆槽动画稳定后再检测")
                return frame

        # 步骤 1：检查开局过场动画缓冲与防重复点击保护间隔（避开开局“准备、安放、植物”过场动画）
        now = time.time()
        start_delay = float(self.boss_cfg.get("power_lily_start_delay_sec", 7.0))
        if now - self._battle_started_at < start_delay:
            return frame

        if now < self._next_power_lily_try_at:
            return frame

        # 步骤 2：统计当前可用能量豆颗数，按普通关/Boss 关策略初步判断是否需要种能量花（先不锁存滞回态）
        green_threshold = float(self.boss_cfg.get("plant_food_green_ratio_threshold", 0.12))
        ratios = measure_plant_food_ratios(frame, self.profile.plant_food_rects)
        pf_count = sum(1 for r in ratios if r >= green_threshold)
        self._last_pf_count = pf_count
        max_pf_slots = len(self.profile.plant_food_rects)

        # 普通关补豆阈值：多少豆子开始补充（normal_power_lily_trigger_at_or_below）与补到多少颗停止（plant_food_target_reserve）
        raw_reserve = int(self.boss_cfg.get("plant_food_target_reserve", 0))
        target_reserve = max_pf_slots if raw_reserve <= 0 else min(max_pf_slots, raw_reserve)
        raw_normal_trigger = self.boss_cfg.get("normal_power_lily_trigger_at_or_below", None)
        if raw_normal_trigger is None or int(raw_normal_trigger) < 0:
            normal_trigger = max(0, target_reserve - 1)
        else:
            normal_trigger = min(max(0, max_pf_slots - 1), max(0, int(raw_normal_trigger)))
        # 若用户把补豆目标设得 <= 起补阈值，则自动保证触发后至少补到起补阈值 + 1 颗
        effective_target = max(target_reserve, min(max_pf_slots, normal_trigger + 1))
        boss_trigger = max(0, int(self.boss_cfg.get("boss_power_lily_trigger_at_or_below", 0)))

        if not self._logged_pf_status_this_level:
            self._logged_pf_status_this_level = True
            logger.info(
                "第 %d 关能量豆状态: %d/%d 颗 (普通关 <=%d 颗开始补 -> 补至 %d 颗 | Boss关 <=%d 颗补 | 阈值=%.2f | 各槽=%s | 能量花=%s)",
                self.current_level,
                pf_count,
                max_pf_slots,
                normal_trigger,
                effective_target,
                boss_trigger,
                green_threshold,
                ratios,
                lily_slots,
            )

        if pf_count >= max_pf_slots:
            self._normal_lily_refilling = False
            return frame

        if self.is_boss_level:
            tentative_need = pf_count <= boss_trigger
        else:
            # 普通关若仍在排队补种开局前排缺损格，优先把阳光与点击让给补阵
            if self._pending_replant_cells:
                return frame
            if pf_count >= effective_target:
                self._normal_lily_refilling = False
                return frame
            tentative_need = self._normal_lily_refilling or (pf_count <= normal_trigger)

        if not tentative_need:
            return frame

        # 步骤 2.2：先预检是否存在已出冷却且就绪的能量花卡槽，避免槽位冷却期内反复执行 0.35s 双帧复检与刷屏日志
        min_sat = float(self.lineup_cfg.get("slot_ready_min_saturation", 45.0))
        min_val = float(self.lineup_cfg.get("slot_ready_min_brightness", 65.0))
        pre_ready_found = False
        pre_slot_notes: List[str] = []
        for slot_num in lily_slots:
            if slot_num < 1 or slot_num > self.profile.seed_slot_count:
                continue
            cd_until = self._power_lily_slot_cooldown_until.get(slot_num, 0.0)
            if now < cd_until:
                pre_slot_notes.append(f"#{slot_num}(冷却保护剩{cd_until - now:.1f}s)")
                continue
            sr = self.profile.get_seed_slot_rect(slot_num)
            sat, val = measure_seed_slot_hsv(frame, sr)
            eff_min_val = max(min_val, self._power_lily_dynamic_min_val.get(slot_num, 0.0))
            pre_slot_notes.append(f"#{slot_num}(sat={sat:.0f}/val={val:.0f}/需>={eff_min_val:.0f})")
            if sat >= min_sat and val >= eff_min_val:
                pre_ready_found = True
                break
        if not pre_ready_found:
            if now - self._last_lily_wait_log_at >= 20.0:
                self._last_lily_wait_log_at = now
                logger.info(
                    "第 %d 关能量豆不满 (%d/%d 颗)，等待能量花卡槽冷却/阳光就绪: %s (基础阈值 sat>=%.0f, val>=%.0f)",
                    self.current_level,
                    pf_count,
                    max_pf_slots,
                    ", ".join(pre_slot_notes),
                    min_sat,
                    min_val,
                )
            return frame

        # 步骤 2.5：种植前强制 3 帧跨 0.90s 逐槽取最大值复检豆槽（抗流光扫槽/掉落阳光短暂遮挡/野豆飞行入槽），彻底杜绝满豆误放花
        entry_frame = frame
        verify_frames: List[np.ndarray] = [entry_frame]
        all_ratios: List[List[float]] = [ratios]
        latest_verify = entry_frame
        for v_step in range(2):
            time.sleep(0.45)
            if self._is_stopped():
                return latest_verify
            vf = self.adb.screencap_fast()
            latest_verify = vf
            if self._is_level_ending_or_not_battle(vf):
                logger.info("能量豆复检阶段检测到关卡已结束或非战斗画面，取消种植能量花")
                return vf
            if auto_speed and self.matcher.has_template("btn_speed_off"):
                v_speed_off = self.matcher.match(vf, "btn_speed_off")
                if v_speed_off is not None and self._speed_up_attempts < 4:
                    self._speed_btn_pt = (v_speed_off.cx, v_speed_off.cy)
                    logger.info("能量豆复检阶段检测到仍未处于二倍速，取消本次种花等待加速就绪")
                    return vf
            vr = measure_plant_food_ratios(vf, self.profile.plant_food_rects)
            verify_frames.append(vf)
            all_ratios.append(vr)
            # 逐槽取迄今最高绿占比：只要任一帧某槽亮起即确认该槽有豆（彻底拦截流光依次扫过各槽导致的连续误判）
            merged_now = [max(r_list[i] for r_list in all_ratios) for i in range(max_pf_slots)]
            merged_cnt = sum(1 for r in merged_now if r >= green_threshold)
            self._last_pf_count = merged_cnt
            if merged_cnt >= max_pf_slots:
                self._normal_lily_refilling = False
                logger.info(
                    "第 %d 关能量豆第 %d 帧复检已满豆 (%d -> %d/%d 颗, 逐槽峰值=%s)，已拦截满豆误种能量花",
                    self.current_level,
                    v_step + 2,
                    pf_count,
                    merged_cnt,
                    max_pf_slots,
                    merged_now,
                )
                return vf

        verify_frame = latest_verify
        ratios2 = [max(r_list[i] for r_list in all_ratios) for i in range(max_pf_slots)]
        pf_count2 = sum(1 for r in ratios2 if r >= green_threshold)
        self._last_pf_count = pf_count2

        if self.is_boss_level:
            confirmed_need = pf_count2 <= boss_trigger
        else:
            if pf_count2 >= effective_target:
                self._normal_lily_refilling = False
                confirmed_need = False
            else:
                confirmed_need = self._normal_lily_refilling or (pf_count2 <= normal_trigger)
                # 仅在 3 帧逐槽均确认低于起补阈值后才锁存滞回补豆状态，防止遮挡误判锁死补豆
                if confirmed_need and pf_count2 <= normal_trigger:
                    self._normal_lily_refilling = True

        if not confirmed_need:
            logger.info(
                "第 %d 关能量豆 3 帧复检已充足 (%d -> %d/%d 颗, 逐槽峰值=%s)，取消种植能量花",
                self.current_level,
                pf_count,
                pf_count2,
                max_pf_slots,
                ratios2,
            )
            return verify_frame

        # 使用复检后的最新清晰帧继续判断卡槽与种植，并打印 3 帧逐槽峰值占比便于排查
        frame = verify_frame
        pf_count = pf_count2
        now = time.time()
        logger.info(
            "第 %d 关 3 帧确认能量豆不足 (%d/%d 颗, 阈值=%.2f, 逐槽峰值=%s)，准备种植能量花补豆",
            self.current_level,
            pf_count2,
            max_pf_slots,
            green_threshold,
            ratios2,
        )

        # 步骤 3：寻找当前已冷却就绪的能量花卡槽（结合自适应学习到的动态冷却亮度，避免冷却中反复空点）
        min_sat = float(self.lineup_cfg.get("slot_ready_min_saturation", 45.0))
        min_val = float(self.lineup_cfg.get("slot_ready_min_brightness", 65.0))
        ready_slot_num: Optional[int] = None
        ready_slot_rect = None
        ready_before_hsv: Tuple[float, float] = (0.0, 0.0)
        slot_hsv_notes: List[str] = []
        for slot_num in lily_slots:
            if slot_num < 1 or slot_num > self.profile.seed_slot_count:
                continue
            # 单槽独立冷却保护：刚种完的能量花卡槽在冷却期内直接跳过，杜绝反复空点刷屏
            cd_until = self._power_lily_slot_cooldown_until.get(slot_num, 0.0)
            if now < cd_until:
                slot_hsv_notes.append(f"#{slot_num}(冷却保护剩{cd_until - now:.1f}s)")
                continue
            sr = self.profile.get_seed_slot_rect(slot_num)
            sat, val = measure_seed_slot_hsv(frame, sr)
            eff_min_val = max(min_val, self._power_lily_dynamic_min_val.get(slot_num, 0.0))
            slot_hsv_notes.append(f"#{slot_num}(sat={sat:.0f}/val={val:.0f}/需>={eff_min_val:.0f})")
            if sat >= min_sat and val >= eff_min_val:
                ready_slot_num = slot_num
                ready_slot_rect = sr
                ready_before_hsv = (sat, val)
                break

        if ready_slot_num is None or ready_slot_rect is None:
            if now - self._last_lily_wait_log_at >= 20.0:
                self._last_lily_wait_log_at = now
                logger.info(
                    "第 %d 关能量豆不满 (%d/%d 颗)，等待能量花卡槽冷却/阳光就绪: %s (基础阈值 sat>=%.0f, val>=%.0f)",
                    self.current_level,
                    pf_count,
                    max_pf_slots,
                    ", ".join(slot_hsv_notes),
                    min_sat,
                    min_val,
                )
            return frame

        # 步骤 4：读取安全空草坪格列表，轮换尝试种下能量花并用“卡槽库存数字减少 / 绝对变灰 / 相对骤暗 / 空地出现花朵”四重确认
        snapshot = self.lineup_manager.snapshot
        empty_cells = snapshot.get_empty_cells() if snapshot is not None else []
        if not empty_cells:
            if not self._warned_no_power_lily_empty_cell:
                self._warned_no_power_lily_empty_cell = True
                logger.warning("需要种植能量花补豆，但阵型快照中未找到任何空草坪格。")
                self.notifier.send_text(
                    title="未找到可用于种能量花的空草坪格",
                    content=(
                        f"第 {self.current_level} 关检测到能量豆不足（当前 {pf_count} 颗），"
                        "但阵型快照中没有可用空草坪格。请重新采阵并使用【标为空草坪(0)】留出至少 1 个空地。"
                    ),
                    alert_key="missing_power_lily_empty_cell",
                )
            return frame

        max_cell_tries = min(5, len(empty_cells))
        sx, sy = ready_slot_rect.center
        latest_frame = frame
        # 可选策略：种能量花前临时把二倍速切回 1 倍速（免 btn_speed_on 模板也可复用加速键坐标自动切换），收完豆后自动切回 2 倍速
        temp_slowed_for_lily = False
        if bool(self.boss_cfg.get("power_lily_slow_down_1x", False)):
            temp_slowed_for_lily, latest_frame = self._try_switch_to_1x_speed(
                latest_frame,
                f"第 {self.current_level} 关种能量花前",
            )
            if (
                not temp_slowed_for_lily
                and not self._warned_no_speed_on_tpl
                and not self.matcher.has_template("btn_speed_on")
                and self._speed_btn_pt is None
                and "speed_up" not in self.profile.buttons
            ):
                self._warned_no_speed_on_tpl = True
                logger.info(
                    "提示：已开启种能量花收豆临时 1 倍速，但当前尚未记录变速按钮坐标（且未截 btn_speed_on）；待下一关进战出现一次未加速图标后将自动记忆并生效。"
                )

        def _restore_2x_after_lily(cur_f: np.ndarray) -> None:
            """若种花前曾临时降回 1 倍速且当前关卡仍应开启二倍速，收豆结束后自动恢复二倍速。"""
            if not temp_slowed_for_lily or self._is_stopped():
                return
            if not self._should_use_speed_up():
                return
            if not self.matcher.has_template("btn_speed_off"):
                return
            if self._is_level_ending_or_not_battle(cur_f):
                return
            hit_off = self.matcher.match(cur_f, "btn_speed_off")
            if hit_off is not None:
                self._speed_btn_pt = (hit_off.cx, hit_off.cy)
                self.adb.tap(hit_off.cx, hit_off.cy, delay=False)
                logger.info("第 %d 关：收豆结束，已自动恢复二倍速", self.current_level)

        # 临门最后 0ms 校验：若刚才切 1x 期间野豆刚好入槽或遮挡解除导致已满豆/达标，立即取消种花并恢复 2x
        pre_tap_ratios = measure_plant_food_ratios(latest_frame, self.profile.plant_food_rects)
        pre_tap_merged = [max(ratios2[i], pre_tap_ratios[i]) for i in range(max_pf_slots)]
        pre_tap_cnt = sum(1 for r in pre_tap_merged if r >= green_threshold)
        self._last_pf_count = pre_tap_cnt
        if pre_tap_cnt >= max_pf_slots or (not self.is_boss_level and pre_tap_cnt >= effective_target):
            self._normal_lily_refilling = False
            logger.info(
                "第 %d 关临门复检能量豆已充足 (%d/%d 颗, 逐槽峰值=%s)，取消种植能量花并避免浪费",
                self.current_level,
                pre_tap_cnt,
                max_pf_slots,
                pre_tap_merged,
            )
            _restore_2x_after_lily(latest_frame)
            return latest_frame

        before_plant_frame = latest_frame
        planted_cell_rect = None
        planted_pos: Optional[Tuple[int, int]] = None
        plant_ts: float = 0.0
        last_diag_msg = ""
        # 延迟 OCR：仅在毫秒级 HSV/格子对比无法确认种下时才调用 RapidOCR，省下约 0.5 秒黄金收豆时间
        cached_before_nums: Optional[List[int]] = None

        for offset in range(max_cell_tries):
            idx = (self._power_lily_cell_cursor + offset) % len(empty_cells)
            r, c = empty_cells[idx]
            cell_rect = self.profile.get_cell_rect(r, c)
            cx, cy = cell_rect.center
            # 留存种下这一格前的干净画面与亮度，供极速确认及差分追踪能量豆使用
            before_plant_frame = latest_frame
            before_sat, before_val = measure_seed_slot_hsv(before_plant_frame, ready_slot_rect)
            before_cell_patch = crop_rect(before_plant_frame, cell_rect)
            before_cell_green = measure_plant_food_ratios(before_plant_frame, [cell_rect])[0]

            self.adb.tap(sx, sy, delay=False)
            time.sleep(0.14)
            self.adb.tap(cx, cy, delay=False)
            plant_ts = time.time()
            # 确认等待 0.18s + 极速原始帧截屏，尽早进入花心宽扫抢收刚弹出的能量豆
            time.sleep(0.18)

            latest_frame = self.adb.screencap_fast()
            after_sat, after_val = measure_seed_slot_hsv(latest_frame, ready_slot_rect)
            after_cell_patch = crop_rect(latest_frame, cell_rect)
            after_cell_green = measure_plant_food_ratios(latest_frame, [cell_rect])[0]
            cell_same_sim = compare_patch_similarity(before_cell_patch, after_cell_patch)

            # 第一阶段（毫秒级零延迟）：兼容普通有冷却卡槽（亮度变暗）与无尽多库存无冷却卡槽（空地强变化/亮绿花朵出现），省去 1.4s OCR 延迟
            abs_dimmed = after_sat < min_sat or after_val < min_val
            rel_dimmed = (before_val - after_val >= 12.0) or (before_val > 1.0 and after_val <= before_val * 0.86)
            cell_changed = cell_same_sim < 0.84
            cell_green_gain = after_cell_green - before_cell_green
            cell_lily_appeared = (cell_same_sim < 0.76) or (cell_same_sim < 0.82 and cell_green_gain >= 0.04)
            slot_shifted = (before_val - after_val >= 5.0) or (before_sat - after_sat >= 8.0)
            fast_confirmed = abs_dimmed or rel_dimmed or cell_lily_appeared or (cell_changed and slot_shifted)

            # 第二阶段（兜底）：仅在视觉快速信号不明确时才补跑 RapidOCR 检查卡槽库存数字 -1
            qty_decreased = False
            before_nums: List[int] = []
            after_nums: List[int] = []
            if not fast_confirmed:
                if cached_before_nums is None:
                    cached_before_nums = read_seed_slot_numbers(before_plant_frame, ready_slot_rect)
                before_nums = cached_before_nums
                after_nums = read_seed_slot_numbers(latest_frame, ready_slot_rect)
                cached_before_nums = after_nums
                qty_decreased = has_slot_number_decreased(before_nums, after_nums)

            confirmed_planted = fast_confirmed or qty_decreased
            nums_note = f"nums {before_nums}->{after_nums}, " if (before_nums or after_nums) else ""
            last_diag_msg = (
                f"({r + 1}行{c + 1}列: {nums_note}"
                f"val {before_val:.0f}->{after_val:.0f}, sat {before_sat:.0f}->{after_sat:.0f}, "
                f"cell_sim={cell_same_sim:.2f})"
            )

            if confirmed_planted:
                if (rel_dimmed and after_val < before_val) or (qty_decreased and before_val - after_val >= 8.0):
                    learned_min = round((before_val + after_val) / 2.0, 1)
                    self._power_lily_dynamic_min_val[ready_slot_num] = max(min_val, learned_min)
                logger.info(
                    "第 %d 关：能量花卡槽 #%d 极速确认已种下(耗时%.2fs) %s [qty=%s, abs=%s, rel=%s, cell=%s]",
                    self.current_level,
                    ready_slot_num,
                    time.time() - plant_ts,
                    last_diag_msg,
                    qty_decreased,
                    abs_dimmed,
                    rel_dimmed,
                    cell_changed,
                )
                self._power_lily_slot_fail_streak[ready_slot_num] = 0
                self._power_lily_cell_cursor = (idx + 1) % len(empty_cells)
                planted_cell_rect = cell_rect
                planted_pos = (r, c)
                break

            logger.debug("尝试在空地 %s 种植能量花未生效，切换下一个空地重试", last_diag_msg)
            self.adb.tap(sx, sy, delay=False)
            time.sleep(0.12)

        guard_sec = float(self.boss_cfg.get("power_lily_cooldown_guard_sec", 6.0))
        self._last_power_lily_at = time.time()
        if planted_cell_rect is None or planted_pos is None:
            streak = self._power_lily_slot_fail_streak.get(ready_slot_num, 0) + 1
            self._power_lily_slot_fail_streak[ready_slot_num] = streak
            backoff_sec = min(25.0, 5.0 * streak)
            self._power_lily_cell_cursor = (self._power_lily_cell_cursor + max_cell_tries) % len(empty_cells)
            self._power_lily_slot_cooldown_until[ready_slot_num] = self._last_power_lily_at + backoff_sec
            self._next_power_lily_try_at = self._last_power_lily_at + min(backoff_sec, 6.0)
            logger.warning(
                "第 %d 关：能量花卡槽 #%d 尝试在 %d 个空地种植均未生效（最后一次 %s，起手 sat=%.0f/val=%.0f），退避 %.0f 秒后重试（连续第 %d 次）。",
                self.current_level,
                ready_slot_num,
                max_cell_tries,
                last_diag_msg,
                ready_before_hsv[0],
                ready_before_hsv[1],
                backoff_sec,
                streak,
            )
            _restore_2x_after_lily(latest_frame)
            return latest_frame

        slot_cd_sec = max(guard_sec, float(self.boss_cfg.get("power_lily_slot_cooldown_sec", 10.0)))
        self._power_lily_slot_cooldown_until[ready_slot_num] = self._last_power_lily_at + slot_cd_sec
        self._next_power_lily_try_at = self._last_power_lily_at + guard_sec

        # 步骤 5：全草坪极速闭环追踪捕豆（多帧绿植热区扣除 + 阵型格降权 + 1x 开花蹲点宽扫 + 速度匹配过点滑切）
        pr, pc = planted_pos
        cx, cy = planted_cell_rect.center
        cell_w = max(40, planted_cell_rect.width)
        cell_h = max(40, planted_cell_rect.height)
        lawn = self.profile.lawn_rect
        # 全 5×9 草坪安全搜索区：覆盖整个草坪防豆子全图乱跑，同时严格避开左侧卡槽、顶部进度/暂停与底部豆槽/铲子
        full_lawn_rect = Rect(
            x1=max(0, lawn.x1 + 4),
            y1=max(0, lawn.y1 + 4),
            x2=min(self.profile.screen_width - 4, lawn.x2 + int(cell_w * 0.28)),
            y2=min(self.profile.screen_height - 4, lawn.y2 - 4),
        )
        # 收集种花前多帧参考图（涵盖 0.90~1.25s 己方植物摇摆与射击动画）及己方已种植阵型格矩形，彻底压制第 5 列射手误报
        pre_frames = list(verify_frames) + [before_plant_frame]
        occupied_rects: List[Rect] = []
        if snapshot is not None and hasattr(snapshot, "cells") and snapshot.cells:
            for spec in snapshot.cells.values():
                if (spec.row, spec.col) == planted_pos:
                    continue
                if spec.slot_indices:
                    cr = self.profile.get_cell_rect(spec.row, spec.col)
                    occupied_rects.append(
                        Rect(
                            x1=max(0, cr.x1 - 6),
                            y1=max(0, cr.y1 - 6),
                            x2=min(self.profile.screen_width, cr.x2 + 18),
                            y2=min(self.profile.screen_height, cr.y2 + 6),
                        )
                    )

        def _clamp_pt(px: int, py: int) -> Tuple[int, int]:
            return (
                max(full_lawn_rect.x1, min(full_lawn_rect.x2, int(px))),
                max(full_lawn_rect.y1, min(full_lawn_rect.y2, int(py))),
            )

        def _exec_swipe_segments(segs: List[Tuple[int, int, int, int, int]]) -> None:
            """执行单段或双线交叉滑动（优先走单次 adb shell 的 swipe_batch，免额外进程启动耗时）。"""
            if not segs:
                return
            if len(segs) >= 2 and hasattr(self.adb, "swipe_batch"):
                self.adb.swipe_batch(segs)
            else:
                for x1, y1, x2, y2, dur in segs:
                    self.adb.swipe(x1, y1, x2, y2, duration_ms=dur, delay=False)

        logger.info(
            "第 %d 关 (%s)：已在 (%d行%d列) 种下能量花（卡槽 #%d，当前豆数 %d/%d），启动全图极速追踪捕豆",
            self.current_level,
            "Boss关" if self.is_boss_level else "普通关",
            pr + 1,
            pc + 1,
            ready_slot_num,
            pf_count,
            max_pf_slots,
        )

        # 阶段 0（出豆落点 X 形双线交叉蹲点抢收）：
        # 实测 1x 模式下能量花约在 1.15~1.45s 弹出可拾取能量豆；此前 0.95s 偏早且单线 115ms 易跳帧漏收，
        # 改为 1.25s 触发 X 形交叉双扫（duration=170ms 保证 30FPS 下触控点连续无断层）
        in_1x_mode = (
            (not auto_speed)
            or temp_slowed_for_lily
            or (self.matcher.has_template("btn_speed_off") and self.matcher.match(latest_frame, "btn_speed_off") is not None)
        )
        collect_delay = float(self.boss_cfg.get("power_lily_collect_delay_sec", 0.55))
        if in_1x_mode:
            phase0_target = min(max(1.22, collect_delay), 1.38)
            max_track_cycles = 8
            max_track_sec = 9.5
        else:
            phase0_target = min(max(0.45, collect_delay), 0.60)
            max_track_cycles = 6
            max_track_sec = 5.0
        rem_wait = phase0_target - (time.time() - plant_ts)
        if rem_wait > 0.02:
            time.sleep(rem_wait)
        if pr == 0:
            # 第 1 行贴近草坪顶边：X 形交叉覆盖右上方平飞出豆区与回落弧线
            p0_a1 = _clamp_pt(cx - 45, cy + 16)
            p0_a2 = _clamp_pt(cx + 150, cy - 10)
            p0_b1 = _clamp_pt(cx + 125, cy + 60)
            p0_b2 = _clamp_pt(cx + 10, cy - 16)
        else:
            # 第 2~5 行：X 形交叉覆盖右上方弹出弧线与横向外抛轨迹
            p0_a1 = _clamp_pt(cx - 40, cy - 4)
            p0_a2 = _clamp_pt(cx + 150, cy - 86)
            p0_b1 = _clamp_pt(cx + 130, cy + 28)
            p0_b2 = _clamp_pt(cx + 15, cy - 95)
        _exec_swipe_segments(
            [
                (p0_a1[0], p0_a1[1], p0_a2[0], p0_a2[1], 170),
                (p0_b1[0], p0_b1[1], p0_b2[0], p0_b2[1], 170),
            ]
        )

        after_count = pf_count
        level_ended_midway = False
        prev_track_frame = latest_frame
        # 记录最近两帧检出候选点（支持剔除原地抖动与 2 帧来回摇摆的植物假目标）
        prev_pts: List[Tuple[int, int]] = []
        prev2_pts: List[Tuple[int, int]] = []
        prev_cap_ts: float = 0.0
        # 记录连续锁定同一颗豆子的前两帧坐标与连击次数，用于 3 点圆弧曲率补偿 + 垂直拦网/曲率滑切交替拦截
        last_tracked_prev: Optional[Tuple[int, int]] = None
        last_tracked_cur: Optional[Tuple[int, int]] = None
        matched_track_streak: int = 0
        static_false_pts: List[Tuple[int, int]] = []
        swiped_miss_pts: List[Tuple[int, int]] = []
        fallback_swept = False

        # 阶段 1~N：零等待极速原始帧截屏 -> 多帧净空全图定位 -> 自然豆速轨迹匹配 -> 双向余量过点滑切拦截
        for cycle in range(1, max_track_cycles + 1):
            if self._is_stopped() or (time.time() - plant_ts) > max_track_sec:
                break
            cur_frame = self.adb.screencap_fast()
            cap_ts = time.time()
            latest_frame = cur_frame

            # 若收豆过程中刚好打完过关，立即中止捕豆转交主循环处理下一关
            if self._is_level_ending_or_not_battle(cur_frame):
                level_ended_midway = True
                logger.info("第 %d 关能量花捕豆中断：检测到关卡已结束/进入结算，立即转交主循环处理下一关", self.current_level)
                return cur_frame

            cur_count = len(get_ready_plant_food_rects(cur_frame, self.profile.plant_food_rects, green_threshold))
            self._last_pf_count = cur_count
            if cur_count > pf_count:
                after_count = cur_count
                logger.info(
                    "第 %d 关能量花捕豆：第 %d 轮前已确认能量豆入槽 (%d -> %d，耗时 %.2fs)",
                    self.current_level,
                    cycle,
                    pf_count,
                    after_count,
                    cap_ts - plant_ts,
                )
                break

            bean_pts = find_dropped_plant_food_points(
                before_frame=before_plant_frame,
                after_frame=cur_frame,
                search_rect=full_lawn_rect,
                anchor=prev_pts[0] if prev_pts else (cx, cy),
                max_points=6,
                prev_frame=prev_track_frame,
                template_matcher=self.matcher,
                pre_frames=pre_frames,
                occupied_rects=occupied_rects,
                prefer_near_anchor=(cycle == 1),
            )

            if bean_pts:
                dt = cap_ts - prev_cap_ts if prev_cap_ts > 0 else 0.0

                # 步骤 A：拉黑原地抖动（位移 < 42px）或 2 帧来回摇摆回到原位的假目标（彻底屏蔽第 5 列摇摆绿植）
                if prev_pts and 0.15 <= dt <= 1.8:
                    ref_static_pool = prev_pts + prev2_pts
                    for pt in bean_pts:
                        if any(((pt[0] - pp[0]) ** 2 + (pt[1] - pp[1]) ** 2) < 42 * 42 for pp in ref_static_pool):
                            if all(((pt[0] - sp[0]) ** 2 + (pt[1] - sp[1]) ** 2) >= 34 * 34 for sp in static_false_pts):
                                static_false_pts.append(pt)

                def _is_static_false(pt: Tuple[int, int]) -> bool:
                    return any(((pt[0] - sp[0]) ** 2 + (pt[1] - sp[1]) ** 2) < 48 * 48 for sp in static_false_pts)

                active_pts = [pt for pt in bean_pts if not _is_static_false(pt)]
                if not active_pts:
                    active_pts = list(bean_pts)

                # 步骤 B：按「视觉排名优先 + 贴近能量豆真实游走速度（1x≈130px/s, 2x≈220px/s）」配对，绝不让小幅抖动植物抢过真豆
                matched_cur: Optional[Tuple[int, int]] = None
                matched_prev: Optional[Tuple[int, int]] = None
                if prev_pts and 0.15 <= dt <= 1.8:
                    min_step = 42.0 if dt >= 0.6 else 28.0
                    target_speed = 130.0 if in_1x_mode else 220.0
                    best_pair_score = float("inf")
                    for rank_idx, pt in enumerate(active_pts):
                        for pp in prev_pts:
                            if _is_static_false(pp):
                                continue
                            dist = ((pt[0] - pp[0]) ** 2 + (pt[1] - pp[1]) ** 2) ** 0.5
                            if min_step <= dist <= 290.0:
                                speed_px_s = dist / max(0.15, dt)
                                speed_err = abs(speed_px_s - target_speed) * 0.55
                                repeat_penalty = (
                                    280.0
                                    if any(((pt[0] - mp[0]) ** 2 + (pt[1] - mp[1]) ** 2) < 75 * 75 for mp in swiped_miss_pts)
                                    else 0.0
                                )
                                pair_score = rank_idx * 150.0 + speed_err + repeat_penalty
                                if pair_score < best_pair_score:
                                    best_pair_score = pair_score
                                    matched_cur = pt
                                    matched_prev = pp

                # 步骤 C：3 点圆弧曲率补偿 + 垂直拦网/曲率滑切交替拦截（彻底根治转弯绕圈豆子从切线外侧逃脱）
                if matched_cur is not None and matched_prev is not None:
                    bx, by = _clamp_pt(matched_cur[0], matched_cur[1])
                    dx = float(bx - matched_prev[0])
                    dy = float(by - matched_prev[1])
                    move_dist = max(1.0, (dx * dx + dy * dy) ** 0.5)
                    vx, vy = dx / dt, dy / dt
                    spd = max(1.0, (vx * vx + vy * vy) ** 0.5)

                    # 若连续 3 帧锁定同一颗豆子，估算角速度并按 0.55*Δθ 补偿未来 0.4s 的弧线转弯方向
                    turn_deg = 0.0
                    cvx, cvy = vx, vy
                    is_same_track = (
                        last_tracked_cur is not None
                        and last_tracked_prev is not None
                        and ((matched_prev[0] - last_tracked_cur[0]) ** 2 + (matched_prev[1] - last_tracked_cur[1]) ** 2)
                        <= 25 * 25
                    )
                    if is_same_track:
                        matched_track_streak += 1
                        ang1 = math.atan2(
                            float(last_tracked_cur[1] - last_tracked_prev[1]),
                            float(last_tracked_cur[0] - last_tracked_prev[0]),
                        )
                        ang2 = math.atan2(dy, dx)
                        dth = (ang2 - ang1 + math.pi) % (2.0 * math.pi) - math.pi
                        if math.radians(8.0) <= abs(dth) <= math.radians(105.0):
                            turn_adj = max(-math.radians(55.0), min(math.radians(55.0), dth * 0.55))
                            cos_a, sin_a = math.cos(turn_adj), math.sin(turn_adj)
                            cvx = vx * cos_a - vy * sin_a
                            cvy = vx * sin_a + vy * cos_a
                            turn_deg = math.degrees(turn_adj)
                    else:
                        matched_track_streak = 1

                    last_tracked_prev = matched_prev
                    last_tracked_cur = matched_cur
                    cux, cuy = cvx / spd, cvy / spd

                    # 实测截屏到触摸生效约 0.55~0.65s；采用「单次 shell 双线 +/T 交叉拦网」(175ms 密帧防 30FPS 跳帧)：
                    # 1) 第 1 刀沿预测轨迹纵深过点滑切（抗任意速度/ADB 延迟抖动）；
                    # 2) 第 2 刀在前置预测点横向 ±115px 垂直拦网（抗急转弯绕圈与边缘反弹）
                    lead_t = 0.58 if in_1x_mode else 0.48
                    pred_x = float(bx) + cvx * lead_t
                    pred_y = float(by) + cvy * lead_t
                    # 边缘反弹修正：若预测点逼近草坪左右/上下边缘，向草坪内侧回拉 35px 防止贴边滑空
                    if pred_x > full_lawn_rect.x2 - 20:
                        pred_x = float(full_lawn_rect.x2 - 45)
                    elif pred_x < full_lawn_rect.x1 + 20:
                        pred_x = float(full_lawn_rect.x1 + 45)
                    if pred_y > full_lawn_rect.y2 - 20:
                        pred_y = float(full_lawn_rect.y2 - 40)
                    elif pred_y < full_lawn_rect.y1 + 20:
                        pred_y = float(full_lawn_rect.y1 + 40)

                    curv_note = f",弯{turn_deg:+.0f}°" if abs(turn_deg) >= 1.0 else ""
                    lead_len = max(180.0, min(265.0, spd * 0.72 + 65.0))
                    sl_x1, sl_y1 = _clamp_pt(int(round(bx - cux * 35.0)), int(round(by - cuy * 35.0)))
                    sl_x2, sl_y2 = _clamp_pt(int(round(bx + cux * lead_len)), int(round(by + cuy * lead_len)))

                    perp_x, perp_y = -cuy, cux
                    wp_x1, wp_y1 = _clamp_pt(int(round(pred_x - perp_x * 115.0)), int(round(pred_y - perp_y * 115.0)))
                    wp_x2, wp_y2 = _clamp_pt(int(round(pred_x + perp_x * 115.0)), int(round(pred_y + perp_y * 115.0)))

                    action_desc = (
                        f"交叉双网 纵({sl_x1},{sl_y1})->({sl_x2},{sl_y2}) + 横({wp_x1},{wp_y1})->({wp_x2},{wp_y2}) "
                        f"[源={matched_prev}->{matched_cur}{curv_note}]"
                    )
                    _exec_swipe_segments(
                        [
                            (sl_x1, sl_y1, sl_x2, sl_y2, 175),
                            (wp_x1, wp_y1, wp_x2, wp_y2, 175),
                        ]
                    )
                    swiped_miss_pts.append((bx, by))
                else:
                    # 未形成连续轨迹时重置曲率连击状态；第 1 轮优先围绕刚出花的近花候选执行 X 形交叉双网
                    last_tracked_prev = None
                    last_tracked_cur = None
                    matched_track_streak = 0
                    p0_near_flower = (
                        cycle == 1
                        and ((active_pts[0][0] - cx) ** 2 + (active_pts[0][1] - cy) ** 2) <= 260 * 260
                    )
                    p1_near_p0 = (
                        len(active_pts) >= 2
                        and ((active_pts[0][0] - active_pts[1][0]) ** 2 + (active_pts[0][1] - active_pts[1][1]) ** 2)
                        <= (280 * 280 if p0_near_flower else 420 * 420)
                    )
                    if p0_near_flower and not p1_near_p0:
                        bx, by = _clamp_pt(active_pts[0][0], active_pts[0][1])
                        fdx, fdy = float(bx - cx), float(by - cy)
                        fdist = max(1.0, (fdx * fdx + fdy * fdy) ** 0.5)
                        fux, fuy = fdx / fdist, fdy / fdist
                        fpx, fpy = -fuy, fux
                        a1 = _clamp_pt(int(round(bx - fux * 40.0)), int(round(by - fuy * 40.0)))
                        a2 = _clamp_pt(int(round(bx + fux * 150.0)), int(round(by + fuy * 150.0)))
                        b1 = _clamp_pt(int(round(bx + fux * 45.0 - fpx * 95.0)), int(round(by + fuy * 45.0 - fpy * 95.0)))
                        b2 = _clamp_pt(int(round(bx + fux * 45.0 + fpx * 95.0)), int(round(by + fuy * 45.0 + fpy * 95.0)))
                        action_desc = f"首轮近花交叉双网 ({a1[0]},{a1[1]})->({a2[0]},{a2[1]}) + ({b1[0]},{b1[1]})->({b2[0]},{b2[1]})"
                        _exec_swipe_segments([(a1[0], a1[1], a2[0], a2[1], 170), (b1[0], b1[1], b2[0], b2[1], 170)])
                        swiped_miss_pts.append((bx, by))
                    elif len(active_pts) >= 2 and p1_near_p0:
                        p1x, p1y = _clamp_pt(active_pts[0][0], active_pts[0][1])
                        p2x, p2y = _clamp_pt(active_pts[1][0], active_pts[1][1])
                        dd = max(1.0, ((p2x - p1x) ** 2 + (p2y - p1y) ** 2) ** 0.5)
                        ux, uy = (p2x - p1x) / dd, (p2y - p1y) / dd
                        px, py = -uy, ux
                        a1 = _clamp_pt(int(round(p1x - ux * 40.0)), int(round(p1y - uy * 40.0)))
                        a2 = _clamp_pt(int(round(p2x + ux * 40.0)), int(round(p2y + uy * 40.0)))
                        mx, my = (p1x + p2x) * 0.5, (p1y + p2y) * 0.5
                        b1 = _clamp_pt(int(round(mx - px * 95.0)), int(round(my - py * 95.0)))
                        b2 = _clamp_pt(int(round(mx + px * 95.0)), int(round(my + py * 95.0)))
                        action_desc = f"双候选交叉连扫 ({a1[0]},{a1[1]})->({a2[0]},{a2[1]}) + ({b1[0]},{b1[1]})->({b2[0]},{b2[1]})"
                        _exec_swipe_segments([(a1[0], a1[1], a2[0], a2[1], 175), (b1[0], b1[1], b2[0], b2[1], 175)])
                    else:
                        bx, by = _clamp_pt(active_pts[0][0], active_pts[0][1])
                        a1 = _clamp_pt(bx - 105, by - 25)
                        a2 = _clamp_pt(bx + 105, by + 25)
                        b1 = _clamp_pt(bx + 105, by - 25)
                        b2 = _clamp_pt(bx - 105, by + 25)
                        action_desc = f"中心 X 形双网 ({a1[0]},{a1[1]})->({a2[0]},{a2[1]}) + ({b1[0]},{b1[1]})->({b2[0]},{b2[1]})"
                        _exec_swipe_segments([(a1[0], a1[1], a2[0], a2[1], 170), (b1[0], b1[1], b2[0], b2[1], 170)])
                        swiped_miss_pts.append((bx, by))

                logger.info(
                    "第 %d 关全图捕豆第 %d 轮 (t=+%.2fs)：检出 %s -> %s",
                    self.current_level,
                    cycle,
                    cap_ts - plant_ts,
                    bean_pts[:4],
                    action_desc,
                )
                prev2_pts = list(prev_pts)
                prev_pts = list(bean_pts)
                prev_cap_ts = cap_ts
            else:
                if cycle == 1 and in_1x_mode:
                    # 第 1 轮未检出豆点时，极可能是能量花刚好正在出豆瞬间，反向斜扫花心补捞
                    rx1, ry1 = _clamp_pt(cx + 115, cy - 32)
                    rx2, ry2 = _clamp_pt(cx - 105, cy + 32)
                    logger.info(
                        "第 %d 关全图捕豆第 1 轮 (t=+%.2fs)：暂未检出离花豆点，执行花心反向补扫 (%d,%d)->(%d,%d)",
                        self.current_level,
                        cap_ts - plant_ts,
                        rx1,
                        ry1,
                        rx2,
                        ry2,
                    )
                    self.adb.swipe(rx1, ry1, rx2, ry2, duration_ms=135, delay=False)
                elif not fallback_swept and cycle >= 2:
                    # 画面瞬间被特效遮挡未检出豆点时，仅执行一次同排快速横扫兜底（~0.4s，绝不长时间阻塞）
                    sx1, sy1 = _clamp_pt(cx - int(cell_w * 2.5), cy)
                    sx2, sy2 = _clamp_pt(cx + int(cell_w * 2.5), cy)
                    logger.info(
                        "第 %d 关全图捕豆第 %d 轮 (t=+%.2fs)：暂未检出明显豆点，执行同排快速横扫兜底 (%d,%d)->(%d,%d)",
                        self.current_level,
                        cycle,
                        cap_ts - plant_ts,
                        sx1,
                        sy1,
                        sx2,
                        sy2,
                    )
                    self.adb.swipe(sx1, sy1, sx2, sy2, duration_ms=145, delay=False)
                    fallback_swept = True
                else:
                    time.sleep(0.06)

            prev_track_frame = cur_frame

        # 最终分段复核（最多 2 段 0.45s 共 0.90s）：兼顾最右侧能量豆飞入底部豆槽需 0.7~1.0s 的飞行时间，入槽即刻结束等待
        if after_count <= pf_count and not level_ended_midway and not self._is_stopped():
            for _ in range(2):
                time.sleep(0.45)
                if self._is_stopped():
                    break
                latest_frame = self.adb.screencap_fast()
                if self._is_level_ending_or_not_battle(latest_frame):
                    return latest_frame
                after_count = len(
                    get_ready_plant_food_rects(latest_frame, self.profile.plant_food_rects, green_threshold)
                )
                self._last_pf_count = after_count
                if after_count > pf_count:
                    break

        logger.info(
            "第 %d 关：全图极速收豆完成(总耗时 %.2fs, 倍速=%s)，底部可用能量豆 %d -> %d 颗",
            self.current_level,
            time.time() - plant_ts,
            "1x" if in_1x_mode else "2x",
            pf_count,
            after_count,
        )
        if not level_ended_midway:
            _restore_2x_after_lily(latest_frame)
        return latest_frame

    def _run_battle_start_replant_scan(self) -> Tuple[bool, Optional[np.ndarray]]:
        """在无独立静态布阵页时（选卡点开始后直接进战斗），于新关开局执行唯一一次被吃空格巡检。

        保证“只有下一关开始时才会补种”：每关只扫描一次，检出的缺损格放入待补种队列按冷却依次补齐。
        """
        self._replanted_for_level = self.current_level
        # Boss 关若开启独立限定补阵列：仅巡检并补种指定列，其余列自动留待 Boss 关通过后回普通关补齐
        if self.is_boss_level and bool(self.lineup_cfg.get("boss_replant_columns_enabled", False)):
            raw_bcols = self.lineup_cfg.get("boss_replant_columns", [])
            boss_cols_1b = sorted(
                {int(c) for c in raw_bcols if str(c).isdigit() and 1 <= int(c) <= 9}
            ) if isinstance(raw_bcols, list) else []
            if not boss_cols_1b:
                logger.info(
                    "第 %d 关 (Boss关) 已开启 Boss 专属补阵列且未勾选补种列，本关跳过开局补阵（其余列将在过关回普通关后再补）。",
                    self.current_level,
                )
                return True, self.adb.screencap_fast()
            logger.info(
                "第 %d 关 (Boss关) 启用 Boss 专属补阵列：本关仅补第 %s 列，其余列将在 Boss 关通过后回普通关再补。",
                self.current_level,
                boss_cols_1b,
            )

        missing, latest_frame = self.lineup_manager.scan_missing_cells_double_frame(
            is_boss_level=self.is_boss_level
        )
        if not missing:
            logger.info("第 %d 关开局阵型体检通过：所有受监控格子均完好。", self.current_level)
            return True, latest_frame

        # 安全拦截：按配置的【每行最少存活植物数】复核本次补阵扫描结果；
        # 若任一监控行存活数已低于设定下限且属防线重创（该行缺>=2格，或 Boss 关进战超 12s 说明刚被僵王摧毁），直接重开本关！
        watch_min_map = self._get_watch_row_min_alive()
        watch_boss_only = bool(self.safety_cfg.get("watch_damage_boss_only", False))
        if watch_min_map and (self.is_boss_level or not watch_boss_only):
            row_totals = self.lineup_manager.count_monitored_cells_by_row(list(watch_min_map.keys()))
            breached_notes: List[str] = []
            for row_1b, req_min in sorted(watch_min_map.items()):
                row_total = row_totals.get(row_1b, 0)
                if row_total <= 0:
                    continue
                eff_min = min(req_min, row_total)
                row_miss = [m for m in missing if m.row + 1 == row_1b]
                alive_now = max(0, row_total - len(row_miss))
                if alive_now < eff_min and (
                    len(row_miss) >= 2
                    or (self.is_boss_level and (time.time() - self._battle_started_at >= 12.0))
                ):
                    cells_s = "、".join(f"{m.row + 1}行{m.col + 1}列" for m in row_miss)
                    breached_notes.append(f"第{row_1b}行仅剩{alive_now}/{row_total}棵(<{eff_min}棵，缺:{cells_s})")
            if breached_notes:
                summary_b = "；".join(breached_notes)
                logger.warning(
                    "第 %d 关开局补阵扫描发现监控行存活植物不足（%s，总缺 %d 格），直接触发重开本关！",
                    self.current_level,
                    summary_b,
                    len(missing),
                )
                keep_going = self._handle_level_retry_or_halt(
                    reason=f"补阵扫描检出行存活不足：{summary_b}",
                    alert_key="replant_watch_row_damage",
                )
                return keep_going, None

        max_auto = int(self.lineup_cfg.get("max_auto_replant_cells", 10))
        if len(missing) > max_auto:
            report = ReplantReport(ok=False, fused=True, missing=missing)
            logger.error(
                "第 %d 关开局检出 %d 个被吃空格子，超过熔断阈值 %d，暂停并上报飞书。",
                self.current_level,
                len(missing),
                max_auto,
            )
            keep_going = self._pause_and_alert(
                title="阵型大面积受损（触发开局补阵熔断）",
                detail=report.format_summary(),
                alert_key=f"replant_fuse_{self.current_level}",
                try_pause_game=True,
            )
            return keep_going, None

        now = time.time()
        self._pending_replant_cells = [_PendingReplantItem(missing=m, enqueued_at=now) for m in missing]
        pos_str = "、".join(f"({m.row + 1}行{m.col + 1}列)" for m in missing)
        logger.info(
            "第 %d 关开局检出 %d 个被吃空/缺失格子，已加入开局补种队列：%s",
            self.current_level,
            len(missing),
            pos_str,
        )
        return self._process_pending_replants(latest_frame)

    def _process_pending_replants(self, frame: np.ndarray) -> Tuple[bool, np.ndarray]:
        """推进战斗开局待补种队列：卡槽冷却好就立刻补种，仍在冷却中的留待下轮巡检，超时记录告警。"""
        if not self._pending_replant_cells:
            return True, frame

        now = time.time()
        timeout_sec = float(self.lineup_cfg.get("battle_replant_timeout_sec", 90.0))
        max_fail_retries = max(
            1,
            int(self.lineup_cfg.get("battle_replant_max_attempts", max(5, int(self.lineup_cfg.get("replant_retry_count", 2))))),
        )
        pause_on_fail = bool(self.lineup_cfg.get("pause_on_battle_replant_fail", False))

        latest_frame = frame
        remaining: List[_PendingReplantItem] = []
        failed_notes: List[str] = []

        for item in self._pending_replant_cells:
            spec = item.missing.spec
            status, reason, latest_frame = self.lineup_manager.try_replant_cell_once(
                latest_frame, spec, in_battle=True
            )
            if status == "ok":
                self._battle_replanted_count += 1
                logger.info(
                    "第 %d 关开局补种成功：(%d行%d列) [累计已补 %d 格]",
                    self.current_level,
                    spec.row + 1,
                    spec.col + 1,
                    self._battle_replanted_count,
                )
            elif status == "waiting":
                # 卡槽冷却中属于正常现象，仅在超过整体等待上限后判定该格无法补种（如库存归零/缺阳光）
                if now - item.enqueued_at >= timeout_sec:
                    failed_notes.append(
                        f"{spec.row + 1}行{spec.col + 1}列（卡槽 {spec.slot_indices}）：等待 {int(timeout_sec)} 秒仍不可用（{reason}）"
                    )
                else:
                    logger.debug(
                        "开局补种 (%d行%d列) 等待卡槽冷却就绪: %s",
                        spec.row + 1,
                        spec.col + 1,
                        reason,
                    )
                    remaining.append(item)
            else:
                item.fail_attempts += 1
                if item.fail_attempts >= max_fail_retries or (now - item.enqueued_at >= timeout_sec):
                    failed_notes.append(
                        f"{spec.row + 1}行{spec.col + 1}列（卡槽 {spec.slot_indices}）：{reason}"
                    )
                else:
                    remaining.append(item)

        self._pending_replant_cells = remaining

        if not remaining and self._battle_replanted_count > 0 and not failed_notes:
            logger.info(
                "第 %d 关开局自动补阵全部完成（共补种 %d 格）。",
                self.current_level,
                self._battle_replanted_count,
            )

        if failed_notes:
            detail = "以下开局缺失格子未能完成自动补种：\n" + "\n".join(f"  - {line}" for line in failed_notes)
            logger.warning("第 %d 关开局补阵存在未完成项:\n%s", self.current_level, detail)
            if pause_on_fail:
                keep_going = self._pause_and_alert(
                    title="开局自动补阵未完全成功，需要人工确认",
                    detail=detail,
                    alert_key=f"battle_replant_fail_{self.current_level}",
                    try_pause_game=True,
                )
                return keep_going, latest_frame
            # 默认非阻塞：发送飞书提醒但不中断当前关卡，待下关拿到卡牌补给后继续自动补种
            self.notifier.send_text(
                title=f"第 {self.current_level} 关部分前排补种超时（已继续挂机）",
                content=detail + "\n说明：脚本未停机，将继续打完本关并在后续关卡获得补充后自动补种。",
                alert_key=f"battle_replant_warn_{self.current_level}",
            )

        return True, latest_frame

    def _restart_current_level(self) -> Tuple[bool, str]:
        """执行重新开始当前关卡操作，等待退回本关开始界面（选卡或布阵界面）。

        返回 (是否成功退回开始界面, 失败时的中文原因)。
        """
        method = str(self.safety_cfg.get("restart_method", "pause_restart")).strip().lower()

        # 分支 A：杀后台重开游戏模式（force_stop）
        if method == "force_stop":
            pkg = self._last_game_package or self.adb.get_foreground_package()
            if not self.adb.force_stop_and_relaunch(pkg):
                return False, f"无法强退重启游戏（包名={pkg or '未知'}），请手动处理。"
            time.sleep(6.0)
            return True, ""

        # 分支 B（默认）：点暂停 -> 点暂停菜单里的【重新开始】-> 有二次确认则点【确认】-> 等待回到开始界面
        frame = self.adb.screencap()
        if not self._tap_template_or_fallback(frame, ["btn_pause"], "pause"):
            return False, "未能点击右上角【暂停】按钮，请确认已截取 btn_pause 模板或校准 pause 坐标。"
        time.sleep(0.9)

        # 在暂停菜单中严格只寻找“重新开始”按钮（支持模板 + OCR 兜底），找不到绝不盲点避免误触“放弃关卡”
        pause_frame = self.adb.screencap()
        if not self._tap_template_or_fallback(
            pause_frame,
            ["btn_restart_level"],
            "restart_level",
            ocr_keywords=("重新开始", "重玩"),
        ):
            return (
                False,
                "已暂停游戏，但未匹配到暂停菜单的【重新开始】按钮（请运行 3_截取按钮模板.bat 截取 btn_restart_level）。",
            )
        time.sleep(0.9)

        # 轮询最多 18 秒：若弹出二次确认框自动点击确认（支持模板 + OCR 兜底），直到确认画面已退回本关开始界面
        deadline = time.time() + 18.0
        while time.time() < deadline:
            if self._is_stopped():
                return False, "用户已请求停止挂机。"
            cur_frame = self.adb.screencap()
            confirm_hit = self.matcher.match_any(cur_frame, ["btn_restart_confirm"])
            if confirm_hit is not None:
                logger.info("检测到重开二次确认弹窗，自动点击确认 [%s]", confirm_hit.name)
                self.adb.tap(confirm_hit.cx, confirm_hit.cy)
                time.sleep(1.2)
                continue

            state, _ = self._detect_state(cur_frame)
            if state in (BotState.SELECT_CARDS, BotState.PREPARE_LAWN, BotState.BOSS_BUFF_PICK):
                logger.info("已成功重新开始第 %d 关，当前回到界面: %s", self.current_level, state.value)
                return True, ""

            # OCR 兜底：若未截取 btn_restart_confirm 模板（即便弹窗半透明露出底层暂停键导致 state=IN_BATTLE 也照常识别），
            # 自动识别重开二次确认弹窗的“确定/确认/重新开始”按钮（严禁点击放弃/取消/钻石）
            boxes = ocr_detect_text_boxes(cur_frame)
            joined = " ".join(b.text for b in boxes)
            if (
                boxes
                and not any(bad in joined for bad in ("钻", "购买", "充值", "支付"))
                and any(k in joined for k in ("重新开始", "重新挑战", "重玩", "确定", "确认"))
            ):
                ok_btn = find_ocr_button(
                    boxes,
                    ("确定", "确认", "重新开始", "重玩", "是"),
                    prefer_lower=True,
                )
                if ok_btn is not None:
                    logger.info(
                        "OCR 兜底识别重开二次确认按钮 [%s] -> (%d, %d)",
                        ok_btn.text,
                        ok_btn.cx,
                        ok_btn.cy,
                    )
                    self.adb.tap(ok_btn.cx, ok_btn.cy)
                    time.sleep(1.2)
                    continue

            time.sleep(1.2)

        return False, "已点击【重新开始】，但 18 秒内未检测到退回选卡或布阵开始界面（可能存在未截取的二次确认弹窗 btn_restart_confirm）。"

    def _rollback_boss_swaps_this_level(self, rollback_all_active: bool = False) -> None:
        """回滚本关 Boss 战临时换植物状态与快照绑定，保证重试/重新进入 Boss 关时必先重新换植物再喂豆。

        - rollback_all_active=False：仅回滚本次战斗内存中已换过的格子（局内重开/失败即时回滚）；
        - rollback_all_active=True：额外清理 world_config.json 中上次失败/中断残留的 Boss 临时替换标记（swapped_active=True）。
        """
        if self.world_cfg is None or not self.world_cfg.cell_swaps:
            return
        target_cells = set(self._boss_swapped_cells_this_level)
        if not rollback_all_active and not target_cells:
            return

        rolled_cells: List[Tuple[int, int]] = []
        for t in self.world_cfg.cell_swaps:
            if t.trigger != "boss":
                continue
            in_mem = (t.row, t.col) in target_cells
            stale_active = rollback_all_active and t.restore_on_other_level and t.swapped_active
            if not (in_mem or stale_active):
                continue
            t.swapped_active = False
            rolled_cells.append((t.row, t.col))
            snap = self.lineup_manager.snapshot
            if snap is not None:
                key_str = f"{t.row},{t.col}"
                if t.restore_slot > 0:
                    spec_b = snap.cells.get(key_str)
                    if spec_b is not None:
                        spec_b.slot_indices = [int(t.restore_slot)]
                        if t.restore_boss_feed:
                            spec_b.boss_feed_target = True
                    else:
                        snap.cells[key_str] = CellLineupSpec(
                            row=t.row,
                            col=t.col,
                            slot_indices=[int(t.restore_slot)],
                            monitored=True,
                            boss_feed_target=bool(t.restore_boss_feed),
                            patch_file="",
                        )
                    # 同步将 Boss 临时换植物前备份的普通关原植物小图还原，避免 Boss 植物图残留在普通关基准中
                    if hasattr(self.lineup_manager, "restore_normal_backup_patch"):
                        self.lineup_manager.restore_normal_backup_patch(t.row, t.col)
                elif t.restore_slot == 0:
                    snap.cells.pop(key_str, None)
                    self.lineup_manager._cell_patches.pop(key_str, None)

        if rolled_cells:
            logger.info(
                "已回滚 %d 项 Boss 关临时换植物状态（%s），本关开战将重新先换植物再喂豆",
                len(rolled_cells),
                "、".join(f"{r + 1}行{c + 1}列" for r, c in rolled_cells),
            )
            self._notify_world_cfg_changed()

    def _handle_defeat(self, frame: np.ndarray, meta: Dict[str, Any]) -> bool:
        """处理进入失败界面：保存诊断截图；自动等待吃脑子动画播完弹出结算框，检出免费重开则自动重开，含钻石/复活严格停机告警。"""
        hit_name = str(meta["hit"].name) if meta.get("hit") is not None else "defeat"
        cur_frame = frame
        ocr_boxes = meta.get("ocr_boxes") or ocr_detect_text_boxes(cur_frame)
        joined = " ".join(b.text for b in ocr_boxes) if ocr_boxes else ""
        pay_keywords = ("钻", "复活", "购买", "支付", "充值", "元", "VIP", "商城")
        retry_keywords = ("再试一次", "重新挑战", "重新开始", "重新尝试", "重玩", "再次挑战", "重试")
        has_pay_danger = any(k in joined for k in pay_keywords)
        max_retries = max(1, int(self.safety_cfg.get("max_consecutive_level_retries", 5)))
        allow_restart = bool(self.safety_cfg.get("restart_on_defeat", True))

        # 步骤 1：若允许失败自动重开且当前未见付费字样，最多轮询 8.5 秒等待“僵尸们吃掉了你的脑子”动画结束弹出结算按钮
        free_retry_pt: Optional[Tuple[int, int, str]] = None
        if allow_restart and not has_pay_danger:
            wait_deadline = time.time() + 8.5
            probe_round = 0
            while True:
                probe_round += 1
                tpl_retry = self.matcher.match(cur_frame, "btn_retry_endless")
                if tpl_retry is not None:
                    free_retry_pt = (tpl_retry.cx, tpl_retry.cy, "模板:btn_retry_endless")
                    break
                if ocr_boxes:
                    ocr_btn = find_ocr_button(ocr_boxes, retry_keywords, prefer_lower=True)
                    if ocr_btn is not None:
                        free_retry_pt = (ocr_btn.cx, ocr_btn.cy, f"OCR:{ocr_btn.text}")
                        break

                if self._is_stopped() or time.time() >= wait_deadline:
                    break
                if probe_round == 1:
                    logger.info(
                        "第 %d 关检测到失败界面（当前文字: %s），等待吃脑子动画结束弹出重开按钮（最多 8.5s）...",
                        self.current_level,
                        joined[:60] or "无",
                    )
                time.sleep(1.1)
                cur_frame = self.adb.screencap()
                ocr_boxes = ocr_detect_text_boxes(cur_frame)
                joined = " ".join(b.text for b in ocr_boxes) if ocr_boxes else ""
                if any(k in joined for k in pay_keywords):
                    has_pay_danger = True
                    logger.warning("失败结算弹窗检测到钻石/复活/付费字样 (OCR=%s)，严禁自动点击！", joined[:80])
                    break

        shot_path = self._save_stuck_screenshot(cur_frame)
        shot_note = f"\n失败现场截图: {shot_path}" if shot_path else ""

        # 无论自动重开还是暂停人工接管，关卡失败后游戏均会回退草坪，必须第一时间回滚 Boss 临时换植物状态
        self._rollback_boss_swaps_this_level()

        # 步骤 2：检出明确免费的重新挑战按钮且未达连续失败上限 -> 自动重开
        if allow_restart and (not has_pay_danger) and free_retry_pt is not None:
            self._level_fail_streak += 1
            if self._level_fail_streak < max_retries:
                logger.warning(
                    "第 %d 关进入失败界面（连续第 %d/%d 次），检测到免费重开按钮 [%s] -> (%d, %d)，自动重开本关！%s",
                    self.current_level,
                    self._level_fail_streak,
                    max_retries,
                    free_retry_pt[2],
                    free_retry_pt[0],
                    free_retry_pt[1],
                    shot_note.replace("\n", " | "),
                )
                self._reset_battle_runtime_state()
                self._replanted_for_level = -1
                self._cell_swaps_done_for_level = -1
                self._right_flag_clicked_for_level = -1
                self.adb.tap(free_retry_pt[0], free_retry_pt[1], delay=False)
                self._mark_expected_screen("失败界面自动重开")
                time.sleep(1.5)
                return True
            return self._pause_and_alert(
                title=f"第 {self.current_level} 关连续 {self._level_fail_streak} 次失败，已暂停等待人工处理",
                detail=f"命中 [{hit_name}]，已达连续重试上限 ({max_retries} 次)。画面文字: {joined[:120] or '无'}{shot_note}",
                alert_key=f"defeat_streak_{self.current_level}",
                try_pause_game=False,
            )

        return self._pause_and_alert(
            title="关卡失败（防线失守）",
            detail=(
                f"命中失败界面 [{hit_name}]"
                f"{'（检测到钻石复活/付费字样，已严禁自动点击）' if has_pay_danger else '（等待弹窗后仍未检出免费重开按钮，请人工处理）'}。\n"
                f"画面文字: {joined[:120] or '无'}{shot_note}"
            ),
            alert_key="defeat",
            try_pause_game=False,
        )

    def _handle_level_retry_or_halt(self, reason: str, alert_key: str) -> bool:
        """统一处理单关异常重开与“连续 N 次未通过回开始界面暂停并发飞书”逻辑。"""
        max_retries = max(1, int(self.safety_cfg.get("max_consecutive_level_retries", 5)))
        self._level_fail_streak += 1
        logger.warning(
            "第 %d 关触发重开判定（连续第 %d/%d 次未通过），原因: %s",
            self.current_level,
            self._level_fail_streak,
            max_retries,
            reason,
        )

        # 若本关 Boss 战刚执行过临时换植物且即将重开本关，同步回滚 swapped_active 与绑定，保证重试本关时重新执行换植物
        self._rollback_boss_swaps_this_level()

        # 重置本关单局状态缓存，但保留 current_level 与 _level_fail_streak
        self._reset_battle_runtime_state()
        self._replanted_for_level = -1
        self._cell_swaps_done_for_level = -1
        self._right_flag_clicked_for_level = -1

        # 无论是否已达上限，均先重新退回本关开始界面，确保人工接管时也在干净的开局状态
        ok, err_detail = self._restart_current_level()
        if not ok:
            return self._pause_and_alert(
                title=f"第 {self.current_level} 关自动重开失败（第 {self._level_fail_streak}/{max_retries} 次）",
                detail=f"触发原因: {reason}\n重开失败说明: {err_detail}",
                alert_key=f"restart_fail_{self.current_level}",
                try_pause_game=False,
            )

        self._mark_expected_screen("重开退回开始界面")

        # 未达到连续上限：直接放行让主循环从开始界面自动重试本关
        if self._level_fail_streak < max_retries:
            logger.info(
                "第 %d 关已退回开始界面，即将自动开始第 %d 次重试（上限 %d 次）。",
                self.current_level,
                self._level_fail_streak + 1,
                max_retries,
            )
            return True

        # 连续达到上限（默认 5 次）：停在本关开始界面不点开打，并发送飞书纯文本通知人工接管
        return self._pause_and_alert(
            title=f"第 {self.current_level} 关连续 {self._level_fail_streak} 次未通过，已退回开始界面暂停",
            detail=(
                f"最近一次触发原因: {reason}\n"
                f"脚本已自动重新开始并停留在第 {self.current_level} 关开始界面（不会继续进战），请您亲自接管处理！"
            ),
            alert_key=f"streak_halt_{alert_key}_{self.current_level}",
            try_pause_game=False,
        )

    def _handle_in_battle(self, frame: np.ndarray, meta: Dict[str, Any]) -> bool:
        """处理战斗进行中巡检：开局补空位、二倍速、按行存活数重开、推车失守、Boss 喂豆与能量花补豆。"""
        now = time.time()
        if self._battle_started_at <= 0:
            self._reset_battle_runtime_state()
            self._battle_started_at = now
            snap = self.lineup_manager.snapshot
            if snap is None:
                feed_cells: List[Tuple[int, int]] = []
            elif self.is_boss_level:
                feed_cells = [(r + 1, c + 1) for r, c in snap.get_boss_feed_cells()]
            else:
                use_boss_norm = bool(self.normal_feed_cfg.get("use_boss_feed_cells", True))
                feed_cells = [(r + 1, c + 1) for r, c in snap.get_normal_feed_cells(use_boss_fallback=use_boss_norm)]
            normal_feed_on = bool(self.normal_feed_cfg.get("enabled", False))
            normal_ranges = self._parse_normal_feed_ranges() if normal_feed_on else []
            init_swaps, init_deferred = (
                self._get_cell_swap_work_items(emit_warnings=False)
                if (self.world_cfg is not None and self.world_cfg.cell_swaps and self._cell_swaps_done_for_level != self.current_level)
                else ([], [])
            )
            if init_swaps:
                swap_preview_str = str(
                    [f"({t.row + 1}行{t.col + 1}列:{'复' if m == 'restore' else '换'}#{ds if ds > 0 else '空'})" for m, t, ds in init_swaps]
                )
            elif self.world_cfg is not None and self.world_cfg.cell_swaps:
                # 若配置了换植物规则但本关待执行为空，直接打印原因摘要，方便排查起效关/停用/时机/残留状态
                total_r = len(self.world_cfg.cell_swaps)
                off_cnt = sum(1 for t in self.world_cfg.cell_swaps if not t.enabled)
                def_cnt = len(init_deferred)
                act_cnt = sum(1 for t in self.world_cfg.cell_swaps if t.enabled and t.swapped_active)
                swap_preview_str = f"无(共{total_r}条规则未触发:停用={off_cnt},未达起效关={def_cnt},已标Boss态={act_cnt})"
            else:
                swap_preview_str = "无"
            logger.info(
                "第 %d 关 (%s) 进入战斗 | Boss喂豆=%s | 普通关进度喂豆=%s%s | 生效喂豆格=%s | 待换植物=%s | 豆槽数=%d | 能量花补豆=%s(槽=%s)",
                self.current_level,
                "Boss关" if self.is_boss_level else "普通关",
                bool(self.boss_cfg.get("auto_feed_plant_food", True)),
                normal_feed_on,
                f"{normal_ranges}" if normal_feed_on else "",
                feed_cells,
                swap_preview_str,
                len(self.profile.plant_food_rects),
                bool(self.boss_cfg.get("enable_power_lily", True)),
                self._get_power_lily_slots(),
            )

        latest_frame = frame

        # 步骤 1：若画面出现 Boss 血条，立即确认本关为 Boss 关（并重置换植物完成标记以确保 Boss 换植物立即生效）
        if meta.get("boss_bar_hit") is not None and not self.is_boss_level:
            logger.info("战斗中识别到 Boss 血条，切换为 Boss 关策略（优先换植物 -> 喂豆 -> 缺豆补花）")
            self.is_boss_level = True
            self._cell_swaps_done_for_level = -1
            self._cell_swap_attempts_for_level = 0

        # 步骤 1.2：进战第一时间等待开局过场结束并优先开启二倍速
        # 关键防抢跑保护：开局播“准备/安放/植物”过场时右上角会先出现 btn_pause，此时加速键与右侧旗子均尚未出现；
        # 即使未截取 btn_speed_on 模板，也不能在第 0 秒把“暂未看到 btn_speed_off”误判为“已开二倍速”，
        # 必须等待实际点掉 btn_speed_off，或等满过场超时窗口(6.5s)再放行，根治过场期提前点空旗子/喂豆/换植物。
        auto_speed = self._should_use_speed_up()
        speed_ready = True
        # 开局“准备/安放/植物”镜头回拉动画实测可达 7~10s，放宽超时上限至 11.5s，杜绝在过场中途提前扫描阵型或抢点
        hud_wait_timeout_sec = 11.5
        if auto_speed and self.matcher.has_template("btn_speed_off"):
            speed_off = self.matcher.match(latest_frame, "btn_speed_off")
            if speed_off is not None:
                self._speed_btn_pt = (speed_off.cx, speed_off.cy)
                if self._speed_up_attempts < 4:
                    self._speed_up_attempts += 1
                    logger.info("检测到未开启二倍速，进战优先点击加速（第 %d 次）", self._speed_up_attempts)
                    self.adb.tap(speed_off.cx, speed_off.cy, delay=False)
                    time.sleep(0.4)
                    latest_frame = self.adb.screencap()
                    if self.matcher.match(latest_frame, "btn_speed_off") is None:
                        was_really_confirmed = self._speed_up_really_confirmed
                        ts_confirmed = time.time()
                        self._speed_up_really_confirmed = True
                        self._speed_up_attempts = 0
                        speed_ready = True
                        # 本关首次真正切换二倍速成功：锁定真实 HUD 就绪与豆槽稳定基准时间
                        if not was_really_confirmed:
                            self._speed_up_confirmed_at = ts_confirmed
                            self._battle_hud_ready_at = ts_confirmed
                            # 若先前因过场超时提前误点过右侧旗子且仍在开局 18s 内，重置标记以便在真正开战后补点
                            if ts_confirmed - self._battle_started_at <= 18.0:
                                if self._right_flag_clicked_for_level == self.current_level:
                                    logger.info(
                                        "第 %d 关：首次确认二倍速开启（过场刚结束），重置过场期右侧旗子标记以便重新点击",
                                        self.current_level,
                                    )
                                self._right_flag_clicked_for_level = -1
                                self._right_flag_attempts = 0
                                self._next_right_flag_try_at = 0.0
                                # 若过场超时曾提前跑过一次空结果补阵扫描，过场刚结束立即允许在稳定草坪上重新体检一次
                                if (
                                    self._replanted_for_level == self.current_level
                                    and self._battle_replanted_count == 0
                                    and not self._pending_replant_cells
                                ):
                                    logger.info(
                                        "第 %d 关：过场刚结束，重置过场期阵型扫描标记以便在稳定画面重新补阵体检",
                                        self.current_level,
                                    )
                                    self._replanted_for_level = -1
                            logger.info("二倍速已确认开启，战斗 HUD 已就绪（待底部豆槽稳定后开始检测能量豆）")
                    else:
                        speed_ready = False
                        logger.debug("点击二倍速后仍显示未加速（疑似仍在开局过场），下拍继续优先开启二倍速")
                else:
                    if self._speed_up_confirmed_at <= 0:
                        ts_fallback = time.time()
                        self._speed_up_confirmed_at = ts_fallback
                        self._battle_hud_ready_at = ts_fallback
                        logger.warning("连续 %d 次点击二倍速未切换，已放行后续巡检防卡死", self._speed_up_attempts)
                    speed_ready = True
            else:
                if self.matcher.has_template("btn_speed_on"):
                    speed_on_hit = self.matcher.match(latest_frame, "btn_speed_on")
                    if speed_on_hit is not None:
                        self._speed_btn_pt = (speed_on_hit.cx, speed_on_hit.cy)
                        if not self._speed_up_really_confirmed:
                            ts_on = time.time()
                            self._speed_up_really_confirmed = True
                            self._speed_up_confirmed_at = ts_on
                            self._battle_hud_ready_at = ts_on
                            logger.info("检测到二倍速已处于开启状态，战斗界面已就绪")
                        self._speed_up_attempts = 0
                        speed_ready = True
                    elif now - self._battle_started_at >= hud_wait_timeout_sec:
                        if self._speed_up_confirmed_at <= 0:
                            ts_to = time.time()
                            self._speed_up_confirmed_at = ts_to
                            self._battle_hud_ready_at = ts_to
                        speed_ready = True
                    else:
                        speed_ready = False
                else:
                    # 未截取 btn_speed_on 模板时：必须等本关实际点掉过 btn_speed_off，或等满过场超时窗口才放行
                    if self._speed_up_really_confirmed:
                        speed_ready = True
                    elif now - self._battle_started_at >= hud_wait_timeout_sec:
                        if self._speed_up_confirmed_at <= 0:
                            ts_to = time.time()
                            self._speed_up_confirmed_at = ts_to
                            self._battle_hud_ready_at = ts_to
                            logger.info(
                                "第 %d 关：进战已满 %.1fs 未见未加速图标，判定过场已结束并放行战斗巡检",
                                self.current_level,
                                now - self._battle_started_at,
                            )
                        speed_ready = True
                    else:
                        speed_ready = False
                        logger.debug(
                            "第 %d 关：开局过场等待加速键出现 (%.1f/%.1fs)，暂不提前点击右侧旗子/喂豆/换植物",
                            self.current_level,
                            now - self._battle_started_at,
                            hud_wait_timeout_sec,
                        )
        else:
            # 二倍速已关闭（全局 1 倍速或当前 Boss 关设为保持 1 倍速）或未截取 btn_speed_off 模板
            if not auto_speed:
                slow_reason = (
                    "Boss关不开启二倍速"
                    if (
                        self.is_boss_level
                        and bool(self.bot_cfg.get("boss_disable_speed_up", False))
                        and bool(self.bot_cfg.get("auto_speed_up", True))
                    )
                    else "二倍速开关已关闭"
                )
                slowed_now, latest_frame = self._try_switch_to_1x_speed(latest_frame, slow_reason)
                if slowed_now and self._battle_hud_ready_at <= 0:
                    self._battle_hud_ready_at = time.time()
                if (
                    not slowed_now
                    and not self._warned_no_speed_on_tpl
                    and not self.matcher.has_template("btn_speed_on")
                    and self._speed_btn_pt is None
                    and "speed_up" not in self.profile.buttons
                ):
                    self._warned_no_speed_on_tpl = True
                    logger.info(
                        "提示：%s（1 倍速模式）；尚未记录加速键坐标（且未截 btn_speed_on），下一关出现未加速图标后将自动记忆，或可在模板工具截取 btn_speed_on。",
                        slow_reason,
                    )
            # 1 倍速模式下若存在 btn_speed_off 模板，用其首次出现作为过场结束、战斗 HUD 就绪信号（超时 6.5s 兜底）
            if self._battle_hud_ready_at <= 0:
                if self.matcher.has_template("btn_speed_off"):
                    speed_off_1x = self.matcher.match(latest_frame, "btn_speed_off")
                    if speed_off_1x is not None:
                        self._speed_btn_pt = (speed_off_1x.cx, speed_off_1x.cy)
                        self._battle_hud_ready_at = time.time()
                    elif now - self._battle_started_at >= hud_wait_timeout_sec:
                        self._battle_hud_ready_at = time.time()
                else:
                    self._battle_hud_ready_at = self._battle_started_at
            if self._battle_hud_ready_at > 0:
                if self._speed_up_confirmed_at <= 0:
                    self._speed_up_confirmed_at = self._battle_hud_ready_at
                speed_ready = True
            else:
                speed_ready = False

        if auto_speed and speed_ready and self._battle_hud_ready_at <= 0:
            self._battle_hud_ready_at = (
                self._speed_up_confirmed_at if self._speed_up_confirmed_at > 0 else time.time()
            )

        # 步骤 1.3：开局自动点击右侧旗子（等待过场结束 HUD 就绪后按延迟点击；
        # 优先匹配 btn_right_flag 模板验证消失；无模板时使用 right_flag 固定坐标并在点击后做局部变化校验，防过场点空）
        hud_ready = speed_ready and (self._battle_hud_ready_at > 0)
        if (
            hud_ready
            and bool(self.bot_cfg.get("click_right_flag_on_start", False))
            and self._right_flag_clicked_for_level != self.current_level
        ):
            now_flag = time.time()
            flag_ref_ts = self._battle_hud_ready_at if self._battle_hud_ready_at > 0 else self._battle_started_at
            if self.matcher.has_template("btn_right_flag"):
                if (now_flag - flag_ref_ts <= 25.0) and self._right_flag_attempts < 3:
                    flag_hit = self.matcher.match(latest_frame, "btn_right_flag")
                    if flag_hit is not None:
                        self._right_flag_attempts += 1
                        logger.info(
                            "第 %d 关：检测到开局右侧旗子 [btn_right_flag] (score=%.3f)，点击 -> (%d, %d) [第 %d 次]",
                            self.current_level,
                            flag_hit.score,
                            flag_hit.cx,
                            flag_hit.cy,
                            self._right_flag_attempts,
                        )
                        self.adb.tap(flag_hit.cx, flag_hit.cy, delay=False)
                        time.sleep(0.30)
                        latest_frame = self.adb.screencap_fast()
                        if self.matcher.match(latest_frame, "btn_right_flag") is None or self._right_flag_attempts >= 3:
                            self._right_flag_clicked_for_level = self.current_level
            elif (not self.is_boss_level) and ("right_flag" in self.profile.buttons):
                flag_delay = max(0.0, float(self.bot_cfg.get("right_flag_delay_sec", 1.5)))
                elapsed_hud = now_flag - flag_ref_ts
                # 进度与窗口防误点：波次进度已推进 (>=5%) 跳过；若明确进度仍为 0%（如开局先补了一次能量花耗时 10s），放宽窗口至 38s
                prog_now: Optional[float] = self._last_stable_progress
                if prog_now is None and self.profile.progress_bar_rect is not None:
                    direction = str(self.normal_feed_cfg.get("progress_direction", "right_to_left"))
                    prog_now = read_level_progress_percent(
                        latest_frame, self.profile.progress_bar_rect, direction=direction
                    )
                max_flag_window = 38.0 if (prog_now is not None and prog_now < 1.0) else 18.0
                if (prog_now is not None and prog_now >= 5.0) or elapsed_hud > max_flag_window:
                    logger.info(
                        "第 %d 关：波次已推进或已过开局窗口（进度=%s, HUD就绪%.1fs），跳过开局右侧旗子点击",
                        self.current_level,
                        f"{prog_now:.1f}%" if prog_now is not None else "未知",
                        elapsed_hud,
                    )
                    self._right_flag_clicked_for_level = self.current_level
                elif (
                    elapsed_hud >= flag_delay
                    and now_flag >= self._next_right_flag_try_at
                    and self._right_flag_attempts < 3
                ):
                    fpt = self.profile.buttons["right_flag"]
                    self._right_flag_attempts += 1
                    # 裁取旗子中心周围 76x76 局部区域，点击前后对比像素均差，确认是否真正点掉了旗子
                    h_img, w_img = latest_frame.shape[:2]
                    half_box = 38
                    flag_roi = Rect(
                        x1=max(0, fpt.x - half_box),
                        y1=max(0, fpt.y - half_box),
                        x2=min(w_img, fpt.x + half_box),
                        y2=min(h_img, fpt.y + half_box),
                    )
                    before_patch = crop_rect(latest_frame, flag_roi)
                    logger.info(
                        "第 %d 关：开局点击已标定的右侧旗子坐标 -> (%d, %d) (HUD就绪+%.1fs, 延迟=%.1fs, 第 %d/3 次)",
                        self.current_level,
                        fpt.x,
                        fpt.y,
                        elapsed_hud,
                        flag_delay,
                        self._right_flag_attempts,
                    )
                    self.adb.tap(fpt.x, fpt.y, delay=False)
                    time.sleep(0.35)
                    latest_frame = self.adb.screencap_fast()
                    after_patch = crop_rect(latest_frame, flag_roi)
                    patch_diff = compute_frame_diff_score(before_patch, after_patch)
                    if patch_diff >= 8.0 or self._right_flag_attempts >= 3:
                        if patch_diff >= 8.0:
                            logger.info(
                                "第 %d 关：右侧旗子点击已确认生效 (局部画面变化 diff=%.1f >= 8.0)",
                                self.current_level,
                                patch_diff,
                            )
                        else:
                            logger.info(
                                "第 %d 关：右侧旗子已达最大补点次数 (3/3, diff=%.1f)，结束本关开局点旗子",
                                self.current_level,
                                patch_diff,
                            )
                        self._right_flag_clicked_for_level = self.current_level
                    else:
                        # 局部画面几乎无变化：可能旗子尚未滑出或点击被吞，间隔 1.8s 后下拍自动补点
                        self._next_right_flag_try_at = time.time() + 1.8
                        logger.info(
                            "第 %d 关：点击右侧旗子后局部无明显变化 (diff=%.1f < 8.0，疑似旗子未出或点击被吞)，将在下拍自动补点",
                            self.current_level,
                            patch_diff,
                        )
            elif (not self.is_boss_level) and (not self._warned_no_right_flag):
                self._warned_no_right_flag = True
                logger.info(
                    "提示：已开启【开局自动点击右侧旗子】，但尚未标定坐标或截取模板；请到【设备/校准/飞书】点【7. 标定右侧旗子坐标】或截取 btn_right_flag。"
                )

        # 步骤 2（最高安全优先）：每拍必先运行【Boss血条追踪 + 小推车基线锁定 + 按行存活数重开 + 小推车失守重开】
        # 严禁放在喂豆/换植物早退之后，彻底杜绝 Boss 关喂豆循环跳过安全监测导致未触发失败重开
        if self.is_boss_level and speed_ready:
            self._update_boss_hp_status(latest_frame, boss_bar_hit=meta.get("boss_bar_hit"))
        # 步骤 2.0（Boss 后普通关残留植物视觉自愈）：若刚打完 Boss 进入普通关（如第 86 关），且因异常/手工接管/重启导致
        # swapped_active=False 但画面上该格明显仍残留非原植物（与普通关基准 sim<0.56 且非空地 det>=0.45），自动拉起恢复流程！
        if (
            (not self.is_boss_level)
            and speed_ready
            and self.current_level > 1
            and self._is_scheduled_boss_level(self.current_level - 1)
            and self._post_boss_restore_checked_level != self.current_level
            and self.world_cfg is not None
            and self.world_cfg.cell_swaps
            and self.lineup_manager.snapshot is not None
            and (self._battle_hud_ready_at <= 0 or (now - self._battle_hud_ready_at) >= 0.8)
        ):
            self._post_boss_restore_checked_level = self.current_level
            healed_cells: List[str] = []
            ign_chk = self._get_ignored_replant_slots_set()
            for t_chk in self.world_cfg.cell_swaps:
                if (
                    (not t_chk.enabled)
                    or t_chk.trigger != "boss"
                    or (not t_chk.restore_on_other_level)
                    or t_chk.swapped_active
                    or t_chk.restore_slot <= 0
                    or self.current_level < max(1, int(t_chk.min_level))
                ):
                    continue
                k_chk = f"{t_chk.row},{t_chk.col}"
                ref_p = self.lineup_manager._cell_patches.get(k_chk)
                spec_chk = self.lineup_manager.snapshot.cells.get(k_chk)
                eff_chk = [s for s in spec_chk.slot_indices if s not in ign_chk] if spec_chk is not None else []
                if ref_p is None or eff_chk != [t_chk.restore_slot]:
                    continue
                cur_p = crop_rect(latest_frame, self.profile.get_cell_rect(t_chk.row, t_chk.col))
                sim_chk = compare_patch_similarity(cur_p, ref_p)
                det_chk = compute_patch_detail_ratio(cur_p, ref_p)
                if sim_chk < 0.56 and det_chk >= 0.45:
                    t_chk.swapped_active = True
                    healed_cells.append(f"{t_chk.row + 1}行{t_chk.col + 1}列(sim={sim_chk:.2f}/det={det_chk:.2f}->复#{t_chk.restore_slot})")
            if healed_cells:
                self._cell_swaps_done_for_level = -1
                logger.info(
                    "第 %d 关 (Boss后普通关) 视觉自检发现 %d 格疑似残留 Boss 植物，已自动触发恢复原普通关植物：%s",
                    self.current_level,
                    len(healed_cells),
                    "、".join(healed_cells),
                )

        lineup_enabled = bool(self.lineup_cfg.get("enabled", True)) and self.lineup_manager.snapshot is not None
        start_replant_delay = float(self.lineup_cfg.get("battle_start_replant_delay_sec", 5.0))
        start_scan_done = (not lineup_enabled) or (self._replanted_for_level == self.current_level)
        pending_work_items = (
            self._get_cell_swap_work_items(emit_warnings=False)[0]
            if (self.world_cfg is not None and self.world_cfg.cell_swaps and self._cell_swaps_done_for_level != self.current_level)
            else []
        )
        pending_swaps_now = bool(pending_work_items)
        pending_swap_cells = {(t.row, t.col) for _, t, _ in pending_work_items}
        snap_now = self.lineup_manager.snapshot
        boss_feed_cells_now = set(snap_now.get_boss_feed_cells()) if (snap_now is not None and self.is_boss_level) else set()

        # 安全防线 2.1：小推车基线锁定（Boss 关满 3.5s 且二倍速就绪即尽早锁定，绝不死等补阵完成才开启推车保护）
        mower_lock_delay = min(start_replant_delay, 3.5) if self.is_boss_level else start_replant_delay
        if speed_ready and (not self._mowers_baseline_locked) and (now - self._battle_started_at >= mower_lock_delay):
            self._battle_initial_mowers = self.lineup_manager.check_alive_lawnmowers(latest_frame)
            self._mowers_baseline_locked = True
            if self._battle_initial_mowers is not None:
                logger.info(
                    "第 %d 关小推车基线已锁定: 存活行=%s",
                    self.current_level,
                    [r + 1 for r in self._battle_initial_mowers],
                )

        # 安全防线 2.2：按行（第 1~5 行）统计存活植物数（各行之间为【或】关系：任意一行存活数 < 设定最少棵数，连续命中 N 帧即触发局内重开）
        # 无论是否开启开局补阵，都必须等 speed_ready 且离开开局镜头平移期（>=min(start_replant_delay, 3.5s)）再检测，杜绝 0 秒镜头偏移误判
        watch_min_map = self._get_watch_row_min_alive()
        watch_boss_only = bool(self.safety_cfg.get("watch_damage_boss_only", False))
        watch_scope_ok = self.is_boss_level or (not watch_boss_only)
        confirm_needed = max(1, int(self.safety_cfg.get("damage_confirm_frames", 2)))
        min_watch_elapsed = min(start_replant_delay, 3.5)
        boss_watch_delay = min(start_replant_delay, 4.0) + 1.5
        damage_watch_ready = speed_ready and (now - self._battle_started_at >= min_watch_elapsed) and (
            start_scan_done or (self.is_boss_level and (now - self._battle_started_at >= boss_watch_delay))
        )
        if damage_watch_ready and watch_scope_ok and watch_min_map:
            watch_rows_1b = sorted(watch_min_map.keys())
            pending_replant_keys = {(it.missing.row, it.missing.col) for it in self._pending_replant_cells}
            skip_watch_keys = pending_replant_keys | pending_swap_cells
            # 统计各行当前在场有效植物总数（排除已在开局补种队列的空位，既不误伤补种期又能准确反映新增失守）
            row_totals = self.lineup_manager.count_monitored_cells_by_row(
                watch_rows_1b,
                skip_cells=pending_replant_keys,
            )
            damaged_cells = [
                m
                for m in self.lineup_manager.detect_damaged_cells_in_rows(latest_frame, watch_rows_1b)
                if (m.row, m.col) not in skip_watch_keys
            ]
            damaged_by_row: Dict[int, List[MissingCell]] = {}
            for m in damaged_cells:
                damaged_by_row.setdefault(m.row + 1, []).append(m)

            breached_rows: Dict[int, Tuple[int, int, int, List[MissingCell]]] = {}
            partial_diag_parts: List[str] = []
            for row_1b, req_min in sorted(watch_min_map.items()):
                row_total = row_totals.get(row_1b, 0)
                if row_total <= 0:
                    continue
                # 有效下限不超过该行实际有效植物总数，避免未种满格的行误判重开
                eff_min = min(req_min, row_total)
                row_dmg = damaged_by_row.get(row_1b, [])
                alive_now = max(0, row_total - len(row_dmg))
                if alive_now < eff_min:
                    breached_rows[row_1b] = (alive_now, row_total, eff_min, row_dmg)
                elif row_dmg:
                    dmg_s = ",".join(f"{m.row + 1}行{m.col + 1}列" for m in row_dmg)
                    partial_diag_parts.append(f"{row_1b}行存活{alive_now}/{row_total}(<{eff_min}重开,已损:{dmg_s})")

            if partial_diag_parts and (not breached_rows) and (now - self._last_row_watch_diag_at >= 8.0):
                self._last_row_watch_diag_at = now
                logger.info("按行监控状态（任一行达标即重开）: %s", " | ".join(partial_diag_parts))

            # 清理本帧已恢复达标的行计数，按行累计连续不足帧数
            for prev_row in list(self._battle_row_damage_hits.keys()):
                if prev_row not in breached_rows:
                    del self._battle_row_damage_hits[prev_row]

            confirmed_notes: List[str] = []
            for row_1b, (alive_now, row_total, eff_min, row_dmg) in sorted(breached_rows.items()):
                hits = self._battle_row_damage_hits.get(row_1b, 0) + 1
                self._battle_row_damage_hits[row_1b] = hits
                dmg_brief = "、".join(
                    f"{m.row + 1}行{m.col + 1}列(sim={m.baseline_sim:.2f}/emp={m.empty_sim:.2f}/det={m.detail_ratio:.2f})"
                    for m in row_dmg
                )
                logger.info(
                    "监控行第 %d 行存活植物不足：当前存活 %d/%d 棵 (< 最少 %d 棵，受损: %s) | 连续命中=%d/%d",
                    row_1b,
                    alive_now,
                    row_total,
                    eff_min,
                    dmg_brief,
                    hits,
                    confirm_needed,
                )
                if hits >= confirm_needed:
                    short_cells = "、".join(f"{m.row + 1}行{m.col + 1}列" for m in row_dmg)
                    confirmed_notes.append(f"第{row_1b}行仅剩{alive_now}/{row_total}棵(<{eff_min}棵，受损:{short_cells})")

            if confirmed_notes:
                return self._handle_level_retry_or_halt(
                    reason="；".join(confirmed_notes),
                    alert_key="row_damage",
                )

        # 安全防线 2.3：小推车失守即时保护（只要基线已锁定即每拍监测，连丢 N 帧立即暂停重开）
        if (
            self._mowers_baseline_locked
            and bool(self.safety_cfg.get("pause_on_mower_loss", True))
            and self._battle_initial_mowers is not None
        ):
            scores = self.lineup_manager.measure_lawnmower_scores(latest_frame)
            if scores is not None:
                mower_th = float(self.safety_cfg.get("lawnmower_match_threshold", 0.52))
                mower_confirm = max(1, int(self.safety_cfg.get("mower_confirm_frames", 3)))
                missing_now = [r for r in self._battle_initial_mowers if scores.get(r, 1.0) < mower_th]
                # 全屏闪光/弹窗/画面切换保护：4~5 行小推车同一帧同时掉分必为特效或过场遮挡，忽略本帧
                if len(missing_now) >= 4 and len(self._battle_initial_mowers) >= 4:
                    logger.debug(
                        "本帧 %d 行小推车同时低于阈值（疑似全屏闪光/横幅/切换动画），已忽略防误判",
                        len(missing_now),
                    )
                    missing_now = []
                missing_set = set(missing_now)

                for prev_row in list(self._battle_mower_miss_hits.keys()):
                    if prev_row not in missing_set:
                        del self._battle_mower_miss_hits[prev_row]

                confirmed_lost: List[int] = []
                if missing_now:
                    all_scores_str = ", ".join(f"第{k + 1}行={v:.2f}" for k, v in sorted(scores.items()))
                    for r in missing_now:
                        hits = self._battle_mower_miss_hits.get(r, 0) + 1
                        self._battle_mower_miss_hits[r] = hits
                        logger.info(
                            "小推车疑似消失 第%d行: sim=%.3f (阈值%.2f), 连续命中=%d/%d | 全行分数: %s",
                            r + 1,
                            scores.get(r, 0.0),
                            mower_th,
                            hits,
                            mower_confirm,
                            all_scores_str,
                        )
                        if hits >= mower_confirm:
                            confirmed_lost.append(r)

                if confirmed_lost:
                    lost_rows = sorted(confirmed_lost)
                    lost_str = "、".join(f"第{r + 1}行({scores.get(r, 0.0):.2f})" for r in lost_rows)
                    debug_img = self.lineup_manager.save_mower_debug_image(
                        latest_frame, scores, lost_rows, mower_th, self.current_level
                    )
                    if debug_img:
                        logger.warning("小推车触发诊断截图已保存: %s", debug_img)
                    self._battle_initial_mowers = [
                        r for r in self._battle_initial_mowers if r not in set(lost_rows)
                    ]
                    for r in lost_rows:
                        self._battle_mower_miss_hits.pop(r, None)

                    shot_note = f"（诊断截图: {debug_img}）" if debug_img else ""
                    if bool(self.safety_cfg.get("restart_on_mower_loss", True)):
                        return self._handle_level_retry_or_halt(
                            reason=f"战斗中连续 {mower_confirm} 帧检测到 {lost_str} 小推车触发{shot_note}",
                            alert_key="mower_loss",
                        )
                    return self._pause_and_alert(
                        title="防线预警：检测到小推车触发",
                        detail=(
                            f"战斗中连续 {mower_confirm} 帧检测到 {lost_str} 小推车消失，"
                            f"已尝试立刻暂停游戏以防判负，请及时接管救场！{shot_note}"
                        ),
                        alert_key=f"mower_loss_{self.current_level}",
                        try_pause_game=True,
                    )

        # 步骤 3（严格有序 + 单拍互斥动作阶段机）：
        # Boss 关黄金节奏：A 先极速全量换完所有待换植物（[豆]格排首位，tap_batch 单格~1.1s，5格约5~6s一口气换完）-> B 立刻喂豆满火力控 Boss -> C 补阵 -> D 常规喂豆 -> E 能量花补豆
        # 凡本拍执行了任一实际点击动作，立即结束本拍，下拍先跑步骤 2 安全防线再用全新画面推进，绝不混跑、不留安全盲区！
        tick_action_ts = time.time()
        boss_feed_delay = float(self.boss_cfg.get("boss_feed_start_delay_sec", 2.0))
        if self.is_boss_level:
            # Boss 关一旦真正确认 HUD 就绪（2x 开启成功，或 Boss 1x 模式已检出加速键/切回 1x），即可按 boss_feed_delay 立刻开始极速铲换
            hud_confirmed_now = self._speed_up_really_confirmed or ((not auto_speed) and self._battle_hud_ready_at > 0)
            swap_delay = min(
                start_replant_delay,
                boss_feed_delay if hud_confirmed_now else max(1.8, boss_feed_delay),
            )
        else:
            swap_delay = start_replant_delay

        # 阶段 A（最高动作优先）：进关先按序极速换完全部待换植物（[豆]喂豆格最先换，其余格紧随其后一气呵成），全部换完后下一拍立刻开始喂豆！
        if pending_swaps_now:
            if not speed_ready:
                return True
            if now - self._battle_started_at < swap_delay:
                return True
            if self._ensure_visual_baselines(latest_frame):
                self._replanted_for_level = self.current_level
            latest_frame = self._run_cell_swaps(latest_frame, in_battle=True, max_items=0)
            return True

        # 阶段 B（全部待换植物换完后满火力压制僵王）：若开启「Boss 关优先先喂豆」，立刻喂豆控 Boss
        boss_feed_first = bool(self.boss_cfg.get("boss_feed_first", True))
        if speed_ready and self.is_boss_level and boss_feed_first:
            need_yield_for_replant = (
                lineup_enabled
                and (not start_scan_done)
                and (now - self._battle_started_at >= start_replant_delay)
                and (self._boss_feeds_this_level >= 1)
            )
            if not need_yield_for_replant:
                fed_early = self._try_feed_plant_food(latest_frame)
                if not fed_early and self._last_feed_action_at >= tick_action_ts and boss_feed_cells_now:
                    min_feed_fails = min(self._feed_cell_fail_counts.get(cell, 0) for cell in boss_feed_cells_now)
                    if min_feed_fails >= 5:
                        return self._handle_level_retry_or_halt(
                            reason=f"Boss 关所有喂豆目标格均连续 {min_feed_fails} 次喂豆未生效（核心攻击格疑似全毁）",
                            alert_key="boss_feed_deadlock",
                        )
                if fed_early or self._last_feed_action_at >= tick_action_ts:
                    return True

        # 阶段 C：开局单次视觉基线补齐、开局被吃空位巡检与非阻塞冷却队列推进
        # 必须等待 speed_ready 且 HUD 就绪落稳（>=0.8s），彻底杜绝“准备/安放/植物”过场镜头平移期间提前误扫阵型！
        replant_acted = False
        replant_hud_settled = speed_ready and (
            self._battle_hud_ready_at <= 0 or (now - self._battle_hud_ready_at) >= 0.8
        )
        if replant_hud_settled and (now - self._battle_started_at >= start_replant_delay):
            if self._ensure_visual_baselines(latest_frame):
                self._replanted_for_level = self.current_level
                start_scan_done = True

        if lineup_enabled and self._replanted_for_level != self.current_level:
            if replant_hud_settled and (now - self._battle_started_at >= start_replant_delay):
                prev_cnt = self._battle_replanted_count
                keep_going, scanned_frame = self._run_battle_start_replant_scan()
                if not keep_going:
                    return False
                if scanned_frame is None:
                    # 补阵扫描因监控行严重受损触发重开后，立刻结束本拍等待下一轮回到开始界面
                    return True
                latest_frame = scanned_frame
                start_scan_done = True
                if self._battle_replanted_count > prev_cnt or self._pending_replant_cells:
                    replant_acted = True

        if self._pending_replant_cells and not replant_acted:
            prev_cnt = self._battle_replanted_count
            keep_going, latest_frame = self._process_pending_replants(latest_frame)
            if not keep_going:
                return False
            if self._battle_replanted_count > prev_cnt:
                replant_acted = True

        if replant_acted:
            return True

        # 阶段 D：常规喂豆（普通关按多区域进度条喂豆 / Boss 关非 boss_feed_first 或让路补阵后的喂豆）
        if speed_ready:
            fed_now = self._try_feed_plant_food(latest_frame)
            if (not fed_now) and self.is_boss_level and self._last_feed_action_at >= tick_action_ts and boss_feed_cells_now:
                min_feed_fails = min(self._feed_cell_fail_counts.get(cell, 0) for cell in boss_feed_cells_now)
                if min_feed_fails >= 5:
                    return self._handle_level_retry_or_halt(
                        reason=f"Boss 关所有喂豆目标格均连续 {min_feed_fails} 次喂豆未生效（核心攻击格疑似全毁）",
                        alert_key="boss_feed_deadlock",
                    )
            if fed_now or self._last_feed_action_at >= tick_action_ts:
                return True

        # 阶段 E（最低动作优先）：仅在二倍速就绪、换植物全部完成、开局补阵完成且无待补种、本拍未喂豆/补阵时，才执行能量花补豆
        if speed_ready and start_scan_done and (not self._pending_replant_cells) and (not self._has_pending_cell_swaps()):
            self._try_use_power_lily(latest_frame)
        return True

    def _notify_all_clear(self, final_level: int, trigger_desc: str) -> None:
        """发送全部关卡通关的飞书纯文本通知并标记任务完成。"""
        self._all_levels_cleared = True
        elapsed_sec = max(0, int(time.time() - self._session_started_at)) if self._session_started_at > 0 else 0
        hours, rem = divmod(elapsed_sec, 3600)
        minutes, seconds = divmod(rem, 60)
        duration_str = f"{hours}小时{minutes}分{seconds}秒" if hours > 0 else f"{minutes}分{seconds}秒"

        msg = (
            f"全部关卡挑战已完成！\n"
            f"世界阵容: {self.lineup_manager.lineup_name}\n"
            f"最终通关关数: 第 {final_level} 关\n"
            f"本次启动共自动通关: {self.levels_cleared} 关\n"
            f"本次挂机耗时: {duration_str}\n"
            f"设备: {self.adb.serial} ({self.profile.name})\n"
            f"判定来源: {trigger_desc}\n"
            f"挂机脚本已自动安全停止。"
        )
        logger.info("无尽挑战全部关卡已通过（最终第 %d 关，共通过 %d 关，耗时 %s）", final_level, self.levels_cleared, duration_str)
        self.notifier.send_text(
            title=f"恭喜！无尽挑战全部关卡已通关（第 {final_level} 关）",
            content=msg,
            alert_key="all_levels_cleared",
            force=True,
        )

    def _handle_stage_clear(self, frame: np.ndarray) -> bool:
        """处理过关结算界面：点击下一关（含 OCR 兜底），推进关数计数；若已通关目标最终关则返回 False 结束轮询。"""
        now = time.time()
        self._tap_template_or_fallback(
            frame,
            ["btn_next_level", "btn_continue"],
            "next_level",
            ocr_keywords=("下一关", "继续", "确定", "确认"),
        )

        # 防止结算页面切换缓慢导致同一关被重复计数
        if now < self._stage_clear_dedup_until:
            logger.debug("结算界面仍在切换中，补点一次且跳过重复计数")
            time.sleep(1.5)
            return True

        self._stage_clear_dedup_until = now + 10.0
        cleared_level = self.current_level
        was_boss = self.is_boss_level
        self.levels_cleared += 1
        logger.info("第 %d 关 (%s) 已通关！累计通过 %d 关", cleared_level, "Boss关" if was_boss else "普通关", self.levels_cleared)

        # 检查是否已达到目标最终关数（中文版无尽默认 149 关）
        max_level = int(self.bot_cfg.get("max_level", 149))
        if max_level > 0 and cleared_level >= max_level:
            self._notify_all_clear(
                final_level=cleared_level,
                trigger_desc=f"已达到设定最终关数上限（第 {max_level} 关）",
            )
            return False

        # 周期性进度播报（飞书纯文本）
        report_every = int(self.app_cfg.get("feishu", {}).get("progress_report_every_n_levels", 5))
        if report_every > 0 and (was_boss or self.levels_cleared % report_every == 0):
            self.notifier.send_text(
                title=f"进度播报：第 {cleared_level} 关已通关",
                content=(
                    f"类型: {'Boss关' if was_boss else '普通关'}\n"
                    f"本次启动已连续通过: {self.levels_cleared} 关\n"
                    f"即将进入第 {cleared_level + 1} 关自动轮询。"
                ),
                alert_key=f"progress_{cleared_level}",
            )

        # 重置单关状态与连续未通过计数，进入下一关并自动持久化到当前存档×世界
        self.current_level += 1
        self.is_boss_level = self._is_scheduled_boss_level(self.current_level)
        self._reset_battle_runtime_state()
        self._level_fail_streak = 0
        if self.world_cfg is not None:
            self.world_cfg.current_level = self.current_level
            self._notify_world_cfg_changed()
        self._emit_status(f"进入第 {self.current_level} 关")
        time.sleep(1.5)
        return True

    def diagnose_frame(self, frame: np.ndarray) -> Tuple[Dict[str, Any], np.ndarray]:
        """对实时画面执行全维度一键识别诊断（状态/豆数/进度条/小推车/卡槽亮度/缺损格）并绘制标注图。"""
        state, meta = self._detect_state(frame)
        green_th = float(self.boss_cfg.get("plant_food_green_ratio_threshold", 0.12))
        pf_ratios = measure_plant_food_ratios(frame, self.profile.plant_food_rects)
        pf_ready = sum(1 for r in pf_ratios if r >= green_th)
        direction = str(self.normal_feed_cfg.get("progress_direction", "right_to_left"))
        prog_pct = read_level_progress_percent(frame, self.profile.progress_bar_rect, direction=direction)
        mower_scores = self.lineup_manager.measure_lawnmower_scores(frame) or {}

        # 读取全部卡槽 HSV 亮度与能量花卡槽数字
        lily_set = set(self._get_power_lily_slots())
        slot_stats: List[Dict[str, Any]] = []
        for s_idx in range(1, self.profile.seed_slot_count + 1):
            sr = self.profile.get_seed_slot_rect(s_idx)
            sat, val = measure_seed_slot_hsv(frame, sr)
            nums = read_seed_slot_numbers(frame, sr) if s_idx in lily_set else []
            slot_stats.append(
                {"slot": s_idx, "sat": round(sat, 1), "val": round(val, 1), "is_lily": s_idx in lily_set, "nums": nums}
            )

        # 绘制可视化诊断覆盖图，方便肉眼一秒排查框位或阈值偏差
        canvas = frame.copy()
        for idx, (pr, ratio) in enumerate(zip(self.profile.plant_food_rects, pf_ratios), start=1):
            col = (0, 255, 0) if ratio >= green_th else (0, 180, 255)
            cv2.rectangle(canvas, (pr.x1, pr.y1), (pr.x2, pr.y2), col, 2)
            cv2.putText(canvas, f"{idx}:{ratio:.2f}", (pr.x1, max(16, pr.y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

        if self.profile.progress_bar_rect is not None:
            pr = self.profile.progress_bar_rect
            cv2.rectangle(canvas, (pr.x1, pr.y1), (pr.x2, pr.y2), (255, 0, 255), 2)
            txt = f"{prog_pct:.1f}%" if prog_pct is not None else "N/A"
            cv2.putText(
                canvas,
                f"PROG:{txt} ({pr.width}x{pr.height})",
                (pr.x1, max(20, pr.y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )

        # 若当前为 Boss 关或画面命中 Boss 血条，在诊断图上标出自动锁定的 Boss 血条与剩余填充率
        boss_hp_diag: Optional[Dict[str, float]] = None
        diag_boss_hit = meta.get("boss_bar_hit")
        if self.is_boss_level or diag_boss_hit is not None:
            diag_bar_rect = self._boss_hp_bar_rect
            if diag_bar_rect is None:
                layout_d = detect_boss_hp_bar_layout(frame, diag_boss_hit.rect if diag_boss_hit is not None else None)
                if layout_d is not None:
                    diag_bar_rect = layout_d[0]
            if diag_bar_rect is not None:
                boss_hp_diag = measure_boss_hp_bar(frame, diag_bar_rect)
                if boss_hp_diag is not None:
                    cv2.rectangle(canvas, (diag_bar_rect.x1, diag_bar_rect.y1), (diag_bar_rect.x2, diag_bar_rect.y2), (0, 128, 255), 2)
                    cv2.putText(
                        canvas,
                        f"BOSS:{boss_hp_diag['fill_ratio'] * 100:.0f}% H:{boss_hp_diag['head_fill_ratio'] * 100:.0f}%",
                        (diag_bar_rect.x1, max(18, diag_bar_rect.y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (0, 165, 255),
                        2,
                    )

        mower_th = float(self.safety_cfg.get("lawnmower_match_threshold", 0.52))
        for row_idx, mr in enumerate(self.profile.lawnmower_rects):
            sc = mower_scores.get(row_idx)
            col = (0, 255, 0) if (sc is None or sc >= mower_th) else (0, 0, 255)
            cv2.rectangle(canvas, (mr.x1, mr.y1), (mr.x2, mr.y2), col, 2)
            label = f"M{row_idx + 1}:{sc:.2f}" if sc is not None else f"M{row_idx + 1}:-"
            cv2.putText(canvas, label, (mr.x1, max(16, mr.y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)

        for st in slot_stats:
            sr = self.profile.get_seed_slot_rect(st["slot"])
            col = (0, 255, 128) if st["is_lily"] else (0, 220, 255)
            cv2.rectangle(canvas, (sr.x1, sr.y1), (sr.x2, sr.y2), col, 2)
            cv2.putText(
                canvas,
                f"#{st['slot']} S{int(st['sat'])}/V{int(st['val'])}",
                (sr.x1 + 2, sr.y1 + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                col,
                1,
            )

        # 逐格绘制 5×9 补阵监控诊断结果（红=会补种，橙=低分未达阈值，紫=缺基准/免补/未绑卡/列过滤，绿=完好）
        cell_diags = self.lineup_manager.diagnose_all_cells(frame, is_boss_level=self.is_boss_level)
        miss_list: List[str] = []
        skip_list: List[str] = []
        border_list: List[str] = []
        for cd in cell_diags:
            r_i, c_i = int(cd["row"]), int(cd["col"])
            st_code = str(cd["status"])
            cr = self.profile.get_cell_rect(r_i, c_i)
            if st_code == "MISSING":
                box_col = (0, 0, 255)
                tag_txt = f"MISS {cd['sim']}/{cd['det']}"
                miss_list.append(f"{r_i + 1}行{c_i + 1}列(sim={cd['sim']}/det={cd['det']})")
            elif st_code == "BORDERLINE":
                box_col = (0, 165, 255)
                tag_txt = f"LOW {cd['sim']}/{cd['det']}"
                border_list.append(f"{r_i + 1}行{c_i + 1}列(sim={cd['sim']}/emp={cd['emp']}/det={cd['det']})")
            elif st_code == "SKIP":
                box_col = (255, 0, 200)
                tag_txt = "SKIP"
                skip_list.append(f"{r_i + 1}行{c_i + 1}列({cd['reason']})")
            else:
                box_col = (0, 200, 0)
                tag_txt = f"{cd['sim']}/{cd['det']}"
            cv2.rectangle(canvas, (cr.x1, cr.y1), (cr.x2, cr.y2), box_col, 2 if st_code != "OK" else 1)
            cv2.putText(
                canvas,
                tag_txt,
                (cr.x1 + 3, cr.y2 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                box_col,
                1,
            )

        hit_name = ""
        if isinstance(meta.get("hit"), object) and hasattr(meta.get("hit"), "name"):
            hit_name = str(meta["hit"].name)
        elif meta.get("boss_bar_hit") is not None:
            hit_name = "boss_hp_bar"
        elif meta.get("battle_hit") is not None:
            hit_name = str(meta["battle_hit"].name)

        report = {
            "state": state.value,
            "hit_template": hit_name,
            "pf_ready": pf_ready,
            "pf_total": len(self.profile.plant_food_rects),
            "pf_ratios": pf_ratios,
            "progress_pct": prog_pct,
            "boss_hp": boss_hp_diag,
            "mower_scores": {k + 1: round(v, 3) for k, v in sorted(mower_scores.items())},
            "slot_stats": slot_stats,
            "cell_missing": miss_list,
            "cell_borderline": border_list,
            "cell_skipped": skip_list,
        }
        return report, canvas

    def _check_game_foreground(self) -> bool:
        """抽检游戏是否仍在前台运行，及时发现闪退或意外切回桌面。"""
        keywords = [str(k).lower() for k in self.adb_cfg.get("game_package_keywords", []) if k]
        if not keywords:
            return True
        pkg = self.adb.get_foreground_package().lower()
        if not pkg:
            return True
        if any(k in pkg for k in keywords):
            self._last_game_package = pkg
            return True
        logger.error("检测到前台应用已切换为 [%s]，游戏可能闪退或被切后台", pkg)
        return self._pause_and_alert(
            title="游戏疑似闪退或退回桌面",
            detail=f"当前前台应用包名为 `{pkg}`，未匹配预期游戏关键词 {keywords}。请重新打开游戏后继续。",
            alert_key="game_crash",
            try_pause_game=False,
        )

    def run_forever(self) -> None:
        """启动无尽模式自动轮询主循环（支持运行期间实时热更新轮询间隔、看门狗及全部策略参数）。"""
        watchdog_sec = max(60.0, float(self.bot_cfg.get("expected_screen_timeout_sec", 600)))

        # 校验设备实际分辨率是否与 Profile 校准分辨率一致
        w, h = self.adb.get_screen_size()
        if w != self.profile.screen_width or h != self.profile.screen_height:
            logger.warning(
                "当前设备分辨率 (%dx%d) 与 Profile [%s] 校准分辨率 (%dx%d) 不一致！识别和补阵坐标可能偏移。",
                w,
                h,
                self.profile.name,
                self.profile.screen_width,
                self.profile.screen_height,
            )

        self._session_started_at = time.time()
        self._last_expected_screen_at = self._session_started_at
        max_level = int(self.bot_cfg.get("max_level", 149))
        lily_slots = self._get_power_lily_slots()
        lily_desc = ",".join(f"#{s}" for s in lily_slots) if lily_slots else "未设置"
        raw_reserve = int(self.boss_cfg.get("plant_food_target_reserve", 0))
        reserve_desc = "补满全部豆槽" if raw_reserve <= 0 else f"补至 {raw_reserve} 颗"
        watch_desc = self._format_watch_row_rules()
        normal_feed_on = bool(self.normal_feed_cfg.get("enabled", False))
        normal_feed_desc = (
            f"开启 (区间={self._parse_normal_feed_ranges()}, 上限={int(self.normal_feed_cfg.get('max_feeds_per_level', 2))}次)"
            if normal_feed_on
            else "关闭"
        )
        self.notifier.send_text(
            title="无尽挂机脚本已启动",
            content=(
                f"设备: {self.adb.serial} | Profile: {self.profile.name} ({w}x{h})\n"
                f"存档/世界: {self._format_context_label()}\n"
                f"起始关数: 第 {self.current_level} 关 | 目标最终关: 第 {max_level} 关\n"
                f"能量花卡槽: {lily_desc} (普通关不满即补: {reserve_desc} | Boss关没豆应急补)\n"
                f"普通关进度喂豆: {normal_feed_desc}\n"
                f"按行存活重开规则: {watch_desc} | 防卡死看门狗: {int(watchdog_sec // 60)} 分钟"
            ),
            force=True,
        )
        logger.info("主循环开始运行 [%s]（第 %d 关起）...", self._format_context_label(), self.current_level)
        logger.info("📋 当前生效参数摘要: %s", self._format_active_config_summary())
        self._emit_status("运行中")

        while not self._is_stopped():
            # 每拍动态读取轮询间隔与看门狗超时，确保可视化页面热更新后立即生效
            poll_interval = max(0.3, float(self.bot_cfg.get("poll_interval_sec", 2.0)))
            watchdog_sec = max(60.0, float(self.bot_cfg.get("expected_screen_timeout_sec", 600)))
            # 支持可视化界面手动暂停：暂停期间不消耗看门狗计时，恢复时平滑继续
            if self.pause_event is not None and self.pause_event.is_set():
                self._emit_status("已暂停", paused=True)
                self._last_expected_screen_at = time.time()
                if not self._sleep_interruptible(0.4):
                    break
                continue

            self._loop_tick += 1
            try:
                # 抽检游戏前台存活状态（仅用于缓存包名和闪退提醒）
                if self._loop_tick % 10 == 0:
                    if not self._check_game_foreground():
                        break

                # 主循环优先使用极速原始帧截屏（降低每拍截屏延迟约 300ms；不兼容时自动回退 PNG）
                frame = self.adb.screencap_fast()
                state, meta = self._detect_state(frame)
                logger.debug("Tick #%d -> 状态=%s (第%d关)", self._loop_tick, state.value, self.current_level)
                self._emit_status(state.value)

                # 检测到核心预期流转画面即刷新 10 分钟看门狗计时器
                if state in (
                    BotState.SELECT_CARDS,
                    BotState.BOSS_BUFF_PICK,
                    BotState.PREPARE_LAWN,
                    BotState.STAGE_CLEAR,
                    BotState.ALL_CLEAR,
                ):
                    self._mark_expected_screen(state.value)

                # 统一 10 分钟预期画面防卡死看门狗（涵盖未知弹窗、卡怪、画面冻结等所有异常）
                since_expected = time.time() - self._last_expected_screen_at
                if since_expected >= watchdog_sec:
                    shot_path = self._save_stuck_screenshot(frame)
                    shot_hint = f"\n现场截图已保存: {shot_path}" if shot_path else ""
                    keep_going = self._pause_and_alert(
                        title=f"超过 {int(watchdog_sec // 60)} 分钟未检测到预期画面",
                        detail=(
                            f"已连续 {int(since_expected)} 秒未检测到选卡/布阵/结算等预期流转画面"
                            f"（上次预期状态: {self._last_expected_state_name}，当前状态: {state.value}）。{shot_hint}"
                        ),
                        alert_key="watchdog_timeout",
                        try_pause_game=(state == BotState.IN_BATTLE),
                    )
                    if not keep_going:
                        break
                    continue

                if state == BotState.UNKNOWN:
                    now_u = time.time()
                    if self._unknown_since <= 0:
                        self._unknown_since = now_u
                    elif now_u - self._unknown_since >= 10.0 and now_u - self._last_unknown_diag_at >= 15.0:
                        self._last_unknown_diag_at = now_u
                        probe_scores: List[str] = []
                        for tpl_n in ("boss_buff_banner", "btn_buff_confirm", "select_cards_banner", "btn_lets_rock", "btn_next_level", "btn_pause"):
                            if self.matcher.has_template(tpl_n):
                                raw_m = self.matcher.match(frame, tpl_n, threshold=0.0)
                                if raw_m is not None:
                                    probe_scores.append(f"{tpl_n}={raw_m.score:.2f}")
                        logger.info(
                            "⚠ 已连续 %.0fs 未识别当前界面 (第%d关%s) | 关键模板原始分: [%s] | OCR: %s",
                            now_u - self._unknown_since,
                            self.current_level,
                            " Boss关" if self.is_boss_level else "",
                            ", ".join(probe_scores) if probe_scores else "无",
                            self._last_unknown_ocr_text or "无文字",
                        )
                    if not self._sleep_interruptible(poll_interval):
                        break
                    continue

                self._unknown_since = 0.0
                self._last_unknown_diag_at = 0.0

                if state == BotState.POPUP_ERROR:
                    keep_going = self._pause_and_alert(
                        title="检测到网络异常或错误弹窗",
                        detail=f"命中异常弹窗模板 [{meta['hit'].name}]，已暂停等待人工确认。",
                        alert_key="popup_error",
                        try_pause_game=False,
                    )
                    if not keep_going:
                        break
                elif state == BotState.DEFEAT:
                    if not self._handle_defeat(frame, meta):
                        break
                elif state == BotState.ALL_CLEAR:
                    self._notify_all_clear(
                        final_level=self.current_level,
                        trigger_desc=f"命中全通关界面模板 [{meta['hit'].name}]",
                    )
                    break
                elif state == BotState.STAGE_CLEAR:
                    if not self._handle_stage_clear(frame):
                        break
                elif state == BotState.BOSS_BUFF_PICK:
                    if not self._handle_boss_buff_pick(frame):
                        break
                elif state == BotState.PREPARE_LAWN:
                    if not self._handle_prepare_lawn(frame):
                        break
                elif state == BotState.SELECT_CARDS:
                    self._handle_select_cards(frame)
                elif state == BotState.IN_BATTLE:
                    if not self._handle_in_battle(frame, meta):
                        break

            except AdbError as exc:
                logger.error("ADB 通信异常: %s", exc)
                keep_going = self._pause_and_alert(
                    title="ADB 设备连接异常",
                    detail=f"与设备 {self.adb.serial} 通信失败（可能数据线松动、Wi-Fi 断开或模拟器关闭）：{exc}",
                    alert_key="adb_error",
                    try_pause_game=False,
                )
                if not keep_going:
                    break
            except KeyboardInterrupt:
                logger.info("收到用户中断信号，准备安全退出。")
                break
            except Exception as exc:
                logger.exception("主循环未预期异常: %s", exc)
                keep_going = self._pause_and_alert(
                    title="脚本运行发生未预期异常",
                    detail=str(exc),
                    alert_key="unexpected_exception",
                    try_pause_game=True,
                )
                if not keep_going:
                    break

            if not self._sleep_interruptible(poll_interval):
                break

        self._emit_status("已停止")
        if not self._all_levels_cleared:
            self.notifier.send_text(
                title="无尽挂机脚本已停止",
                content=f"存档/世界: {self._format_context_label()}\n停止时位于第 {self.current_level} 关，本次共自动通过 {self.levels_cleared} 关。",
                force=True,
            )
