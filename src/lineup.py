"""启动阵型快照捕获与局间自动补阵模块。

核心能力：
1. 启动脚本那一刻截取当前满阵画面，自动按视觉相似度对 5x9 格子聚类，
   通过极简可视化窗口快速将同类植物绑定到卡槽 1~N，并标记 Boss 喂豆目标格。
2. 每次进入下一关布阵阶段时，双帧比对当前草坪与基准快照，精准定位缺损格子。
3. 支持单层/叠种自动补种、补种后二次校验，以及大面积崩盘熔断与失败上报。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.adb_client import AdbClient
from src.config import (
    CellLineupSpec,
    DeviceProfile,
    LineupSnapshot,
    get_lineup_dir,
    get_profile_dir,
    get_project_root,
    sanitize_lineup_name,
    save_lineup_snapshot,
)
from src.ui_helpers import edit_endless_lineup_chinese
from src.vision import (
    compare_patch_similarity,
    compute_patch_detail_ratio,
    crop_rect,
    imread_unicode,
    imwrite_unicode,
    is_seed_slot_ready,
)

logger = logging.getLogger(__name__)


@dataclass
class MissingCell:
    """检测出的单个缺损格子信息。"""

    # 格子行号（0~4）
    row: int
    # 格子列号（0~8）
    col: int
    # 与基准植物图的最高相似度
    baseline_sim: float
    # 与空草坪基准图的最高相似度
    empty_sim: float
    # 缺损格对应的阵容配置
    spec: CellLineupSpec
    # 当前格中心边缘纹理能量比（越低越接近空草坪，用于日志定位）
    detail_ratio: float = 0.0


@dataclass
class ReplantFailure:
    """单格补种失败记录。"""

    # 格子行号（0~4）
    row: int
    # 格子列号（0~8）
    col: int
    # 该格子绑定的卡槽列表
    slot_indices: List[int]
    # 失败原因中文说明
    reason: str


@dataclass
class ReplantReport:
    """一次局间阵型巡检与自动补阵的完整结果。"""

    # 是否全部正常（无缺损，或所有缺损已成功补种并校验通过）
    ok: bool
    # 是否触发大面积缺损熔断（不自动盲目补种）
    fused: bool = False
    # 本次检出的所有缺损格子列表
    missing: List[MissingCell] = field(default_factory=list)
    # 成功补种的格子列表 (row, col)
    replanted: List[Tuple[int, int]] = field(default_factory=list)
    # 补种失败的格子与原因列表
    failed: List[ReplantFailure] = field(default_factory=list)

    def format_summary(self) -> str:
        """格式化为适合飞书纯文本通知的中文摘要。"""
        lines: List[str] = []
        if self.fused:
            pos_str = "、".join(f"({m.row + 1}行{m.col + 1}列)" for m in self.missing)
            lines.append(f"触发补阵熔断：同时检测到 {len(self.missing)} 个格子缺损，疑似阵型大面积受损。")
            lines.append(f"缺损位置：{pos_str}")
            return "\n".join(lines)

        if self.replanted:
            ok_str = "、".join(f"({r + 1}行{c + 1}列)" for r, c in self.replanted)
            lines.append(f"已自动补种成功 {len(self.replanted)} 格：{ok_str}")
        if self.failed:
            lines.append(f"以下 {len(self.failed)} 格补种失败，需要人工处理：")
            for fail in self.failed:
                slots = "+".join(str(s) for s in fail.slot_indices) if fail.slot_indices else "未绑定"
                lines.append(
                    f"  - {fail.row + 1}行{fail.col + 1}列（卡槽 {slots}）：{fail.reason}"
                )
        return "\n".join(lines) if lines else "阵型完好，无需补种。"


class LineupManager:
    """负责启动阵容快照管理、小推车基准管理与局间自动补阵。"""

    def __init__(
        self,
        adb: AdbClient,
        profile: DeviceProfile,
        lineup_cfg: Dict[str, object],
        safety_cfg: Dict[str, object],
        snapshot: Optional[LineupSnapshot] = None,
        root_dir: Optional[Path] = None,
        lineup_name: str = "默认世界",
        patches_dir: Optional[Path] = None,
    ) -> None:
        """初始化阵型管理器并预加载当前世界的基准图块到内存。"""
        # ADB 客户端实例
        self.adb = adb
        # 当前设备布局配置（按钮模板与坐标所有无尽世界共用）
        self.profile = profile
        # 自动补阵参数配置
        self.lineup_cfg = lineup_cfg
        # 安全监控参数配置
        self.safety_cfg = safety_cfg
        # 项目根目录与无尽模式专用 Profile 目录
        self.root_dir = root_dir
        self.profile_dir = get_profile_dir(profile.name, scope="endless", root=root_dir)
        # 当前激活的无尽世界/阵容名称（不同无尽世界各自独立保存阵型快照与地砖/小推车底图）
        raw_name = lineup_name or (snapshot.lineup_name if snapshot is not None else "默认世界")
        self.lineup_name: str = sanitize_lineup_name(raw_name)
        self.lineup_dir = get_lineup_dir(profile.name, self.lineup_name, scope="endless", root=root_dir)
        # 若调用方显式指定新三层结构的 patches 目录（saves/<存档>/worlds/<世界>/patches），优先使用
        self.patches_dir = patches_dir if patches_dir is not None else (self.lineup_dir / "lineup_patches")
        self.patches_dir.mkdir(parents=True, exist_ok=True)
        # 当前生效的阵型快照
        self.snapshot: Optional[LineupSnapshot] = None
        # 内存缓存的基准格子图像: "row,col" -> BGR patch
        self._cell_patches: Dict[str, np.ndarray] = {}
        # 内存缓存的基准空草坪图像列表
        self._empty_patches: List[np.ndarray] = []
        # 内存缓存的基准小推车图像: row(0~4) -> BGR patch
        self._lawnmower_patches: Dict[int, np.ndarray] = {}

        if snapshot is not None:
            self.load_snapshot(snapshot)

    def has_visual_baselines(self) -> Tuple[bool, bool]:
        """检查当前世界是否已有可用于补阵对比的格子基准图与小推车基准图，返回 (格子就绪, 推车就绪)。"""
        has_cells = bool(self._cell_patches)
        if self.snapshot is not None:
            monitored_keys = [k for k, spec in self.snapshot.cells.items() if spec.monitored]
            if monitored_keys:
                has_cells = all(k in self._cell_patches for k in monitored_keys)
        has_mowers = bool(self._lawnmower_patches) or (not self.profile.lawnmower_rects)
        return has_cells, has_mowers

    def capture_patches_from_frame(
        self,
        frame: np.ndarray,
        world_map_path: Optional[Path] = None,
        shared_default_map_path: Optional[Path] = None,
        only_missing: bool = False,
    ) -> Tuple[int, int, int]:
        """在不改动用户阵型绑定的前提下，用当前实时画面静默裁切更新本世界格子、空地与小推车视觉基准。

        - only_missing=True（挂机开局静默补采）：仅补采尚未拥有基准小图的格子/空地/推车，绝不覆盖已有完好基准（防止刚好被吃空的格覆盖掉正确植物基准）；
        - only_missing=False（人工点【采样视觉基准】）：全量刷新全部基准图。
        返回 (本次新采样监控格数, 空草坪样本数, 小推车基准数)。
        """
        if self.snapshot is None or frame is None or frame.size == 0:
            return 0, 0, 0

        self.patches_dir.mkdir(parents=True, exist_ok=True)
        # 步骤 1：按需同步保存本世界共享底图与设备通用底图
        if world_map_path is not None:
            imwrite_unicode(world_map_path, frame)
        if shared_default_map_path is not None and not shared_default_map_path.is_file():
            imwrite_unicode(shared_default_map_path, frame)

        # 步骤 2：为受监控格子裁切并保存基准植物小图（only_missing 时跳过已有完好基准的格子）
        cell_cnt = 0
        for key_str, spec in self.snapshot.cells.items():
            if not spec.monitored:
                continue
            if only_missing and key_str in self._cell_patches and spec.patch_file:
                continue
            fname = f"cell_{spec.row}_{spec.col}.png"
            patch = crop_rect(frame, self.profile.get_cell_rect(spec.row, spec.col))
            imwrite_unicode(self.patches_dir / fname, patch)
            spec.patch_file = fname
            cell_cnt += 1

        # 步骤 3：均衡挑选深浅棋盘格空草坪样本（最多 16 张），供被吃空检测使用
        if only_missing and self._empty_patches:
            empty_files = list(self.snapshot.empty_patch_files)
        else:
            empty_coords = self.snapshot.get_empty_cells()
            even_empty = [p for p in empty_coords if (p[0] + p[1]) % 2 == 0]
            odd_empty = [p for p in empty_coords if (p[0] + p[1]) % 2 == 1]
            sampled_empty: List[Tuple[int, int]] = []
            for idx in range(max(len(even_empty), len(odd_empty))):
                if idx < len(even_empty) and len(sampled_empty) < 16:
                    sampled_empty.append(even_empty[idx])
                if idx < len(odd_empty) and len(sampled_empty) < 16:
                    sampled_empty.append(odd_empty[idx])

            empty_files = []
            for r, c in sampled_empty:
                fname = f"empty_{r}_{c}.png"
                patch = crop_rect(frame, self.profile.get_cell_rect(r, c))
                imwrite_unicode(self.patches_dir / fname, patch)
                empty_files.append(fname)
            self.snapshot.empty_patch_files = empty_files

        # 步骤 4：裁切当前世界 5 行小推车基准图（不同世界推车外观各异，静默采样即适配）
        mower_files: Dict[str, str] = dict(self.snapshot.lawnmower_patch_files) if only_missing else {}
        for row_idx, mrect in enumerate(self.profile.lawnmower_rects):
            if only_missing and row_idx in self._lawnmower_patches and str(row_idx) in mower_files:
                continue
            fname = f"mower_{row_idx}.png"
            imwrite_unicode(self.patches_dir / fname, crop_rect(frame, mrect))
            mower_files[str(row_idx)] = fname
        self.snapshot.lawnmower_patch_files = mower_files
        self.snapshot.captured_at = datetime.now().isoformat(timespec="seconds")

        # 重新加载到内存缓存，使后续补阵与监控立即生效
        self.load_snapshot(self.snapshot)
        logger.info(
            "世界【%s】视觉基准采样完成(only_missing=%s): 新采监控格=%d, 空地样本=%d, 小推车=%d",
            self.lineup_name,
            only_missing,
            cell_cnt,
            len(empty_files),
            len(mower_files),
        )
        return cell_cnt, len(empty_files), len(mower_files)

    def refresh_selected_cell_patches(
        self,
        frame: np.ndarray,
        cells: List[Tuple[int, int]],
    ) -> int:
        """仅刷新指定单个或多个格子的视觉基准图块（用于某 1 格曾误采空草坪时精准修复，不动其他格子）。"""
        if self.snapshot is None or frame is None or frame.size == 0:
            return 0
        self.patches_dir.mkdir(parents=True, exist_ok=True)
        updated = 0
        for r, c in cells:
            key_str = f"{r},{c}"
            spec = self.snapshot.cells.get(key_str)
            if spec is None or not spec.monitored:
                continue
            fname = f"cell_{r}_{c}.png"
            patch = crop_rect(frame, self.profile.get_cell_rect(r, c))
            imwrite_unicode(self.patches_dir / fname, patch)
            spec.patch_file = fname
            self._cell_patches[key_str] = patch
            updated += 1
        if updated > 0:
            self.snapshot.captured_at = datetime.now().isoformat(timespec="seconds")
            logger.info("已定向刷新 %d 个选中格子的视觉基准图: %s", updated, [(r + 1, c + 1) for r, c in cells])
        return updated

    def update_single_cell_after_swap(
        self,
        frame: np.ndarray,
        row: int,
        col: int,
        target_slot: int,
        boss_feed_override: Optional[bool] = None,
        record_empty_sample: bool = True,
        backup_normal_patch: bool = False,
    ) -> None:
        """场上执行“铲旧种新”换植物或切回还原成功后，立即同步更新该格子的卡槽绑定与视觉基准图块。

        - backup_normal_patch=True（Boss 关临时换植物前）：先将原普通关基准图备份到 cell_r_c_normal_bak.png，
          确保 Boss 战失败重开回滚时能完整还原普通关视觉基准，绝不让 Boss 植物图覆盖污染原基准。
        """
        if self.snapshot is None or frame is None or frame.size == 0:
            return
        key_str = f"{row},{col}"
        patch = crop_rect(frame, self.profile.get_cell_rect(row, col))
        self.patches_dir.mkdir(parents=True, exist_ok=True)
        fname = f"cell_{row}_{col}.png"
        cell_path = self.patches_dir / fname
        bak_path = self.patches_dir / f"cell_{row}_{col}_normal_bak.png"

        # 步骤 1：Boss 关临时覆盖前先留存普通关原始基准备份（供失败重开回滚时精确还原）
        if backup_normal_patch and cell_path.is_file():
            try:
                bak_path.write_bytes(cell_path.read_bytes())
            except OSError as exc:
                logger.debug("备份普通关基准小图失败 (%s): %s", bak_path, exc)

        if target_slot > 0:
            imwrite_unicode(cell_path, patch)
            existing = self.snapshot.cells.get(key_str)
            boss_flag = (
                bool(boss_feed_override)
                if boss_feed_override is not None
                else (existing.boss_feed_target if existing is not None else False)
            )
            self.snapshot.cells[key_str] = CellLineupSpec(
                row=row,
                col=col,
                slot_indices=[int(target_slot)],
                monitored=True,
                boss_feed_target=boss_flag,
                patch_file=fname,
            )
            self._cell_patches[key_str] = patch
            # 新种上植物后从空地列表中移除该格
            self.snapshot.empty_cells = [p for p in self.snapshot.empty_cells if not (p[0] == row and p[1] == col)]
            logger.info("已更新换植物格子 (%d行%d列) 绑定为卡槽 #%d 并刷新基准小图", row + 1, col + 1, target_slot)
        else:
            # 仅铲除不种：移除监控；临时铲空（如 Boss 关临时腾空待普关还原）不写入空草坪基准防止污染空地样本
            self.snapshot.cells.pop(key_str, None)
            self._cell_patches.pop(key_str, None)
            if record_empty_sample:
                if not any(p[0] == row and p[1] == col for p in self.snapshot.empty_cells):
                    self.snapshot.empty_cells.append([row, col])
                empty_fname = f"empty_{row}_{col}.png"
                imwrite_unicode(self.patches_dir / empty_fname, patch)
                if empty_fname not in self.snapshot.empty_patch_files:
                    self.snapshot.empty_patch_files.append(empty_fname)
                self._empty_patches.append(patch)
                logger.info("已将铲空格子 (%d行%d列) 从监控移除并加入空草坪样本", row + 1, col + 1)
            else:
                logger.info("已将临时铲空格子 (%d行%d列) 暂停本关监控（待普通关自动恢复原植物）", row + 1, col + 1)

    def restore_normal_backup_patch(self, row: int, col: int) -> bool:
        """Boss 关重开/失败回滚时，将备份的普通关原植物基准图还原回 cell_r_c.png 并刷新内存缓存。"""
        bak_path = self.patches_dir / f"cell_{row}_{col}_normal_bak.png"
        if not bak_path.is_file():
            return False
        fname = f"cell_{row}_{col}.png"
        cell_path = self.patches_dir / fname
        try:
            cell_path.write_bytes(bak_path.read_bytes())
        except OSError as exc:
            logger.debug("还原普通关基准备份失败 (%s): %s", bak_path, exc)
            return False
        img = imread_unicode(cell_path)
        if img is None:
            return False
        key_str = f"{row},{col}"
        self._cell_patches[key_str] = img
        if self.snapshot is not None and key_str in self.snapshot.cells:
            self.snapshot.cells[key_str].patch_file = fname
        return True

    def load_snapshot(self, snapshot: LineupSnapshot) -> None:
        """绑定阵型快照并将所有基准小图一次性加载到内存。"""
        self.snapshot = snapshot
        self._cell_patches.clear()
        self._empty_patches.clear()
        self._lawnmower_patches.clear()

        for key, spec in snapshot.cells.items():
            if not spec.monitored or not spec.patch_file:
                continue
            img = imread_unicode(self.patches_dir / spec.patch_file)
            if img is not None:
                self._cell_patches[key] = img
            else:
                logger.warning("基准格子图丢失，跳过监控: %s", spec.patch_file)

        for filename in snapshot.empty_patch_files:
            img = imread_unicode(self.patches_dir / filename)
            if img is not None:
                self._empty_patches.append(img)

        for row_str, filename in snapshot.lawnmower_patch_files.items():
            img = imread_unicode(self.patches_dir / filename)
            if img is not None:
                self._lawnmower_patches[int(row_str)] = img

        logger.info(
            "世界【%s】阵型基准加载完成: 监控格=%d, 空草坪样本=%d, 空地格=%d, 小推车基准=%d, Boss喂豆格=%s, 能量花卡槽=%s",
            self.lineup_name,
            len(self._cell_patches),
            len(self._empty_patches),
            len(snapshot.get_empty_cells()),
            len(self._lawnmower_patches),
            [(r + 1, c + 1) for r, c in snapshot.get_boss_feed_cells()],
            snapshot.power_lily_slots,
        )

    def capture_interactive(self, frame: Optional[np.ndarray] = None) -> LineupSnapshot:
        """截取启动时刻的当前阵容，自动聚类并通过可视化界面完成卡槽与 Boss 喂豆格绑定。"""
        # 步骤 1：采集当前实时画面并切出全部 45 个草坪格
        base_frame = frame if frame is not None else self.adb.screencap()
        cell_patches: Dict[Tuple[int, int], np.ndarray] = {}
        for r in range(5):
            for c in range(9):
                cell_patches[(r, c)] = crop_rect(base_frame, self.profile.get_cell_rect(r, c))

        # 步骤 2：基于综合视觉相似度做自动聚类，让同类植物一键批量绑定卡槽
        coords = [(r, c) for r in range(5) for c in range(9)]
        cluster_of: Dict[Tuple[int, int], int] = {}
        cluster_reps: List[np.ndarray] = []
        cluster_members: Dict[int, List[Tuple[int, int]]] = {}
        for pos in coords:
            patch = cell_patches[pos]
            best_cid = -1
            best_score = 0.0
            for cid, rep in enumerate(cluster_reps):
                score = compare_patch_similarity(patch, rep)
                if score > best_score:
                    best_score = score
                    best_cid = cid
            if best_cid >= 0 and best_score >= 0.74:
                cluster_of[pos] = best_cid
                cluster_members[best_cid].append(pos)
            else:
                new_cid = len(cluster_reps)
                cluster_reps.append(patch)
                cluster_of[pos] = new_cid
                cluster_members[new_cid] = [pos]

        # 步骤 3：弹出纯中文可视化窗口完成卡槽、空地、Boss 喂豆格与能量花卡槽绑定
        rng = np.random.default_rng(42)
        cluster_colors = [
            tuple(int(v) for v in rng.integers(80, 245, size=3))
            for _ in range(len(cluster_reps))
        ]
        prev_lily_slots = self.snapshot.power_lily_slots if self.snapshot is not None else None
        slot_bindings, empty_cells, boss_targets, power_lily_slots = edit_endless_lineup_chinese(
            base_frame=base_frame,
            profile=self.profile,
            cluster_of=cluster_of,
            cluster_members=cluster_members,
            cluster_colors=cluster_colors,
            initial_power_lily_slots=prev_lily_slots,
            lineup_name=self.lineup_name,
        )

        # 步骤 4：保存基准格子图块、深浅棋盘格空草坪样本图、小推车基准图以及 JSON 快照
        cells_spec: Dict[str, CellLineupSpec] = {}
        empty_files: List[str] = []
        # 将标定的空草坪按从左到右（远离出怪口优先）排序保存，供自动种能量花挑选安全空位
        sorted_empty_cells = sorted(empty_cells, key=lambda p: (p[1], abs(p[0] - 2), p[0]))

        # 优先均衡挑选深/浅两种棋盘格（(r+c)%2 为 0 和 1）的空草坪样本，最多保存 16 张以覆盖整片草坪色差
        even_empty = [p for p in sorted_empty_cells if (p[0] + p[1]) % 2 == 0]
        odd_empty = [p for p in sorted_empty_cells if (p[0] + p[1]) % 2 == 1]
        sampled_empty: List[Tuple[int, int]] = []
        for idx in range(max(len(even_empty), len(odd_empty))):
            if idx < len(even_empty) and len(sampled_empty) < 16:
                sampled_empty.append(even_empty[idx])
            if idx < len(odd_empty) and len(sampled_empty) < 16:
                sampled_empty.append(odd_empty[idx])
        sampled_empty_set = set(sampled_empty)

        for pos in coords:
            r, c = pos
            key_str = f"{r},{c}"
            patch = cell_patches[pos]
            if pos in empty_cells:
                if pos in sampled_empty_set:
                    fname = f"empty_{r}_{c}.png"
                    imwrite_unicode(self.patches_dir / fname, patch)
                    empty_files.append(fname)
                continue

            # 仅对已绑定卡槽或设为 Boss 喂豆目标的格子纳入补阵与缺损监控
            slots = list(slot_bindings[pos])
            monitored = bool(slots or pos in boss_targets)
            if not monitored:
                continue

            fname = f"cell_{r}_{c}.png"
            imwrite_unicode(self.patches_dir / fname, patch)
            cells_spec[key_str] = CellLineupSpec(
                row=r,
                col=c,
                slot_indices=slots,
                monitored=True,
                boss_feed_target=(pos in boss_targets),
                patch_file=fname,
            )

        # 同时截取启动时刻的 5 行小推车作为防线安全基准
        mower_files: Dict[str, str] = {}
        for row_idx, mrect in enumerate(self.profile.lawnmower_rects):
            fname = f"mower_{row_idx}.png"
            imwrite_unicode(self.patches_dir / fname, crop_rect(base_frame, mrect))
            mower_files[str(row_idx)] = fname

        # 额外输出一张带全格绑定标注的整图 lineup_preview.png，方便事后随时肉眼核对有没有漏绑格子
        preview = base_frame.copy()
        for r, c in coords:
            rect = self.profile.get_cell_rect(r, c)
            key_str = f"{r},{c}"
            if (r, c) in empty_cells:
                cv2.rectangle(preview, (rect.x1, rect.y1), (rect.x2, rect.y2), (180, 180, 180), 1)
                cv2.putText(preview, "E", (rect.x1 + 4, rect.y2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            elif key_str in cells_spec:
                spec = cells_spec[key_str]
                tag = "+".join(str(s) for s in spec.slot_indices) + ("B" if spec.boss_feed_target else "")
                color = (0, 215, 255) if spec.boss_feed_target else (0, 255, 0)
                cv2.rectangle(preview, (rect.x1, rect.y1), (rect.x2, rect.y2), color, 2)
                cv2.putText(preview, tag, (rect.x1 + 4, rect.y2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            else:
                cv2.rectangle(preview, (rect.x1, rect.y1), (rect.x2, rect.y2), (0, 0, 255), 1)
                cv2.putText(preview, "?", (rect.x1 + 4, rect.y2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        preview_path = self.lineup_dir / "lineup_preview.png"
        imwrite_unicode(preview_path, preview)
        logger.info("世界【%s】采阵标注预览整图已保存至: %s", self.lineup_name, preview_path)

        snapshot = LineupSnapshot(
            profile_name=self.profile.name,
            captured_at=datetime.now().isoformat(timespec="seconds"),
            lineup_name=self.lineup_name,
            cells=cells_spec,
            empty_patch_files=empty_files,
            lawnmower_patch_files=mower_files,
            empty_cells=[[r, c] for r, c in sorted_empty_cells],
            power_lily_slots=list(power_lily_slots),
        )
        save_lineup_snapshot(snapshot, scope="endless", root=self.root_dir, lineup_name=self.lineup_name)
        self.load_snapshot(snapshot)
        return snapshot

    def _compute_empty_similarity(self, patch: np.ndarray) -> float:
        """计算单个格子图像与所有基准空草坪样本的最高相似度。"""
        empty_sim = 0.0
        for ep in self._empty_patches:
            score = compare_patch_similarity(patch, ep)
            if score > empty_sim:
                empty_sim = score
        return empty_sim

    def _get_ignored_replant_slots(self) -> set:
        """读取配置中声明无需补种的卡槽集合（如叠种底层瓷砖萝卜不会被吃掉，无需参与补种）。"""
        raw = self.lineup_cfg.get("ignore_replant_slots", [])
        result = set()
        if isinstance(raw, list):
            for s in raw:
                try:
                    result.add(int(s))
                except (TypeError, ValueError):
                    continue
        return result

    def _is_patch_missing(
        self,
        best_sim: float,
        empty_sim: float,
        detail_ratio: float,
    ) -> bool:
        """统一判断单个监控格是否处于“被吃空/缺失”状态（供开局扫描与补种前后复核共用，杜绝口径冲突）。"""
        replant_only_empty = bool(self.lineup_cfg.get("replant_only_when_empty", True))
        match_threshold = float(self.lineup_cfg.get("cell_match_threshold", 0.68))
        empty_threshold = float(self.lineup_cfg.get("empty_match_threshold", 0.78))
        empty_detail_max = float(self.lineup_cfg.get("empty_detail_ratio_max", 0.52))

        if replant_only_empty:
            # 实测规律（122~127 关、81/86 关及多世界实测）：
            # 1) 活着开火/紫瓷砖/火焰/抗怪的植物，sim 多 >=0.43 且中心纹理比 det 多保持在 0.62~1.58；
            # 2) 普通空草坪：det 骤降到 <= empty_detail_max (0.52)；
            # 3) 地砖裂纹/相邻大叶探入的空地：empty_sim 远高于原植物 sim（差值 >=0.14），放宽 det 上限至 +0.20；
            # 4) 底层带发光紫瓷砖但上层植物已被吃空：empty_sim 不高但原植物 sim 暴跌至 <0.42 且 det <= +0.16；
            # 5) 纤细/小体型植物（如暗影豌豆 5行3列）：原图背景沙地占比高导致被吃空后 sim 仍可达 0.82~0.89，
            #    但中心边缘纹理 det 骤降至 <= 0.46 且 empty_sim >= 0.78（接近或高于 best_sim）。
            flat_empty = (
                best_sim < max(match_threshold + 0.14, 0.80)
                and detail_ratio <= empty_detail_max
            )
            clearly_empty = (
                bool(self._empty_patches)
                and empty_sim >= max(empty_threshold, 0.78)
                and empty_sim >= best_sim + 0.06
                and detail_ratio <= empty_detail_max + 0.08
            )
            overwhelmingly_empty = (
                bool(self._empty_patches)
                and empty_sim >= max(empty_threshold, 0.80)
                and empty_sim >= best_sim + 0.14
                and best_sim < 0.68
                and detail_ratio <= empty_detail_max + 0.20
            )
            # 压倒性空草坪判据：高度匹配空草坪(>=0.82)且远高于原植物(+0.22，如 4行3列 sim=0.50/emp=0.82/det=0.78)，
            # 兼容邻格探叶/地砖裂纹抬高 det 的空位，同时活体植物 empty_sim 通常 <=0.70 不会误触发
            decisively_empty = (
                bool(self._empty_patches)
                and empty_sim >= max(empty_threshold, 0.82)
                and empty_sim >= best_sim + 0.22
                and best_sim < 0.60
                and detail_ratio <= empty_detail_max + 0.34
            )
            severe_collapse = (
                best_sim < 0.42
                and detail_ratio <= empty_detail_max + 0.16
            )
            slender_empty = (
                best_sim < 0.90
                and detail_ratio <= min(empty_detail_max, 0.46)
                and (
                    not self._empty_patches
                    or (empty_sim >= max(empty_threshold, 0.78) and empty_sim >= best_sim - 0.04)
                )
            )
            return (
                flat_empty
                or clearly_empty
                or overwhelmingly_empty
                or decisively_empty
                or severe_collapse
                or slender_empty
            )

        return best_sim < match_threshold or (
            bool(self._empty_patches)
            and empty_sim >= empty_threshold
            and best_sim < match_threshold + 0.12
        )

    def _resolve_allowed_replant_cols(self, is_boss_level: bool = False) -> Optional[set]:
        """解析当前关卡允许执行自动补阵的列索引集合（0~8）。

        返回值语义：
        - None：不限制列（全部已绑定监控格均参与开局补阵）；
        - 非空 set：仅补种集合内的列（其余列跳过）；
        - 空 set()：仅在 Boss 关开启独立限定补阵列且未勾选任何列时出现，表示本 Boss 关不补阵，
          所有缺损列留待 Boss 关通过后回到普通关再统一补齐。
        """
        if is_boss_level and bool(self.lineup_cfg.get("boss_replant_columns_enabled", False)):
            raw_boss_cols = self.lineup_cfg.get("boss_replant_columns", [])
            if isinstance(raw_boss_cols, list):
                return {int(c) - 1 for c in raw_boss_cols if str(c).isdigit() and 1 <= int(c) <= 9}
            return set()

        raw_replant_cols = self.lineup_cfg.get("replant_columns", [])
        if isinstance(raw_replant_cols, list) and raw_replant_cols:
            parsed = {int(c) - 1 for c in raw_replant_cols if str(c).isdigit() and 1 <= int(c) <= 9}
            return parsed if parsed else None
        return None

    def detect_missing_cells(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray,
        is_boss_level: bool = False,
    ) -> List[MissingCell]:
        """利用双帧画面交叉比对，检出所有被吃空/消失的缺损格子。

        默认开启 replant_only_when_empty：仅在植物完全消失/变成空草坪时触发补种，
        忽略仅残血裂纹但仍存活的前排植物，避免无效覆盖种植；
        Boss 关若启用独立限定补阵列，仅巡检指定列，其余列自动留待过关回普通关再补。
        """
        if self.snapshot is None:
            return []

        match_threshold = float(self.lineup_cfg.get("cell_match_threshold", 0.68))
        # 按当前是否 Boss 关解析允许补种的列集合（None=全列，set()=Boss关暂不补任何列）
        allowed_cols = self._resolve_allowed_replant_cols(is_boss_level=is_boss_level)
        boss_filter_active = is_boss_level and bool(self.lineup_cfg.get("boss_replant_columns_enabled", False))
        if allowed_cols is not None and len(allowed_cols) == 0:
            logger.info("Boss 关已启用独立补阵列且未指定补种列，跳过本关开局补阵（其余列将在 Boss 关通过后回普通关再补）")
            return []

        ignored_slots = self._get_ignored_replant_slots()
        missing: List[MissingCell] = []
        diag_records: List[Tuple[float, float, float, int, int, List[int]]] = []
        skipped_notes: List[str] = []

        for key_str, spec in self.snapshot.cells.items():
            if not spec.monitored:
                continue
            if allowed_cols is not None and spec.col not in allowed_cols:
                skip_tag = "非Boss补阵列(过关再补)" if boss_filter_active else "不在限定补阵列"
                skipped_notes.append(f"{spec.row + 1}行{spec.col + 1}列({skip_tag})")
                continue
            if not spec.slot_indices:
                skipped_notes.append(f"{spec.row + 1}行{spec.col + 1}列(未绑卡槽)")
                continue
            # 若该格绑定的卡槽全部属于忽略补种卡槽（如纯瓷砖格），直接跳过不参与补阵
            effective_slots = [s for s in spec.slot_indices if s not in ignored_slots]
            if not effective_slots:
                skipped_notes.append(f"{spec.row + 1}行{spec.col + 1}列(免补卡槽{spec.slot_indices})")
                continue
            ref_patch = self._cell_patches.get(key_str)
            if ref_patch is None:
                skipped_notes.append(f"{spec.row + 1}行{spec.col + 1}列(缺基准小图)")
                continue

            rect = self.profile.get_cell_rect(spec.row, spec.col)
            cur1 = crop_rect(frame1, rect)
            cur2 = crop_rect(frame2, rect)

            # 取两帧与基准图的较高相似度，滤除单帧摇摆或闪烁误报
            sim1 = compare_patch_similarity(cur1, ref_patch)
            sim2 = compare_patch_similarity(cur2, ref_patch)
            best_sim = max(sim1, sim2)

            # 计算两帧与空草坪基准的最高相似度（双重确认是否已被啃空/炸空）
            empty_sim = max(
                self._compute_empty_similarity(cur1),
                self._compute_empty_similarity(cur2),
            )
            # 计算两帧中心边缘纹理能量比的较大值（植物被吃空变平滑草坪后骤降，残血裂纹则不会骤降）
            detail_ratio = max(
                compute_patch_detail_ratio(cur1, ref_patch),
                compute_patch_detail_ratio(cur2, ref_patch),
            )
            diag_records.append((best_sim, empty_sim, detail_ratio, spec.row, spec.col, spec.slot_indices))

            if self._is_patch_missing(best_sim, empty_sim, detail_ratio):
                logger.warning(
                    "检测到被吃空/缺失格子 (%d行%d列): baseline_sim=%.3f (阈值%.2f), empty_sim=%.3f, detail=%.2f, 卡槽=%s",
                    spec.row + 1,
                    spec.col + 1,
                    best_sim,
                    match_threshold,
                    empty_sim,
                    detail_ratio,
                    spec.slot_indices,
                )
                missing.append(
                    MissingCell(
                        row=spec.row,
                        col=spec.col,
                        baseline_sim=best_sim,
                        empty_sim=empty_sim,
                        spec=spec,
                        detail_ratio=detail_ratio,
                    )
                )

        # 每次巡检输出相似度最低的前 8 个受监控格子明细，并提示任何因缺基准/未绑卡/免补跳过的格子
        if skipped_notes:
            logger.info("阵型扫描跳过格（共%d格，不参与补种）: %s", len(skipped_notes), ", ".join(skipped_notes[:10]))
        if diag_records:
            diag_records.sort(key=lambda t: t[0])
            top8 = ", ".join(
                f"{r + 1}行{c + 1}列(sim={bs:.2f}/emp={es:.2f}/det={dr:.2f}/卡{slots})"
                for bs, es, dr, r, c, slots in diag_records[:8]
            )
            logger.info("阵型扫描最可疑格(Top8, 共监控%d格): %s", len(diag_records), top8)

        # 按从后排到前排（列从小到大、行从小到大）排序，优先修复后排核心输出与瓷砖
        missing.sort(key=lambda m: (m.col, m.row))
        return missing

    def diagnose_all_cells(self, frame: np.ndarray, is_boss_level: bool = False) -> List[Dict[str, object]]:
        """对单帧画面逐格诊断全部已登记监控格的状态与原因，供【一键识别诊断】直观排查某格为何不补种。"""
        if self.snapshot is None or frame is None or frame.size == 0:
            return []

        allowed_cols = self._resolve_allowed_replant_cols(is_boss_level=is_boss_level)
        boss_filter_active = is_boss_level and bool(self.lineup_cfg.get("boss_replant_columns_enabled", False))
        ignored_slots = self._get_ignored_replant_slots()
        rows: List[Dict[str, object]] = []

        for key_str, spec in sorted(self.snapshot.cells.items(), key=lambda kv: (kv[1].row, kv[1].col)):
            if not spec.monitored:
                continue
            item: Dict[str, object] = {
                "row": spec.row,
                "col": spec.col,
                "slots": list(spec.slot_indices),
                "status": "OK",
                "reason": "完好",
                "sim": 1.0,
                "emp": 0.0,
                "det": 1.0,
            }
            if allowed_cols is not None and spec.col not in allowed_cols:
                item["status"] = "SKIP"
                item["reason"] = "非Boss补阵列(过关再补)" if boss_filter_active else "不在限定补阵列"
                rows.append(item)
                continue
            if not spec.slot_indices:
                item["status"] = "SKIP"
                item["reason"] = "未绑卡槽"
                rows.append(item)
                continue
            if not [s for s in spec.slot_indices if s not in ignored_slots]:
                item["status"] = "SKIP"
                item["reason"] = "免补卡槽"
                rows.append(item)
                continue
            ref_patch = self._cell_patches.get(key_str)
            if ref_patch is None:
                item["status"] = "SKIP"
                item["reason"] = "缺基准图"
                rows.append(item)
                continue

            cur_patch = crop_rect(frame, self.profile.get_cell_rect(spec.row, spec.col))
            sim = compare_patch_similarity(cur_patch, ref_patch)
            emp = self._compute_empty_similarity(cur_patch)
            det = compute_patch_detail_ratio(cur_patch, ref_patch)
            is_miss = self._is_patch_missing(sim, emp, det)
            item["sim"] = round(sim, 2)
            item["emp"] = round(emp, 2)
            item["det"] = round(det, 2)
            if is_miss:
                item["status"] = "MISSING"
                item["reason"] = "判定缺失(会补种)"
            elif sim < 0.72 or det <= 0.56:
                item["status"] = "BORDERLINE"
                item["reason"] = "低分或低纹理但未达缺失阈值"
            rows.append(item)
        return rows

    def scan_missing_cells_double_frame(
        self, is_boss_level: bool = False
    ) -> Tuple[List[MissingCell], np.ndarray]:
        """间隔 0.35 秒连续抓取双帧并检出缺失格子，返回 (缺失列表, 最新帧)。"""
        frame1 = self.adb.screencap()
        time.sleep(0.35)
        frame2 = self.adb.screencap()
        missing = self.detect_missing_cells(frame1, frame2, is_boss_level=is_boss_level)
        return missing, frame2

    def try_replant_cell_once(
        self,
        frame: np.ndarray,
        spec: CellLineupSpec,
        in_battle: bool = False,
    ) -> Tuple[str, str, np.ndarray]:
        """对单个缺失格子执行一次非阻塞补种尝试并复检。

        返回值 (status, reason, latest_frame):
        - status="ok": 已成功补种（或格子已恢复），无需继续补种；
        - status="waiting": 对应卡槽当前变灰（冷却/阳光不足/无库存），未执行种植，可稍后重试；
        - status="failed": 已尝试种植但未生效（或格子未绑定卡槽），附带失败原因。
        """
        ignored_slots = self._get_ignored_replant_slots()
        effective_slots = [s for s in spec.slot_indices if s not in ignored_slots]
        if not effective_slots:
            if spec.slot_indices:
                logger.info(
                    "格子 (%d行%d列) 绑定卡槽 %s 均在忽略补种列表（如瓷砖）中，跳过补种",
                    spec.row + 1,
                    spec.col + 1,
                    spec.slot_indices,
                )
                return "ok", "", frame
            return "failed", "该格子未绑定卡槽编号，无法自动补种", frame

        key_str = f"{spec.row},{spec.col}"
        ref_patch = self._cell_patches.get(key_str)
        cell_rect = self.profile.get_cell_rect(spec.row, spec.col)
        cx, cy = cell_rect.center

        verify_delay = float(self.lineup_cfg.get("replant_verify_delay_sec", 0.65))
        min_sat = float(self.lineup_cfg.get("slot_ready_min_saturation", 45.0))
        min_val = float(self.lineup_cfg.get("slot_ready_min_brightness", 65.0))
        match_threshold = float(self.lineup_cfg.get("cell_match_threshold", 0.68))
        empty_detail_max = float(self.lineup_cfg.get("empty_detail_ratio_max", 0.52))

        # 步骤 1：用与检出完全一致的标准做补种前复核（只有相似度与纹理比均不再判定为缺失时才跳过）
        if ref_patch is not None:
            pre_patch = crop_rect(frame, cell_rect)
            pre_sim = compare_patch_similarity(pre_patch, ref_patch)
            pre_emp = self._compute_empty_similarity(pre_patch) if self._empty_patches else 0.0
            pre_det = compute_patch_detail_ratio(pre_patch, ref_patch)
            if not self._is_patch_missing(pre_sim, pre_emp, pre_det):
                logger.info(
                    "补种前复核 (%d行%d列) 已恢复完好 (sim=%.3f, emp=%.3f, det=%.2f)，跳过重复种植",
                    spec.row + 1,
                    spec.col + 1,
                    pre_sim,
                    pre_emp,
                    pre_det,
                )
                return "ok", "", frame

        # 步骤 2：按有效叠种顺序检查卡槽可用性并点击种植（已自动过滤瓷砖等忽略补种卡槽）
        planted_any_layer = False
        last_planted_slot_rect = None
        last_wait_reason = ""
        for layer_idx, slot_num in enumerate(effective_slots):
            slot_rect = self.profile.get_seed_slot_rect(slot_num)
            if not is_seed_slot_ready(frame, slot_rect, min_sat, min_val):
                is_last_layer = layer_idx == len(effective_slots) - 1
                if is_last_layer and not planted_any_layer:
                    last_wait_reason = f"卡槽 #{slot_num} 当前变灰不可用（冷却中、库存耗尽或阳光不足）"
                    return "waiting", last_wait_reason, frame
                logger.info("叠种底层卡槽 #%d 当前不可用，尝试继续补种上层植物", slot_num)
                continue

            sx, sy = slot_rect.center
            self.adb.tap(sx, sy, delay=False)
            time.sleep(0.22)
            self.adb.tap(cx, cy, delay=False)
            time.sleep(0.30)
            planted_any_layer = True
            last_planted_slot_rect = slot_rect

        if not planted_any_layer:
            return "waiting", last_wait_reason or "对应卡槽暂不可用", frame

        # 步骤 3：等待植物落地并截屏复检（必须与检出标准一致，且纹理比真正恢复才判定补种成功）
        time.sleep(verify_delay)
        latest_frame = self.adb.screencap()
        cur_patch = crop_rect(latest_frame, cell_rect)
        verify_sim = compare_patch_similarity(cur_patch, ref_patch) if ref_patch is not None else 1.0
        verify_emp = self._compute_empty_similarity(cur_patch) if self._empty_patches else 0.0
        verify_det = compute_patch_detail_ratio(cur_patch, ref_patch) if ref_patch is not None else 1.0
        still_missing = self._is_patch_missing(verify_sim, verify_emp, verify_det)
        logger.info(
            "补种复检 (%d行%d列): sim=%.3f (阈值%.2f), emp=%.3f, det=%.2f -> %s",
            spec.row + 1,
            spec.col + 1,
            verify_sim,
            match_threshold,
            verify_emp,
            verify_det,
            "通过" if not still_missing else "未恢复",
        )
        if not still_missing:
            return "ok", "", latest_frame

        # 步骤 4：战斗中允许结合“卡槽成功进入冷却 + 纹理比明显高于空地”做辅助确认（若过场动画挡住点击，卡槽不会进冷却且纹理仍低，绝不假报成功）
        if in_battle and last_planted_slot_rect is not None:
            still_ready = is_seed_slot_ready(latest_frame, last_planted_slot_rect, min_sat, min_val)
            if not still_ready and verify_det > empty_detail_max + 0.08:
                logger.info(
                    "战斗中补种 (%d行%d列) 卡槽已进入冷却且植物轮廓出现 (sim=%.3f, det=%.2f)，确认成功",
                    spec.row + 1,
                    spec.col + 1,
                    verify_sim,
                    verify_det,
                )
                return "ok", "", latest_frame

            # 若卡槽未进入冷却说明点击未种下去（如仍在开局过场动画期间），补点一次原卡槽取消选中待下轮重试
            if still_ready:
                sx, sy = last_planted_slot_rect.center
                self.adb.tap(sx, sy, delay=False)

        return (
            "failed",
            f"补种后复检仍未恢复（sim={verify_sim:.3f}, det={verify_det:.2f}，可能开局动画未结束、障碍物占格或需补叠种上层）",
            latest_frame,
        )

    def inspect_and_replant(self, is_boss_level: bool = False) -> ReplantReport:
        """在静态布阵阶段执行完整巡检、熔断校验、分层自动补种与复检。"""
        if not bool(self.lineup_cfg.get("enabled", True)) or self.snapshot is None:
            return ReplantReport(ok=True)

        # 步骤 1：双帧交叉比对检出缺失格子（Boss 关按需应用独立限定补阵列）
        missing, latest_frame = self.scan_missing_cells_double_frame(is_boss_level=is_boss_level)
        if not missing:
            logger.info("局间阵型体检通过：所有 %d 个受监控格子完好。", len(self._cell_patches))
            return ReplantReport(ok=True)

        # 步骤 2：大面积崩盘熔断检查，防止盲目把植物库存烧光
        max_auto = int(self.lineup_cfg.get("max_auto_replant_cells", 10))
        if len(missing) > max_auto:
            logger.error(
                "缺损格子数 %d 超过熔断阈值 %d，放弃自动补种并上报人工处理。",
                len(missing),
                max_auto,
            )
            return ReplantReport(ok=False, fused=True, missing=missing)

        # 步骤 3：逐格尝试自动补种并复检（复用单格补种核心逻辑）
        retry_count = max(1, int(self.lineup_cfg.get("replant_retry_count", 2)))
        replanted: List[Tuple[int, int]] = []
        failed: List[ReplantFailure] = []

        for item in missing:
            spec = item.spec
            cell_recovered = False
            last_reason = "补种失败"

            for attempt in range(1, retry_count + 1):
                logger.info(
                    "开始补种 (%d行%d列) 第 %d/%d 次尝试，卡槽顺序=%s",
                    spec.row + 1,
                    spec.col + 1,
                    attempt,
                    retry_count,
                    spec.slot_indices,
                )
                status, reason, latest_frame = self.try_replant_cell_once(
                    latest_frame, spec, in_battle=False
                )
                if status == "ok":
                    cell_recovered = True
                    break
                last_reason = reason
                if status == "waiting":
                    logger.warning("补种 (%d行%d列) 跳过: %s", spec.row + 1, spec.col + 1, reason)
                    break

            if cell_recovered:
                replanted.append((spec.row, spec.col))
            else:
                failed.append(
                    ReplantFailure(
                        row=spec.row,
                        col=spec.col,
                        slot_indices=list(spec.slot_indices),
                        reason=last_reason,
                    )
                )

        return ReplantReport(
            ok=(len(failed) == 0),
            fused=False,
            missing=missing,
            replanted=replanted,
            failed=failed,
        )

    def measure_lawnmower_scores(self, frame: np.ndarray) -> Optional[Dict[int, float]]:
        """计算 5 行小推车区域与启动基准图的相似度字典 {row_idx: score}；未配置基准返回 None。"""
        if not bool(self.safety_cfg.get("monitor_lawnmowers", True)):
            return None
        if not self._lawnmower_patches or not self.profile.lawnmower_rects:
            return None

        scores: Dict[int, float] = {}
        for row_idx, ref_patch in self._lawnmower_patches.items():
            if row_idx >= len(self.profile.lawnmower_rects):
                continue
            cur_patch = crop_rect(frame, self.profile.lawnmower_rects[row_idx])
            scores[row_idx] = compare_patch_similarity(cur_patch, ref_patch)
        return scores

    def check_alive_lawnmowers(self, frame: np.ndarray) -> Optional[List[int]]:
        """检查当前仍存活的小推车行号列表（0~4）；若未配置基准则返回 None。"""
        scores = self.measure_lawnmower_scores(frame)
        if scores is None:
            return None

        # 真推车开走后相似度通常跌破 0.45；默认 0.52 可兼顾抗特效波动与防漏报
        threshold = float(self.safety_cfg.get("lawnmower_match_threshold", 0.52))
        return sorted(row_idx for row_idx, sc in scores.items() if sc >= threshold)

    def save_mower_debug_image(
        self,
        frame: np.ndarray,
        scores: Dict[int, float],
        lost_rows: List[int],
        threshold: float,
        level: int,
    ) -> str:
        """在确认小推车触发时保存一张带 M1~M5 检测框与实时分数的诊断截图，便于排查误判或框位偏移。"""
        if frame is None or frame.size == 0:
            return ""
        canvas = frame.copy()
        lost_set = set(lost_rows)
        for row_idx, mrect in enumerate(self.profile.lawnmower_rects):
            sc = scores.get(row_idx)
            color = (0, 0, 255) if row_idx in lost_set else (0, 255, 0)
            cv2.rectangle(canvas, (mrect.x1, mrect.y1), (mrect.x2, mrect.y2), color, 2)
            label = f"M{row_idx + 1}:{sc:.2f}" if sc is not None else f"M{row_idx + 1}:-"
            cv2.putText(
                canvas,
                label,
                (mrect.x1 + 2, max(18, mrect.y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
        cv2.putText(
            canvas,
            f"L{level} lost={[r + 1 for r in lost_rows]} th={threshold:.2f}",
            (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2,
        )
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        base_root = self.root_dir or get_project_root()
        out_path = base_root / "logs" / f"mower_trigger_L{level}_{ts}.png"
        if imwrite_unicode(out_path, canvas):
            return str(out_path)
        return ""

    def count_monitored_cells_by_row(
        self,
        rows_1based: List[int],
        skip_cells: Optional[set] = None,
    ) -> Dict[int, int]:
        """统计指定行（1~5）当前参与战斗受损检测的有效植物格总数（与 detect_damaged_cells_in_rows 口径严格一致）。"""
        counts: Dict[int, int] = {}
        if self.snapshot is None or not rows_1based:
            return counts

        target_rows = {int(r) - 1 for r in rows_1based if 1 <= int(r) <= 5}
        if not target_rows:
            return counts

        ignored_slots = self._get_ignored_replant_slots()
        skipped = skip_cells or set()
        for key_str, spec in self.snapshot.cells.items():
            if not spec.monitored or spec.row not in target_rows:
                continue
            if (spec.row, spec.col) in skipped:
                continue
            # 跳过纯忽略补种卡槽（如底层瓷砖萝卜）与无基准小图的格子
            if spec.slot_indices and not [s for s in spec.slot_indices if s not in ignored_slots]:
                continue
            if key_str not in self._cell_patches:
                continue
            row_1b = spec.row + 1
            counts[row_1b] = counts.get(row_1b, 0) + 1
        return counts

    def detect_damaged_cells_in_rows(
        self,
        frame: np.ndarray,
        rows_1based: List[int],
        damage_threshold: Optional[float] = None,
    ) -> List[MissingCell]:
        """在战斗进行中巡检指定行（1~5）的受监控植物是否受损或缺失。

        采用与基准植物图的综合相似度对比，并叠加空草坪相似度与低纹理双重校验，
        同步支持纤细/小体型植物被炸空检测，并过滤开火与紫瓷砖特效误报。
        """
        if self.snapshot is None or not rows_1based:
            return []

        target_rows = {int(r) - 1 for r in rows_1based if 1 <= int(r) <= 5}
        if not target_rows:
            return []

        dmg_th = (
            float(self.safety_cfg.get("battle_cell_damage_threshold", 0.48))
            if damage_threshold is None
            else float(damage_threshold)
        )
        empty_th = float(self.lineup_cfg.get("empty_match_threshold", 0.78))
        empty_detail_max = float(self.lineup_cfg.get("empty_detail_ratio_max", 0.52))
        require_low_detail = bool(self.safety_cfg.get("battle_damage_require_low_detail", True))
        ignored_slots = self._get_ignored_replant_slots()
        damaged: List[MissingCell] = []

        for key_str, spec in self.snapshot.cells.items():
            if not spec.monitored or spec.row not in target_rows:
                continue
            # 跳过纯忽略补种卡槽（如底层瓷砖萝卜），避免瓷砖特效触发误报重开
            if spec.slot_indices and not [s for s in spec.slot_indices if s not in ignored_slots]:
                continue
            ref_patch = self._cell_patches.get(key_str)
            if ref_patch is None:
                continue

            cur_patch = crop_rect(frame, self.profile.get_cell_rect(spec.row, spec.col))
            baseline_sim = compare_patch_similarity(cur_patch, ref_patch)
            empty_sim = self._compute_empty_similarity(cur_patch)
            detail_ratio = compute_patch_detail_ratio(cur_patch, ref_patch)

            if require_low_detail:
                # 结合中心边缘纹理能量比过滤开火/紫瓷砖/大招光效导致的单纯色彩掉分（活植物实测 sim>=0.46 且 det>=0.60~1.58）
                # 1) 裸空/紫瓷砖空位判据（不强制 empty_sim>=0.78，覆盖底层有紫瓷砖/焦土时 emp 仅 0.52~0.75 但 det 骤降至 <=0.40 的真吃空）
                flat_bare_empty = (
                    baseline_sim < 0.85
                    and detail_ratio <= min(max(0.28, empty_detail_max - 0.10), 0.40)
                )
                # 2) 纤细/小体型植物（如暗影豌豆等沙地占比高植物）被吃空/炸空判据（与 _is_patch_missing 保持一致）
                slender_or_bare_empty = (
                    baseline_sim < 0.90
                    and detail_ratio <= min(empty_detail_max, 0.50)
                    and (
                        not self._empty_patches
                        or (empty_sim >= max(empty_th, 0.78) and empty_sim >= baseline_sim - 0.04)
                    )
                )
                # 3) 墓碑/僵王机器地雷/弹坑等高纹理异物覆盖判据：植物已彻底消失被异物顶替，sim 极低(<0.38)但石块/金属边缘 det 高
                foreign_obstacle = baseline_sim < min(max(0.22, dmg_th - 0.08), 0.38)
                is_damaged = (
                    (baseline_sim < dmg_th and detail_ratio <= empty_detail_max + 0.08)
                    or (
                        bool(self._empty_patches)
                        and empty_sim >= empty_th
                        and baseline_sim < dmg_th + 0.14
                        and detail_ratio <= empty_detail_max + 0.12
                    )
                    or flat_bare_empty
                    or slender_or_bare_empty
                    or foreign_obstacle
                )
            else:
                is_damaged = baseline_sim < dmg_th or (
                    bool(self._empty_patches)
                    and empty_sim >= empty_th
                    and baseline_sim < dmg_th + 0.14
                )

            if is_damaged:
                damaged.append(
                    MissingCell(
                        row=spec.row,
                        col=spec.col,
                        baseline_sim=baseline_sim,
                        empty_sim=empty_sim,
                        spec=spec,
                        detail_ratio=detail_ratio,
                    )
                )

        damaged.sort(key=lambda m: (m.row, m.col))
        return damaged
