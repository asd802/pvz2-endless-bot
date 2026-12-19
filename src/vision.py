"""视觉识别与图像特征比对模块。

负责模板图预加载、界面按钮匹配、草坪格子相似度对比（抗植物待机摇摆）、
卡槽可用性（未变灰）判断、能量豆绿色高亮检测以及画面静止检测。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import Rect

logger = logging.getLogger(__name__)


@dataclass
class MatchResult:
    """模板匹配命中结果。"""

    # 命中的模板名（不含扩展名）
    name: str
    # 匹配置信度（0~1）
    score: float
    # 命中区域中心 X 坐标（原图坐标系）
    cx: int
    # 命中区域中心 Y 坐标（原图坐标系）
    cy: int
    # 命中区域外接矩形（原图坐标系）
    rect: Rect


def crop_rect(frame: np.ndarray, rect: Rect) -> np.ndarray:
    """从整帧画面安全裁剪指定矩形区域，自动做边界保护。"""
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, rect.x1))
    y1 = max(0, min(h - 1, rect.y1))
    x2 = max(x1 + 1, min(w, rect.x2))
    y2 = max(y1 + 1, min(h, rect.y2))
    return frame[y1:y2, x1:x2]


def imread_unicode(path: Path) -> Optional[np.ndarray]:
    """兼容 Windows 中文路径的图片读取方法。"""
    if not path.exists():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, image: np.ndarray) -> bool:
    """兼容 Windows 中文路径的图片保存方法。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        return False
    encoded.tofile(str(path))
    return True


def compare_patch_similarity(patch_a: np.ndarray, patch_b: np.ndarray) -> float:
    """计算两个格子/局部区域的综合相似度（0~1），兼顾色彩与结构以抗植物摇摆动画。"""
    if patch_a is None or patch_b is None or patch_a.size == 0 or patch_b.size == 0:
        return 0.0

    # 步骤 1：统一缩放至固定尺寸并内缩边缘 10%，减少相邻格子植物越界干扰
    size = (64, 64)
    a_resized = cv2.resize(patch_a, size, interpolation=cv2.INTER_AREA)
    b_resized = cv2.resize(patch_b, size, interpolation=cv2.INTER_AREA)
    a_core = a_resized[6:58, 6:58]
    b_core = b_resized[6:58, 6:58]

    # 步骤 2：HSV 色相-饱和度二维直方图相关性（对轻微位移/摇摆非常鲁棒）
    hsv_a = cv2.cvtColor(a_core, cv2.COLOR_BGR2HSV)
    hsv_b = cv2.cvtColor(b_core, cv2.COLOR_BGR2HSV)
    hist_a = cv2.calcHist([hsv_a], [0, 1], None, [24, 16], [0, 180, 0, 256])
    hist_b = cv2.calcHist([hsv_b], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist_a, hist_a, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    cv2.normalize(hist_b, hist_b, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    hist_corr = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
    hist_score = max(0.0, min(1.0, (hist_corr + 1.0) / 2.0))

    # 步骤 3：高斯模糊后的灰度归一化相关系数（捕捉整体明暗轮廓变化）
    gray_a = cv2.GaussianBlur(cv2.cvtColor(a_core, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    gray_b = cv2.GaussianBlur(cv2.cvtColor(b_core, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    res = cv2.matchTemplate(gray_a, gray_b, cv2.TM_CCOEFF_NORMED)
    struct_score = max(0.0, min(1.0, (float(res[0][0]) + 1.0) / 2.0))

    # 步骤 4：色彩占 65%、轮廓占 35%，既抗呼吸动画又能在植物消失/换种时明显掉分
    return 0.65 * hist_score + 0.35 * struct_score


def compute_patch_detail_ratio(cur_patch: np.ndarray, ref_patch: np.ndarray) -> float:
    """计算当前格子中心区域与基准植物图的边缘纹理能量比（cur / ref）。

    植物被吃空退化为平滑空草坪/地砖后，中心轮廓梯度能量会明显骤降（通常 < 0.62）；
    而残血裂纹植物仍保留甚至增加轮廓边缘，能量比通常接近或高于 0.85，能精准区分“被吃空”与“仅残血”。
    """
    if cur_patch is None or ref_patch is None or cur_patch.size == 0 or ref_patch.size == 0:
        return 1.0

    size = (64, 64)
    cur_gray = cv2.cvtColor(cv2.resize(cur_patch, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    ref_gray = cv2.cvtColor(cv2.resize(ref_patch, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    # 仅取中心区域，避开四边相邻格子的植物叶片或地砖缝干扰
    cur_core = cur_gray[10:54, 10:54]
    ref_core = ref_gray[10:54, 10:54]

    cur_gx = cv2.Sobel(cur_core, cv2.CV_32F, 1, 0, ksize=3)
    cur_gy = cv2.Sobel(cur_core, cv2.CV_32F, 0, 1, ksize=3)
    ref_gx = cv2.Sobel(ref_core, cv2.CV_32F, 1, 0, ksize=3)
    ref_gy = cv2.Sobel(ref_core, cv2.CV_32F, 0, 1, ksize=3)

    cur_energy = float(np.mean(cv2.magnitude(cur_gx, cur_gy)))
    ref_energy = float(np.mean(cv2.magnitude(ref_gx, ref_gy)))
    if ref_energy < 1e-3:
        return 1.0
    return cur_energy / ref_energy


def measure_seed_slot_hsv(frame: np.ndarray, slot_rect: Rect) -> Tuple[float, float]:
    """计算指定卡槽内部中心区域的平均饱和度与平均亮度 (mean_sat, mean_val)。"""
    patch = crop_rect(frame, slot_rect)
    h, w = patch.shape[:2]
    # 取卡槽中间区域，避开卡槽外框和底部阳光数字区
    inner = patch[int(h * 0.18) : int(h * 0.72), int(w * 0.18) : int(w * 0.82)]
    if inner.size == 0:
        return 0.0, 0.0
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 1])), float(np.mean(hsv[:, :, 2]))


def is_seed_slot_ready(
    frame: np.ndarray,
    slot_rect: Rect,
    min_saturation: float = 45.0,
    min_brightness: float = 65.0,
) -> bool:
    """判断某个卡槽当前是否处于可点击种植状态（非变灰、非冷却遮罩、有库存且够阳光）。"""
    mean_sat, mean_val = measure_seed_slot_hsv(frame, slot_rect)
    ready = mean_sat >= min_saturation and mean_val >= min_brightness
    logger.debug(
        "卡槽可用性检测: sat=%.1f (阈值%.1f), val=%.1f (阈值%.1f) -> %s",
        mean_sat,
        min_saturation,
        mean_val,
        min_brightness,
        ready,
    )
    return ready


def measure_plant_food_ratios(
    frame: np.ndarray,
    pf_rects: List[Rect],
) -> List[float]:
    """计算底部每个能量豆圆洞核心区的亮绿发光像素占比列表（0~1），彻底排除薄荷绿外壳与空洞底色。"""
    if not pf_rects:
        return []

    # 按中文版实机像素标定：
    # - 豆条薄荷绿外壳为 H=72~83, S=86~97；空圆洞为 H=91, V=49；
    # - 点亮的能量豆为黄绿/亮绿 H=32~68, S>=115, V>=120（兼容高光闪烁帧同时保持空槽 0.000）。
    lower_green = np.array([32, 115, 120], dtype=np.uint8)
    upper_green = np.array([68, 255, 255], dtype=np.uint8)

    ratios: List[float] = []
    for rect in pf_rects:
        patch = crop_rect(frame, rect)
        h, w = patch.shape[:2]
        if h == 0 or w == 0:
            ratios.append(0.0)
            continue
        # 仅裁剪每个圆槽中心 60% 核心区，防止槽位外框或相邻绿色加号【+】边缘渗入
        y1, y2 = int(h * 0.20), max(int(h * 0.20) + 1, int(h * 0.80))
        x1, x2 = int(w * 0.20), max(int(w * 0.20) + 1, int(w * 0.80))
        core = patch[y1:y2, x1:x2]
        hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower_green, upper_green)
        ratio = float(np.count_nonzero(mask)) / float(mask.size)
        ratios.append(round(ratio, 3))
    return ratios


def get_ready_plant_food_rects(
    frame: np.ndarray,
    pf_rects: List[Rect],
    green_ratio_threshold: float = 0.12,
) -> List[Rect]:
    """扫描底部全部能量豆槽，返回所有检测到亮绿色可用能量豆的槽位矩形列表。"""
    if not pf_rects:
        return []

    ratios = measure_plant_food_ratios(frame, pf_rects)
    ready_rects = [rect for rect, ratio in zip(pf_rects, ratios) if ratio >= green_ratio_threshold]

    logger.debug(
        "能量豆槽检测: 可用=%d/%d (阈值=%.2f), ratios=%s",
        len(ready_rects),
        len(pf_rects),
        green_ratio_threshold,
        ratios,
    )
    return ready_rects


def find_ready_plant_food_rect(
    frame: np.ndarray,
    pf_rects: List[Rect],
    green_ratio_threshold: float = 0.12,
) -> Optional[Rect]:
    """扫描底部能量豆槽，返回第一个检测到亮绿色可用能量豆的槽位矩形。"""
    ready = get_ready_plant_food_rects(frame, pf_rects, green_ratio_threshold)
    return ready[0] if ready else None


def find_dropped_plant_food_points(
    before_frame: np.ndarray,
    after_frame: np.ndarray,
    search_rect: Rect,
    anchor: Optional[Tuple[int, int]] = None,
    max_points: int = 3,
    prev_frame: Optional[np.ndarray] = None,
    template_matcher: Optional["TemplateMatcher"] = None,
    pre_frames: Optional[List[np.ndarray]] = None,
    occupied_rects: Optional[List[Rect]] = None,
    prefer_near_anchor: bool = False,
) -> List[Tuple[int, int]]:
    """在全草坪范围内精准定位掉落/高速跑动的能量豆实时坐标（融合可选模板 + 多帧绿植背景扣除 + 阵型格降权 + 帧间运动差分）。

    原理：
    1. 若用户截取了可选模板 dropped_plant_food，优先在全草坪做多目标模板匹配；
    2. 视觉无模板方案：合并种花前多帧（pre_frames + before_frame）构建“原有绿植摇摆包络”与“种花前已在闪烁/射击的绿植热区”，
       彻底压制己方第 5 列等绿色射手植物与枪口特效，避免抢占候选点；
    3. 对已种植己方阵型的格子（occupied_rects）施加软降权（不硬屏蔽，兼顾豆子偶尔飞过植物上方），
       并结合帧间运动差分与高光核心评分，确保空地/右半区游走的真能量豆稳定排在第一位。
    """
    if before_frame is None or after_frame is None or before_frame.shape != after_frame.shape:
        return []

    deduped: List[Tuple[int, int]] = []

    # 步骤 1（可选高置信度通道）：若模板库存在 dropped_plant_food（或 dropped_plant_food_* 变体），优先全草坪多目标模板定位
    if template_matcher is not None and any(
        n == "dropped_plant_food" or n.startswith("dropped_plant_food_")
        for n in getattr(template_matcher, "_templates", {}).keys()
    ):
        tpl_hits = template_matcher.match_all_by_prefix(
            after_frame,
            "dropped_plant_food",
            threshold=0.68,
            min_distance_px=40,
            roi=search_rect,
        )
        for hit in tpl_hits[:max_points]:
            deduped.append((hit.cx, hit.cy))
        if len(deduped) >= max_points:
            return deduped[:max_points]

    before_roi = crop_rect(before_frame, search_rect)
    after_roi = crop_rect(after_frame, search_rect)
    if before_roi.size == 0 or after_roi.size == 0:
        return deduped

    # 步骤 2：提取新帧中的荧光绿光晕区与高亮能量豆核心区，并基于种花前多帧扣除静态/摇摆绿植与射击热区
    hsv_after = cv2.cvtColor(after_roi, cv2.COLOR_BGR2HSV)

    # 高亮荧光绿核心（能量豆叶片主体，明显亮于普通草坪和多数植物）
    core_lo = np.array([34, 140, 165], dtype=np.uint8)
    core_hi = np.array([68, 255, 255], dtype=np.uint8)
    after_core = cv2.inRange(hsv_after, core_lo, core_hi)

    # 能量豆自带的强发光高光像素（V>=210，明显强于普通小豌豆子弹与植物边缘）
    sparkle_mask = cv2.inRange(
        hsv_after,
        np.array([26, 65, 210], dtype=np.uint8),
        np.array([76, 255, 255], dtype=np.uint8),
    )

    # 稍宽亮绿/黄绿光晕区（兼容二倍速高速运动模糊与闪烁偏白帧）
    glow_lo = np.array([26, 95, 135], dtype=np.uint8)
    glow_hi = np.array([78, 255, 255], dtype=np.uint8)
    glow_mask = cv2.inRange(hsv_after, glow_lo, glow_hi)

    # 汇集种花前全部参考帧（包含 before_frame 与调用方传入的 pre_frames），去重后统一构建绿植摇摆包络与动态热区
    ref_rois: List[np.ndarray] = []
    seen_ids: set = set()
    for rf in list(pre_frames or []) + [before_frame]:
        if rf is None or rf.shape != after_frame.shape:
            continue
        rid = id(rf)
        if rid in seen_ids:
            continue
        seen_ids.add(rid)
        r_roi = before_roi if rf is before_frame else crop_rect(rf, search_rect)
        if r_roi.shape == after_roi.shape:
            ref_rois.append(r_roi)
    if not ref_rois:
        ref_rois = [before_roi]

    union_pre_core: Optional[np.ndarray] = None
    union_pre_glow: Optional[np.ndarray] = None
    for r_roi in ref_rois:
        hsv_ref = cv2.cvtColor(r_roi, cv2.COLOR_BGR2HSV)
        ref_core = cv2.inRange(hsv_ref, core_lo, core_hi)
        ref_glow = cv2.inRange(hsv_ref, glow_lo, glow_hi)
        union_pre_core = ref_core if union_pre_core is None else cv2.bitwise_or(union_pre_core, ref_core)
        union_pre_glow = ref_glow if union_pre_glow is None else cv2.bitwise_or(union_pre_glow, ref_glow)

    # 膨胀至 19×19 覆盖多帧绿植本体摇摆幅度，避免己方绿色植物轻微晃动反复冒出假候选
    suppress_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    static_green_bg = cv2.dilate(union_pre_core, suppress_k)
    new_core = cv2.bitwise_and(after_core, cv2.bitwise_not(static_green_bg))

    # 构建「种花前已在闪烁/发射的绿植热区」（零硬编码，直接用种花前多帧差分自动定位第 5 列等射手植物与枪口）
    pre_active_green: Optional[np.ndarray] = None
    if len(ref_rois) >= 2 and union_pre_glow is not None:
        pre_changed: Optional[np.ndarray] = None
        for idx_r in range(1, len(ref_rois)):
            p_diff = np.max(cv2.absdiff(ref_rois[idx_r], ref_rois[0]), axis=2)
            p_mask = (p_diff >= 22).astype(np.uint8) * 255
            pre_changed = p_mask if pre_changed is None else cv2.bitwise_or(pre_changed, p_mask)
        if pre_changed is not None:
            active_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))
            pre_active_green = cv2.dilate(cv2.bitwise_and(union_pre_glow, pre_changed), active_k)

    # 与种花前画面做变化差分；若有上一追踪帧，也叠加帧间运动差分捕捉正跑过绿色植物上方的豆子
    diff_before = np.max(cv2.absdiff(after_roi, before_roi), axis=2)
    changed_mask = (diff_before >= 26).astype(np.uint8) * 255

    moved_mask: Optional[np.ndarray] = None
    if prev_frame is not None and prev_frame.shape == after_frame.shape:
        prev_roi = crop_rect(prev_frame, search_rect)
        if prev_roi.shape == after_roi.shape:
            diff_prev = np.max(cv2.absdiff(after_roi, prev_roi), axis=2)
            moved_mask = (diff_prev >= 24).astype(np.uint8) * 255
            changed_mask = cv2.bitwise_or(changed_mask, moved_mask)

    # 合并为新出现的荧光绿候选团：先去细小噪点/细茎，再闭运算连通完整豆叶轮廓
    leaf_mask = cv2.bitwise_and(glow_mask, changed_mask)
    leaf_mask = cv2.bitwise_and(leaf_mask, cv2.bitwise_not(static_green_bg))
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, open_k)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, close_k)

    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return deduped

    ax, ay = anchor if anchor is not None else search_rect.center
    occ_list = occupied_rects or []
    scored: List[Tuple[float, int, int]] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        # 1280x720 下能量豆连通域通常 160~9000 px²，放宽下限至 100 兼容遮挡缩影，压制微小豌豆子弹
        if area < 100.0 or area > 14000.0:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / float(max(1, h))
        if aspect < 0.35 or aspect > 2.8:
            continue

        # 统计该候选块内的亮绿核像素数与高光像素数（真能量豆具有饱满亮绿核+发光光晕，小豌豆子弹远小于此）
        core_px = int(np.count_nonzero(new_core[y : y + h, x : x + w]))
        if core_px < 22:
            continue
        sparkle_px = int(np.count_nonzero(sparkle_mask[y : y + h, x : x + w]))

        # 统计该候选块的帧间运动活跃度（正在全图跑动的能量豆在两帧间呈整块移动）
        motion_bonus = 1.0
        if moved_mask is not None:
            moved_px = int(np.count_nonzero(moved_mask[y : y + h, x : x + w]))
            moved_ratio = moved_px / float(max(1, w * h))
            if moved_ratio >= 0.18:
                motion_bonus = 1.65

        # 面积与发光加权：真能量豆在 1280x720 下通常宽高 >= 24px、面积 320~6000 且带亮绿高光；强力压制微小豌豆子弹
        is_full_bean_size = (area >= 320.0) and (max(w, h) >= 24) and (core_px >= 45)
        if is_full_bean_size:
            size_weight = 2.2 if area <= 6000.0 else 1.1
        elif area < 260.0 and max(w, h) < 24:
            size_weight = 0.25
        else:
            size_weight = 0.65
        glow_bonus = 1.35 if sparkle_px >= 25 else 1.0

        # 压制种花前就已在闪烁/射击的绿植热区（如己方第 5 列绿色射手与枪口）
        pre_active_weight = 1.0
        if pre_active_green is not None:
            pre_act_px = int(np.count_nonzero(pre_active_green[y : y + h, x : x + w]))
            pre_act_ratio = pre_act_px / float(max(1, w * h))
            if pre_act_ratio >= 0.25:
                pre_active_weight = 0.10
            elif pre_act_ratio >= 0.10:
                pre_active_weight = 0.35

        cx = search_rect.x1 + x + w // 2
        cy = search_rect.y1 + y + h // 2

        # 对已知种植了己方阵型植物的格子施加软降权（不硬屏蔽，兼顾豆子偶尔飞过植物上方）
        occupied_weight = 1.0
        if occ_list and any(r.x1 <= cx <= r.x2 and r.y1 <= cy <= r.y2 for r in occ_list):
            occupied_weight = 0.18

        dist = float(((cx - ax) ** 2 + (cy - ay) ** 2) ** 0.5)
        if prefer_near_anchor and anchor is not None:
            # 第 1 轮出豆瞬间（t≈1.5s）豆子物理上必在能量花附近 240px 内，强力优先近花目标并压制开局首波远处起射/僵尸干扰
            if dist <= 240.0:
                continuity_bonus = 2.6 - 0.6 * (dist / 240.0)
            elif dist <= 360.0:
                continuity_bonus = 1.15
            else:
                continuity_bonus = 0.35
        else:
            # 后续全图追踪轮仅保留轻微轨迹连续性加权（至多 1.25 倍），保证豆子跑到全图任何位置都能排第 1
            continuity_bonus = 1.0 + 0.25 / (1.0 + dist / 220.0)

        score = (
            (core_px * 2.4 + area * 0.35)
            * size_weight
            * glow_bonus
            * motion_bonus
            * continuity_bonus
            * pre_active_weight
            * occupied_weight
        )
        scored.append((score, cx, cy))

    scored.sort(key=lambda t: t[0], reverse=True)
    for _, cx, cy in scored:
        if all((cx - px) ** 2 + (cy - py) ** 2 >= 38 * 38 for px, py in deduped):
            deduped.append((cx, cy))
            if len(deduped) >= max_points:
                break
    return deduped


def read_level_progress_percent(
    frame: np.ndarray,
    progress_bar_rect: Optional[Rect],
    direction: str = "right_to_left",
) -> Optional[float]:
    """读取顶部关卡波次进度条的绿色填充百分比（0.0~100.0），抗旗帜/僵尸头遮挡且不依赖旗子数量。

    原理：
    1. 保留完整纵向高度（不再硬切底部 15% 以免误切贴底细绿条），使用兼容进度条高光/阴影的绿松/亮绿 HSV 范围；
    2. 自动聚焦到绿色像素最密集的窄水平条带（peak_row ± 6px），同时滤除上方旗帜与远处杂色；
    3. 从起点端（默认右侧=0%）向终点端扫描并允许跨过红旗与僵尸头造成的遮挡间隙（最大 15% 宽度），
       同时校验整段填充密度（>= 40%），既不被旗帜截断，也不被远处偶发绿叶拉高误跳。
    """
    if frame is None or frame.size == 0 or progress_bar_rect is None:
        return None

    patch = crop_rect(frame, progress_bar_rect)
    h, w = patch.shape[:2]
    if h < 4 or w < 20:
        return None

    # 步骤 1：提取进度条绿色填充像素（覆盖顶缘高光偏浅绿与底缘暗绿，同时排除灰僵尸头、红旗与深灰空槽）
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lower_bar = np.array([32, 95, 95], dtype=np.uint8)
    upper_bar = np.array([92, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_bar, upper_bar) > 0

    # 步骤 2：自动聚焦绿色进度条所在的窄水平行带（不再一刀切裁掉底部，精准锁定细长绿条主体）
    row_green_counts = np.sum(mask, axis=1)
    max_row_green = int(np.max(row_green_counts)) if row_green_counts.size else 0
    if max_row_green < max(4, int(w * 0.025)):
        # 尚未出现绿色进度填充（开局 0%）
        return 0.0

    peak_row = int(np.argmax(row_green_counts))
    band_lo = max(0, peak_row - 6)
    band_hi = min(h, peak_row + 7)
    local_counts = row_green_counts[band_lo:band_hi]
    rel_rows = np.where(local_counts >= max(3, int(max_row_green * 0.30)))[0]
    band_rows = (rel_rows + band_lo) if rel_rows.size else np.array([peak_row])

    band_mask = mask[band_rows, :]
    col_fill_ratio = np.mean(band_mask, axis=0)
    filled_cols = col_fill_ratio >= 0.25

    # 步骤 3：从起点端向终点端扫描主填充段，支持跨过红旗与僵尸头造成的遮挡（最大约 15% 宽度）
    max_gap = max(14, int(round(w * 0.15)))
    start_zone = max(6, int(round(w * 0.24)))
    dir_mode = (direction or "right_to_left").strip().lower()

    if dir_mode == "left_to_right":
        if not bool(np.any(filled_cols[:start_zone])):
            return 0.0
        furthest = 0
        gap = 0
        for x in range(w):
            if filled_cols[x]:
                furthest = x + 1
                gap = 0
            else:
                gap += 1
                if furthest > 0 and gap > max_gap:
                    break
        # 校验从起点到前缘的整体绿色填充密度（防止远处单点杂绿通过极端连跳拉高进度）
        if furthest > start_zone:
            density = float(np.mean(filled_cols[:furthest]))
            if density < 0.38:
                # 退回首段致密绿色区间
                tight_gap = max(6, int(round(w * 0.06)))
                furthest, gap = 0, 0
                for x in range(w):
                    if filled_cols[x]:
                        furthest = x + 1
                        gap = 0
                    else:
                        gap += 1
                        if furthest > 0 and gap > tight_gap:
                            break
        pct = 100.0 * float(furthest) / float(w)
    else:
        # 默认 right_to_left（中文版 PVZ2）：起点在右侧 0%，向左涨到 100%
        if not bool(np.any(filled_cols[w - start_zone :])):
            return 0.0
        leftmost = w
        gap = 0
        for x in range(w - 1, -1, -1):
            if filled_cols[x]:
                leftmost = x
                gap = 0
            else:
                gap += 1
                if leftmost < w and gap > max_gap:
                    break
        span = w - leftmost
        if span > start_zone:
            density = float(np.mean(filled_cols[leftmost:]))
            if density < 0.38:
                tight_gap = max(6, int(round(w * 0.06)))
                leftmost, gap = w, 0
                for x in range(w - 1, -1, -1):
                    if filled_cols[x]:
                        leftmost = x
                        gap = 0
                    else:
                        gap += 1
                        if leftmost < w and gap > tight_gap:
                            break
        pct = 100.0 * float(w - leftmost) / float(w)

    return round(max(0.0, min(100.0, pct)), 1)


def detect_boss_hp_bar_layout(
    frame: np.ndarray,
    boss_hit_rect: Optional[Rect] = None,
) -> Optional[Tuple[Rect, Rect]]:
    """自动定位顶部僵王 Boss 血条内部填充区与左侧静态骷髅锚点 (bar_rect, anchor_rect)。

    兼容用户截取的三种 boss_hp_bar 模板形态（仅骷髅头、骷髅+血条、纯血条）以及无模板兜底：
    - 仅在画面顶部确实存在连续水平高饱和高亮彩色血条（兼容红/橙/黄/绿/蓝/紫全阶段血条色）时返回坐标；
    - 自动跳过左侧纵向高出细血条的僵尸头图标，防止绿色僵尸头残留在血条框内导致空血漏判。
    """
    if frame is None or frame.size == 0:
        return None

    fh, fw = frame.shape[:2]
    if fh < 100 or fw < 200:
        return None

    # 步骤 1：根据 boss_hp_bar 模板命中位置（或标准顶部 HUD 范围）确定候选血条搜索带
    wide_tpl_threshold = max(90, int(fw * 0.08))
    if boss_hit_rect is not None:
        if boss_hit_rect.width >= wide_tpl_threshold:
            sx1 = max(0, boss_hit_rect.x1)
            sx2 = min(int(fw * 0.64), max(boss_hit_rect.x2, boss_hit_rect.x1 + int(fw * 0.28)))
        else:
            # 模板仅为左侧骷髅/标志：血条紧邻其右侧横向延伸
            sx1 = max(0, boss_hit_rect.x2 - max(4, boss_hit_rect.width // 6))
            sx2 = min(int(fw * 0.64), boss_hit_rect.x2 + int(fw * 0.30))
        sy1 = max(0, boss_hit_rect.y1 - 4)
        sy2 = min(int(fh * 0.16), boss_hit_rect.y2 + 4)
    else:
        sx1 = int(fw * 0.205)
        sx2 = int(fw * 0.56)
        sy1 = int(fh * 0.020)
        sy2 = int(fh * 0.105)

    if sx2 - sx1 < 40 or sy2 - sy1 < 8:
        return None

    search_roi = Rect(x1=sx1, y1=sy1, x2=sx2, y2=sy2)
    patch = crop_rect(frame, search_roi)
    ph, pw = patch.shape[:2]
    if ph < 6 or pw < 40:
        return None

    # 步骤 2：提取所有阶段通用彩色血条像素（S>=105 且 V>=115，覆盖红/橙/黄/绿/青/蓝/紫，排除暗槽与灰黄沙地背景）
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    vivid_mask = (hsv[:, :, 1] >= 105) & (hsv[:, :, 2] >= 115)

    band_h = max(5, min(9, ph // 4))
    best_score = (0, 0.0)
    best_len = 0
    best_y = 0
    best_start = 0
    best_end = 0
    for y in range(0, max(1, ph - band_h + 1)):
        band_slice = vivid_mask[y : y + band_h, :]
        col_ratio = np.mean(band_slice, axis=0)
        col_ok = col_ratio >= 0.55
        # 扫描最长连续填充段（容忍 <=3px 的阶段刻度暗缝），同长度优先选条带内彩色密度最高者（紧贴血条正中）
        cur_start = -1
        cur_end = -1
        gap = 0
        runs: List[Tuple[int, int]] = []
        for x in range(pw):
            if bool(col_ok[x]):
                if cur_start < 0:
                    cur_start = x
                cur_end = x + 1
                gap = 0
            elif cur_start >= 0:
                gap += 1
                if gap > 3:
                    runs.append((cur_start, cur_end))
                    cur_start = -1
                    cur_end = -1
                    gap = 0
        if cur_start >= 0:
            runs.append((cur_start, cur_end))
        for r_start, r_end in runs:
            span = r_end - r_start
            if span < max(16, best_len - 4):
                continue
            density = float(np.mean(band_slice[:, r_start:r_end]))
            # 按长度为主、条带内纯净彩色密度为次评分（同长血条自动对准正中，杜绝贴边带入背景像素）
            cand_score = (span // 4, round(density, 4), span)
            if cand_score > best_score:
                best_score = cand_score
                best_len = span
                best_y = y
                best_start = r_start
                best_end = r_end

    min_run = max(36, int(fw * 0.035))
    if best_len < min_run:
        return None

    # 步骤 3：若搜索框包含了左侧高出细血条的绿皮僵尸头图标，将 bar_x1 精准右移越过图标列，避免空血时误留绿色像素
    adj_start = best_start
    max_skull_skip = min(36, best_len // 4)
    col_total_vivid = np.sum(vivid_mask, axis=0)
    for offset in range(max_skull_skip):
        cx_i = best_start + offset
        if cx_i >= best_end - 12:
            break
        if int(col_total_vivid[cx_i]) > band_h + 6:
            adj_start = cx_i + 1
        else:
            break
    if best_end - adj_start < 24:
        adj_start = best_start

    # 步骤 3.5：在选定横向血条列范围内，精确收缩纵向边界至高纯度彩色血柱行（剔除上下金属框与背景行）
    row_lo = max(0, best_y - 3)
    row_hi = min(ph, best_y + band_h + 3)
    tight_rows = [
        ry
        for ry in range(row_lo, row_hi)
        if float(np.mean(vivid_mask[ry, adj_start:best_end])) >= 0.70
    ]
    if len(tight_rows) >= 4:
        bar_y1 = search_roi.y1 + tight_rows[0]
        bar_y2 = search_roi.y1 + tight_rows[-1] + 1
    else:
        bar_y1 = search_roi.y1 + best_y
        bar_y2 = min(fh, bar_y1 + band_h)

    bar_x1 = search_roi.x1 + adj_start
    detected_x2 = search_roi.x1 + best_end
    if boss_hit_rect is not None and boss_hit_rect.width >= wide_tpl_threshold:
        bar_x2 = min(search_roi.x2, max(detected_x2, boss_hit_rect.x2 - 4))
    else:
        bar_x2 = min(search_roi.x2, max(detected_x2, bar_x1 + max(best_len, int(fw * 0.22))))
    if bar_x2 - bar_x1 < 24 or bar_y2 - bar_y1 < 4:
        return None

    bar_rect = Rect(x1=bar_x1, y1=bar_y1, x2=bar_x2, y2=bar_y2)

    # 步骤 4：构建左侧静态骷髅/端帽锚点框（用于识别 Boss 击杀后整个血条 HUD 整体消失）
    if boss_hit_rect is not None and boss_hit_rect.width < wide_tpl_threshold:
        anchor_rect = boss_hit_rect
    else:
        anchor_w = max(28, int(fh * 0.052))
        anchor_h = max(26, int(fh * 0.052))
        bar_cy = (bar_y1 + bar_y2) // 2
        ax1 = max(0, bar_x1 - anchor_w + 4)
        ay1 = max(0, bar_cy - anchor_h // 2)
        ax2 = min(fw, max(ax1 + 16, bar_x1 + 4))
        ay2 = min(fh, max(ay1 + 16, bar_cy + anchor_h // 2))
        anchor_rect = Rect(x1=ax1, y1=ay1, x2=ax2, y2=ay2)

    return bar_rect, anchor_rect


def measure_boss_hp_bar(
    frame: np.ndarray,
    bar_rect: Optional[Rect],
) -> Optional[Dict[str, float]]:
    """测量已锁定 Boss 血条框内的实时剩余血量指标（fill_ratio / head_fill_ratio / dark_ratio）。

    - fill_ratio: 整条血条中仍为高饱和高亮彩色血柱的列占比（0~1）；
    - head_fill_ratio: 血条最左端约 14% 核心区（血量从右向左扣减的最后残留区）的彩色列占比（0~1）；
    - dark_ratio: 血条内处于深色空槽（V<=110）的像素占比（用于区分真正空血槽与单帧受击白闪）。
    """
    if frame is None or frame.size == 0 or bar_rect is None:
        return None
    patch = crop_rect(frame, bar_rect)
    ph, pw = patch.shape[:2]
    if ph < 3 or pw < 16:
        return None

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    vivid_mask = (hsv[:, :, 1] >= 105) & (hsv[:, :, 2] >= 115)
    col_vivid = np.mean(vivid_mask, axis=0) >= 0.45

    fill_ratio = float(np.mean(col_vivid))
    head_w = max(10, min(pw, max(12, pw // 7)))
    head_fill_ratio = float(np.mean(col_vivid[:head_w]))
    dark_ratio = float(np.mean(hsv[:, :, 2] <= 110))
    return {
        "fill_ratio": round(fill_ratio, 4),
        "head_fill_ratio": round(head_fill_ratio, 4),
        "dark_ratio": round(dark_ratio, 4),
    }


def compute_frame_diff_score(frame_a: np.ndarray, frame_b: np.ndarray) -> float:
    """计算两帧画面的归一化平均绝对差异（0~255），用于检测战斗画面是否卡死。"""
    if frame_a is None or frame_b is None or frame_a.shape != frame_b.shape:
        return 255.0
    small_a = cv2.resize(cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY), (160, 90))
    small_b = cv2.resize(cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY), (160, 90))
    return float(np.mean(cv2.absdiff(small_a, small_b)))


class TemplateMatcher:
    """模板图片缓存与匹配器，启动时一次性加载到内存避免循环读盘。"""

    def __init__(self, templates_dir: Path, default_threshold: float = 0.80) -> None:
        """初始化并预加载指定目录下的全部 PNG 模板图。"""
        # 模板图存放目录
        self.templates_dir = templates_dir
        # 默认匹配阈值
        self.default_threshold = float(default_threshold)
        # 内存模板字典: 模板名 -> BGR 图像
        self._templates: Dict[str, np.ndarray] = {}
        self.reload()

    def reload(self) -> None:
        """重新扫描并加载模板目录中的全部 .png 文件。"""
        self._templates.clear()
        if not self.templates_dir.exists():
            logger.warning("模板目录不存在: %s（界面识别将仅依赖兜底坐标）", self.templates_dir)
            return

        for file in sorted(self.templates_dir.glob("*.png")):
            img = imread_unicode(file)
            if img is not None:
                self._templates[file.stem] = img
        logger.info("已预加载 %d 个界面模板: %s", len(self._templates), list(self._templates.keys()))

    def get_template(self, name: str) -> Optional[np.ndarray]:
        """获取已预加载的指定模板图像矩阵，不存在返回 None。"""
        return self._templates.get(name)

    def has_template(self, name: str) -> bool:
        """判断指定名称的模板是否已加载。"""
        return name in self._templates

    def match(
        self,
        frame: np.ndarray,
        name: str,
        threshold: Optional[float] = None,
        roi: Optional[Rect] = None,
    ) -> Optional[MatchResult]:
        """在整帧或指定 ROI 区域内查找目标模板，未达到阈值返回 None。"""
        tpl = self._templates.get(name)
        if tpl is None:
            return None

        target_img = crop_rect(frame, roi) if roi is not None else frame
        offset_x = roi.x1 if roi is not None else 0
        offset_y = roi.y1 if roi is not None else 0

        th, tw = tpl.shape[:2]
        fh, fw = target_img.shape[:2]
        if th > fh or tw > fw:
            return None

        res = cv2.matchTemplate(target_img, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        min_score = self.default_threshold if threshold is None else float(threshold)
        if float(max_val) < min_score:
            return None

        x1 = offset_x + int(max_loc[0])
        y1 = offset_y + int(max_loc[1])
        rect = Rect(x1=x1, y1=y1, x2=x1 + tw, y2=y1 + th)
        cx, cy = rect.center
        return MatchResult(name=name, score=float(max_val), cx=cx, cy=cy, rect=rect)

    def match_any(
        self,
        frame: np.ndarray,
        names: List[str],
        threshold: Optional[float] = None,
    ) -> Optional[MatchResult]:
        """依次匹配一组候选模板，返回置信度最高且达标的命中结果。"""
        best: Optional[MatchResult] = None
        for name in names:
            hit = self.match(frame, name, threshold=threshold)
            if hit is not None and (best is None or hit.score > best.score):
                best = hit
        return best

    def match_all_by_prefix(
        self,
        frame: np.ndarray,
        prefix: str,
        threshold: Optional[float] = None,
        min_distance_px: int = 36,
        roi: Optional[Rect] = None,
    ) -> List[MatchResult]:
        """匹配所有名称以 prefix 开头的模板，返回经中心距离去重（NMS）后的全部命中结果。

        适用于结算画面统计出现次数（如 1 个或多个禅境花园植物花盆图标）。
        """
        matched_names = [n for n in self._templates.keys() if n == prefix or n.startswith(f"{prefix}_")]
        if not matched_names:
            return []

        target_img = crop_rect(frame, roi) if roi is not None else frame
        offset_x = roi.x1 if roi is not None else 0
        offset_y = roi.y1 if roi is not None else 0
        min_score = self.default_threshold if threshold is None else float(threshold)
        fh, fw = target_img.shape[:2]

        raw_hits: List[MatchResult] = []
        for name in matched_names:
            tpl = self._templates[name]
            th, tw = tpl.shape[:2]
            if th > fh or tw > fw:
                continue

            res = cv2.matchTemplate(target_img, tpl, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= min_score)
            for y, x in zip(ys.tolist(), xs.tolist()):
                x1 = offset_x + int(x)
                y1 = offset_y + int(y)
                rect = Rect(x1=x1, y1=y1, x2=x1 + tw, y2=y1 + th)
                cx, cy = rect.center
                raw_hits.append(
                    MatchResult(
                        name=name,
                        score=float(res[y, x]),
                        cx=cx,
                        cy=cy,
                        rect=rect,
                    )
                )

        # 按置信度从高到低做简易非极大值抑制，避免同一花盆被相邻像素或多张变体模板重复计数
        raw_hits.sort(key=lambda h: h.score, reverse=True)
        deduped: List[MatchResult] = []
        min_dist_sq = min_distance_px * min_distance_px
        for hit in raw_hits:
            if all((hit.cx - k.cx) ** 2 + (hit.cy - k.cy) ** 2 >= min_dist_sq for k in deduped):
                deduped.append(hit)
        return deduped


def find_sun_points(
    frame: np.ndarray,
    search_rect: Rect,
    max_points: int = 4,
) -> List[Tuple[int, int]]:
    """在指定区域内检测掉落的亮黄色阳光中心坐标（供普通主线关卡自动收阳光使用）。"""
    patch = crop_rect(frame, search_rect)
    if patch.size == 0:
        return []

    # 阳光呈高亮度暖黄/金黄色，通过 HSV 掩码结合面积过滤筛出典型阳光团
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([18, 120, 210], dtype=np.uint8), np.array([36, 255, 255], dtype=np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scored: List[Tuple[float, int, int]] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        # 过滤过小噪点与过大背景亮斑
        if area < 220.0 or area > 9000.0:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / float(max(1, h))
        if aspect < 0.55 or aspect > 1.8:
            continue
        cx = search_rect.x1 + x + w // 2
        cy = search_rect.y1 + y + h // 2
        scored.append((area, cx, cy))

    scored.sort(key=lambda t: t[0], reverse=True)
    return [(cx, cy) for _, cx, cy in scored[:max_points]]


def verify_white_text_exact_match(
    cur_patch: np.ndarray,
    tpl_patch: np.ndarray,
    min_full_iou: float = 0.75,
    min_right_iou: float = 0.75,
    ratio_tolerance: float = 0.14,
) -> Tuple[bool, Dict[str, float]]:
    """对深底白字文本区域做像素级二值掩码核验，杜绝「1/10~9/10」误匹配成「10/10」。

    原理：先提取高亮度低饱和度的纯白字掩码，计算整行白字在 ±1px 容错下的最佳 IoU，
    再使用同一对齐偏移专门校验右半区（数字区如 10/10）的白字 IoU 与白字像素数比值。
    """
    if cur_patch is None or tpl_patch is None or cur_patch.size == 0 or tpl_patch.size == 0:
        return False, {"full_iou": 0.0, "right_iou": 0.0, "right_ratio": 0.0}

    h, w = tpl_patch.shape[:2]
    if cur_patch.shape[:2] != (h, w):
        cur_patch = cv2.resize(cur_patch, (w, h), interpolation=cv2.INTER_AREA)

    # 提取纯白文字二值掩码（高亮度、低饱和度，彻底滤除深紫色底纹）
    hsv_cur = cv2.cvtColor(cur_patch, cv2.COLOR_BGR2HSV)
    hsv_tpl = cv2.cvtColor(tpl_patch, cv2.COLOR_BGR2HSV)
    lower_white = np.array([0, 0, 170], dtype=np.uint8)
    upper_white = np.array([180, 105, 255], dtype=np.uint8)
    mask_cur = cv2.inRange(hsv_cur, lower_white, upper_white) > 0
    mask_tpl = cv2.inRange(hsv_tpl, lower_white, upper_white) > 0

    tpl_total = int(np.count_nonzero(mask_tpl))
    if tpl_total < 15:
        return False, {"full_iou": 0.0, "right_iou": 0.0, "right_ratio": 0.0}

    # 在 ±1 像素微小偏移内寻找整行最佳对齐，容忍抗锯齿抖动同时严防字符错位
    best_full_iou = -1.0
    best_shift = (0, 0)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted = np.roll(np.roll(mask_cur, dy, axis=0), dx, axis=1)
            inter = int(np.count_nonzero(shifted & mask_tpl))
            union = int(np.count_nonzero(shifted | mask_tpl))
            iou = float(inter) / float(max(1, union))
            if iou > best_full_iou:
                best_full_iou = iou
                best_shift = (dy, dx)

    # 使用整行同一对齐偏移，专门检验右半数字区（10/10 vs 1/10~9/10 会在此处明显错位掉分）
    dy, dx = best_shift
    aligned_cur = np.roll(np.roll(mask_cur, dy, axis=0), dx, axis=1)
    split_x = max(0, w // 2)
    right_cur = aligned_cur[:, split_x:]
    right_tpl = mask_tpl[:, split_x:]
    right_tpl_cnt = int(np.count_nonzero(right_tpl))
    right_cur_cnt = int(np.count_nonzero(right_cur))

    if right_tpl_cnt < 8:
        right_iou = best_full_iou
        right_ratio = float(np.count_nonzero(aligned_cur)) / float(tpl_total)
    else:
        r_inter = int(np.count_nonzero(right_cur & right_tpl))
        r_union = int(np.count_nonzero(right_cur | right_tpl))
        right_iou = float(r_inter) / float(max(1, r_union))
        right_ratio = float(right_cur_cnt) / float(right_tpl_cnt)

    passed = (
        best_full_iou >= min_full_iou
        and right_iou >= min_right_iou
        and abs(1.0 - right_ratio) <= ratio_tolerance
    )
    metrics = {
        "full_iou": round(best_full_iou, 3),
        "right_iou": round(right_iou, 3),
        "right_ratio": round(right_ratio, 3),
    }
    return passed, metrics


# 延迟初始化的本地 RapidOCR 引擎单例（避免重复加载 ONNX 模型）
_OCR_ENGINE: Any = None
_OCR_INIT_TRIED: bool = False


def _get_ocr_engine() -> Any:
    """按需加载本地 RapidOCR 引擎（兼容 rapidocr_onnxruntime 与 rapidocr），未安装时返回 None。"""
    global _OCR_ENGINE, _OCR_INIT_TRIED
    if _OCR_INIT_TRIED:
        return _OCR_ENGINE
    _OCR_INIT_TRIED = True

    for mod_name in ("rapidocr_onnxruntime", "rapidocr"):
        try:
            mod = __import__(mod_name, fromlist=["RapidOCR"])
            cls = getattr(mod, "RapidOCR")
            _OCR_ENGINE = cls()
            logger.info("已加载本地 OCR 引擎 (%s)，支持文字进度读取与全流程界面文字兜底识别。", mod_name)
            return _OCR_ENGINE
        except Exception as exc:
            logger.debug("尝试加载 OCR 模块 %s 跳过: %s", mod_name, exc)

    logger.warning("未检测到 rapidocr-onnxruntime，将退回模板图模式；建议运行 0_环境检测与一键安装.bat 补装依赖。")
    return None


def is_ocr_available() -> bool:
    """返回本地 OCR 引擎是否可用。"""
    return _get_ocr_engine() is not None


@dataclass
class OcrTextBox:
    """单条本地 OCR 识别到的屏幕文字与精确点击坐标。"""

    # 识别出的纯文本（已去首尾空白）
    text: str
    # 文本框中心 X/Y（基于整张截图的绝对坐标）
    cx: int
    cy: int
    # 文本框外接矩形（绝对坐标）
    rect: Rect
    # OCR 置信度（0~1）
    score: float = 1.0


# 默认禁止误点的付费/取消类危险词，防止 Boss 抽卡及弹窗流程误花钻石或点错取消
DEFAULT_FORBIDDEN_BUTTON_WORDS: Tuple[str, ...] = (
    "钻",
    "购买",
    "买",
    "充值",
    "支付",
    "消费",
    "刷新",
    "重抽",
    "商城",
    "商店",
    "礼包",
    "月卡",
    "VIP",
    "元",
    "￥",
    "¥",
    "取消",
    "返回",
    "退出",
    "放弃",
    "清空",
    "重开",
    "重新开始",
)

# 危险付费邻近词：若某按钮紧邻这些字样（如“20钻石再选”），一并拦截防误花钻
DEFAULT_PAY_NEARBY_WORDS: Tuple[str, ...] = (
    "钻",
    "购买",
    "充值",
    "支付",
    "刷新",
    "消费",
    "￥",
    "¥",
)


def ocr_detect_text_boxes(
    frame: np.ndarray,
    roi: Optional[Rect] = None,
) -> List[OcrTextBox]:
    """对整帧或指定 ROI 执行一次本地 RapidOCR，返回全部文字及其绝对屏幕中心坐标。"""
    engine = _get_ocr_engine()
    if engine is None or frame is None or frame.size == 0:
        return []

    target = crop_rect(frame, roi) if roi is not None else frame
    if target.size == 0:
        return []
    ox = roi.x1 if roi is not None else 0
    oy = roi.y1 if roi is not None else 0

    try:
        raw = engine(target)
    except Exception as exc:
        logger.debug("全屏 OCR 识别失败: %s", exc)
        return []

    results: List[OcrTextBox] = []

    def _append_box(pts: Any, text_val: Any, score_val: Any) -> None:
        txt = str(text_val or "").strip()
        if not txt:
            return
        try:
            xs = [int(round(float(p[0]))) + ox for p in pts]
            ys = [int(round(float(p[1]))) + oy for p in pts]
        except Exception:
            return
        if not xs or not ys:
            return
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        rect = Rect(x1=x1, y1=y1, x2=max(x1 + 1, x2), y2=max(y1 + 1, y2))
        try:
            sc = float(score_val) if score_val is not None else 1.0
        except (TypeError, ValueError):
            sc = 1.0
        results.append(OcrTextBox(text=txt, cx=rect.center[0], cy=rect.center[1], rect=rect, score=sc))

    # 兼容新版 rapidocr 返回对象 (.boxes / .txts / .scores) 与旧版 rapidocr_onnxruntime 返回元组 (list, elapse)
    if hasattr(raw, "txts") and hasattr(raw, "boxes"):
        boxes_seq = getattr(raw, "boxes", None) or []
        txts_seq = getattr(raw, "txts", None) or []
        scores_seq = getattr(raw, "scores", None)
        if scores_seq is None:
            scores_seq = [1.0] * len(txts_seq)
        for pts, txt, sc in zip(boxes_seq, txts_seq, scores_seq):
            _append_box(pts, txt, sc)
    elif isinstance(raw, tuple) and len(raw) >= 1 and raw[0]:
        for item in raw[0]:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                pts = item[0]
                txt = item[1]
                sc = item[2] if len(item) >= 3 else 1.0
                _append_box(pts, txt, sc)

    return results


def find_ocr_button(
    boxes: List[OcrTextBox],
    include_keywords: Tuple[str, ...],
    exclude_keywords: Tuple[str, ...] = DEFAULT_FORBIDDEN_BUTTON_WORDS,
    forbidden_nearby_keywords: Tuple[str, ...] = DEFAULT_PAY_NEARBY_WORDS,
    min_score: float = 0.50,
    max_text_len: int = 8,
    prefer_lower: bool = True,
) -> Optional[OcrTextBox]:
    """从 OCR 结果中按关键字优先级定位最安全的可点击按钮，严格排除付费/取消/超长提示文本。"""
    if not boxes or not include_keywords:
        return None

    # 预先收集所有带付费/钻石关键字的文字框，用于邻近危险排除
    pay_boxes = [
        b
        for b in boxes
        if any(bad in b.text for bad in forbidden_nearby_keywords)
    ]

    # 若调用方显式要求查找某个关键字（例如重开流程明确查找“重新开始”），自动从默认禁词中放行该词，同时保留其余付费/放弃禁词
    effective_excludes = tuple(
        bad for bad in exclude_keywords if not any(bad in kw or kw in bad for kw in include_keywords)
    )

    candidates: List[Tuple[int, int, int, float, int, OcrTextBox]] = []
    for box in boxes:
        if box.score < min_score:
            continue
        clean = re.sub(r"\s+", "", box.text)
        if not clean or len(clean) > max_text_len:
            continue
        if any(bad in clean for bad in effective_excludes):
            continue

        # 按 include_keywords 顺序确定优先级，并优先精确匹配与更短的纯按钮文字
        matched_prio = -1
        exact = 0
        for prio, kw in enumerate(include_keywords):
            if kw in clean:
                matched_prio = prio
                exact = 1 if clean == kw else 0
                break
        if matched_prio < 0:
            continue

        # 若该按钮附近 95×50px 内紧贴着“钻石/购买/刷新”等付费提示，则视为高风险按钮直接跳过
        near_pay = False
        for pb in pay_boxes:
            if pb is box:
                continue
            if abs(pb.cx - box.cx) <= 95 and abs(pb.cy - box.cy) <= 50:
                near_pay = True
                break
        if near_pay:
            continue

        y_rank = box.cy if prefer_lower else -box.cy
        candidates.append((matched_prio, -exact, len(clean), -box.score, -y_rank, box))

    if not candidates:
        return None
    candidates.sort(key=lambda t: (t[0], t[1], t[2], t[3], t[4]))
    return candidates[0][5]


def read_weekly_pot_progress(
    frame: np.ndarray,
    expected_total: int = 15,
) -> Tuple[Optional[Tuple[int, int]], List[str]]:
    """通过本地 OCR 直接读取结算弹窗里的「本周盆栽：X/上限」进度（默认上限 15，支持任意自定义上限）。

    参数：
    - expected_total: 用户配置的本周盆栽上限（如 15/20），用于在“盆栽”文字识别偏差时精准锁定分母。

    返回 ((当前数, 总数) 或 None, 识别到的全部文本行列表)。
    """
    engine = _get_ocr_engine()
    if engine is None or frame is None or frame.size == 0:
        return None, []

    # 裁剪画面中央紫色结算弹窗区域，兼顾速度并排除左上角阳光和右上角钻石干扰
    h, w = frame.shape[:2]
    roi = frame[int(h * 0.20) : int(h * 0.94), int(w * 0.22) : int(w * 0.78)]
    if roi.size == 0:
        return None, []

    try:
        raw = engine(roi)
    except Exception as exc:
        logger.error("结算画面 OCR 执行失败: %s", exc)
        return None, []

    # 兼容 rapidocr_onnxruntime 返回 (result_list, elapse) 与新版 rapidocr 返回对象 .txts
    texts: List[str] = []
    if hasattr(raw, "txts"):
        texts = [str(t).strip() for t in (raw.txts or []) if str(t).strip()]
    elif isinstance(raw, tuple) and len(raw) >= 1 and raw[0]:
        for item in raw[0]:
            if isinstance(item, (list, tuple)) and len(item) >= 2 and item[1]:
                texts.append(str(item[1]).strip())

    if not texts:
        return None, []

    # 统一全角标点并拼接，防止「本周盆栽：」与「12/15」被切分成两个相邻文本框
    normalized = " ".join(texts).replace("：", ":").replace("／", "/")
    exp_tot = max(1, int(expected_total))

    # 步骤 1：优先匹配明确带有“盆/栽”关键字的分数（如 本周盆栽:12/15、盆裁 15/15）
    kw_candidates: List[Tuple[int, int]] = []
    for match in re.finditer(r"[盆栽][^\d]{0,8}(\d+)\s*/\s*(\d+)", normalized):
        cur, total = int(match.group(1)), int(match.group(2))
        if total > 0 and 0 <= cur <= total:
            kw_candidates.append((cur, total))
    if kw_candidates:
        for cur, total in kw_candidates:
            if total == exp_tot:
                return (cur, total), texts
        return kw_candidates[0], texts

    # 步骤 2：兜底按配置上限精准匹配分母（如 15），避开结算页「水晶 X/20000」等大额分数干扰
    all_fracs: List[Tuple[int, int]] = []
    for m in re.finditer(r"(\d+)\s*/\s*(\d+)", normalized):
        cur, total = int(m.group(1)), int(m.group(2))
        if total > 0 and 0 <= cur <= total:
            all_fracs.append((cur, total))
            if total == exp_tot:
                return (cur, total), texts

    # 步骤 3：若游戏临时调整上限导致与配置分母不一致，次优匹配合理小分母区间 (5~100)
    for cur, total in all_fracs:
        if 5 <= total <= 100:
            return (cur, total), texts

    return None, texts


def read_seed_slot_numbers(frame: np.ndarray, slot_rect: Rect) -> List[int]:
    """通过本地 RapidOCR 读取单个植物卡槽上的全部数字（如库存数与阳光消耗数），用于确认种植后库存是否 -1。"""
    engine = _get_ocr_engine()
    if engine is None or frame is None or frame.size == 0:
        return []

    # 左右略宽外扩(6/8px)防止角落数量角标被截断，上下仅扩 4px 避免串入相邻卡槽
    h, w = frame.shape[:2]
    padded = Rect(
        x1=max(0, slot_rect.x1 - 6),
        y1=max(0, slot_rect.y1 - 4),
        x2=min(w, slot_rect.x2 + 8),
        y2=min(h, slot_rect.y2 + 4),
    )
    patch = crop_rect(frame, padded)
    if patch.size == 0:
        return []

    # 放大 2 倍并补齐 12px 边缘留白，显著提升 RapidOCR 对卡槽贴边小数字的检出率
    enlarged = cv2.resize(patch, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    bordered = cv2.copyMakeBorder(enlarged, 12, 12, 12, 12, cv2.BORDER_REPLICATE)
    try:
        raw = engine(bordered)
    except Exception as exc:
        logger.debug("卡槽数字 OCR 读取失败: %s", exc)
        return []

    texts: List[str] = []
    if hasattr(raw, "txts"):
        texts = [str(t).strip() for t in (raw.txts or []) if str(t).strip()]
    elif isinstance(raw, tuple) and len(raw) >= 1 and raw[0]:
        for item in raw[0]:
            if isinstance(item, (list, tuple)) and len(item) >= 2 and item[1]:
                texts.append(str(item[1]).strip())

    nums: List[int] = []
    for txt in texts:
        for tok in re.findall(r"\d+", txt):
            nums.append(int(tok))
    return nums


def has_slot_number_decreased(before_nums: List[int], after_nums: List[int]) -> bool:
    """判断种植前后卡槽数字是否出现库存减少（自动剔除保持不变的阳光消耗/阶数等数字）。"""
    if not before_nums:
        return False

    # 逐个抵消种植前后完全不变的数字（例如固定的阳光消耗 175、植物阶数等）
    rem_before = list(before_nums)
    rem_after = list(after_nums)
    for val in list(before_nums):
        if val in rem_after:
            rem_before.remove(val)
            rem_after.remove(val)

    # 情况 1：唯一变化的数字减少了 1~2（如 15 -> 14，最典型且置信度最高）
    if len(rem_before) == 1 and len(rem_after) == 1:
        diff = rem_before[0] - rem_after[0]
        if 1 <= diff <= 2 and rem_after[0] >= 0:
            return True

    # 情况 2：冷却遮罩导致阳光消耗等其它数字漏读，但剩余变化数字中仍存在精确 -1（如 [15, 175] -> [14]）
    if 1 <= len(rem_before) <= 3 and 1 <= len(rem_after) <= 3:
        for b_val in rem_before:
            if (b_val - 1) in rem_after and (b_val - 1) >= 0:
                return True

    # 情况 3：最后 1 株种完后，角标数字从 1 变成空白/隐藏（仅剩 1 被消除）
    if len(rem_before) == 1 and len(rem_after) == 0 and rem_before[0] == 1:
        return True

    return False


def compare_slot_with_card(frame: np.ndarray, slot_rect: Rect, card_img: np.ndarray) -> float:
    """比对左侧/顶部指定卡槽当前显示的植物与共享卡片图库模板的相似度（0~1）。

    用于选卡阶段自动换卡前确认：若目标卡槽里已经是该植物卡则直接跳过，防止误点卸载。
    """
    if frame is None or card_img is None or frame.size == 0 or card_img.size == 0:
        return 0.0
    slot_patch = crop_rect(frame, slot_rect)
    if slot_patch.size == 0:
        return 0.0
    return compare_patch_similarity(slot_patch, card_img)
