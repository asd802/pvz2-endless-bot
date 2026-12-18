"""纯中文设备布局校准与界面按钮模板截取工具（无尽挑战与主世界彻底隔离）。

支持通过 `--scope endless`（无尽挑战专用）与 `--scope main_world`（主世界刷盆栽专用）
分别校准并存储至：
- profiles/<配置名>/endless/
- profiles/<配置名>/main_world/

每一步均弹出纯中文可视化引导窗口，校准完当场弹出对齐校验图，没对齐可一键重框。
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# 限制 OpenBLAS/OMP 线程数为 1，避免与模拟器同跑时 numpy/opencv 报内存分配失败
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2

# 允许直接通过 `python tools/calibrate.py` 运行
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adb_client import AdbClient
from src.config import (
    DeviceProfile,
    Point,
    Rect,
    get_profile_dir,
    get_shared_default_map_path,
    load_app_config,
    load_device_profile,
    save_device_profile,
)
from src.ui_helpers import (
    ask_number_chinese,
    ask_seed_bar_options_chinese,
    confirm_preview_chinese,
    select_point_chinese,
    select_roi_chinese,
)
from src.vision import crop_rect, imwrite_unicode, measure_plant_food_ratios, read_level_progress_percent

# 无尽挑战专用模板清单（存入 profiles/<配置名>/endless/templates/）
ENDLESS_TEMPLATES: List[Tuple[str, str]] = [
    ("btn_start_battle", "布阵界面【开始战斗】按钮（若选卡后直接开打可跳过不截）"),
    ("select_cards_banner", "选卡界面独有标志【选择你的植物】标题或左下角【清空卡牌】（必填，防止与布阵混淆）"),
    ("btn_lets_rock", "选卡界面右下角【开始战斗 / 一起摇滚吧】按钮（必填）"),
    ("btn_last_selection", "选卡界面【上次选择】按钮（若游戏已自动记住上次卡牌可不截）"),
    ("btn_next_level", "过关结算【下一关/继续】按钮（必填）"),
    ("btn_pause", "战斗界面右上角【暂停】按钮（必填）"),
    ("btn_shovel", "战斗界面【铲子】按钮（用于自动铲旧植物换新植物，可选）"),
    ("btn_restart_level", "暂停菜单里的【重新开始】按钮（靠近房子的第2列受损自动重开必填）"),
    ("btn_restart_confirm", "点重新开始后的二次【确定/确认】按钮（若弹出确认框请截取）"),
    ("btn_speed_off", "战斗界面【未开启二倍速】按钮（推荐，用于进战先开二倍速）"),
    ("btn_speed_on", "战斗界面【已开启二倍速】按钮（推荐，用于确认二倍速已生效）"),
    ("btn_right_flag", "开局右侧【提前来波/出怪旗子】按钮（可选，截取后仅在旗子出现时精准点击）"),
    ("dropped_plant_food", "掉落/弹跳在草坪上的绿色能量豆（可选，截取后全图追踪收豆更精准）"),
    ("boss_hp_bar", "Boss 战界面【僵王血条/Boss标志】（推荐，用于确认 Boss 关并喂豆）"),
    ("boss_buff_banner", "Boss 关前【补给抽卡界面标题/标志】（推荐）"),
    ("btn_buff_confirm", "Boss 关前抽卡【确认/进入】按钮（推荐）"),
    ("buff_plant_food", "Boss 补给选项图标【能量豆】（可选）"),
    ("buff_gold_card", "Boss 补给选项图标【金卡数量】（可选）"),
    ("buff_purple_card", "Boss 补给选项图标【紫卡数量】（可选）"),
    ("buff_all_cards", "Boss 补给选项图标【全植物数量】（可选）"),
    ("defeat_banner", "失败界面【僵尸吃掉了你的脑子/失败标志】（推荐）"),
    ("all_clear_banner", "无尽挑战全部 149 关通关后的最终完成标志（可选，用于兜底识别全通）"),
    ("popup_network", "断网/重连异常弹窗特征区域（可选）"),
]


def run_layout_calibration(
    adb: AdbClient,
    profile_name: str,
    scope: str = "endless",
    interactive: bool = True,
) -> None:
    """纯中文交互式标定设备草坪网格、卡槽、能量豆槽与小推车区域（无尽与主世界分开存储与校验）。"""
    is_main_world = scope == "main_world"
    mode_cn = "主世界刷盆栽" if is_main_world else "无尽挑战"
    total_steps = 4 if is_main_world else 5

    if interactive:
        print(f"\n================ 【{mode_cn}】专用画面布局校准 ================")
        if is_main_world:
            print("请将游戏停留在【主世界目标关卡的 5x9 草坪布阵界面】（能看清 5x9 地砖格、左侧卡槽、底部豆槽）。")
        else:
            print("请将游戏停留在【无尽挑战的 5x9 草坪布阵界面】（能看清 5x9 草坪、卡槽、小推车和底部豆槽）。")
        print("提示：截图前记得按 F12 关掉 MuMu 的按键提示白字。")
        input("准备好后按回车键截屏开始校准...")

    frame = adb.screencap()
    h, w = frame.shape[:2]
    print(f"已截取当前设备画面，分辨率: {w}x{h}")

    while True:
        # 第 1 步：框选 5x9 草坪棋盘区
        lawn_rect = select_roi_chinese(
            frame,
            window_title=f"【{mode_cn}】第 1/{total_steps} 步：框选 5×9 草坪棋盘",
            step_hint=(
                f"【第 1/{total_steps} 步 - 框选 5×9 草坪】请按住鼠标左键，只框中间的 5 行 × 9 列地砖/草坪棋盘区域：\n"
                "起点=第1行第1格的左上角，终点=第5行第9格的右下角（千万不要把左边的卡槽、台阶或上面的阳光栏框进去！）"
            ),
            allow_skip=False,
        )
        if lawn_rect is None:
            raise RuntimeError("草坪区域为必选项，校准已取消。")

        # 第 2 步：框选植物卡槽区并弹窗确认数量与排列方向
        seed_rect = select_roi_chinese(
            frame,
            window_title=f"【{mode_cn}】第 2/{total_steps} 步：框选植物卡槽",
            step_hint=(
                f"【第 2/{total_steps} 步 - 框选植物卡槽】请按住鼠标左键，只框住植物卡槽那一整条：\n"
                "若是左侧竖排，从第1张卡左上角拖到最后1张卡右下角（宽度只包卡片本身，不要往右拉到草坪上，也别框上面的阳光框！）"
            ),
            allow_skip=False,
        )
        if seed_rect is None:
            raise RuntimeError("卡槽区域为必选项，校准已取消。")

        slot_count, orientation = ask_seed_bar_options_chinese(default_count=8, default_orient="vertical")

        # 第 3 步：框选底部能量豆槽（可选）
        pf_rects: List[Rect] = []
        pf_bar = select_roi_chinese(
            frame,
            window_title=f"【{mode_cn}】第 3/{total_steps} 步：框选底部能量豆圆洞槽（可选）",
            step_hint=(
                f"【第 3/{total_steps} 步 - 框选能量豆圆洞】请只紧贴框住中间那 4~5 个【小圆洞】排成的一小条：\n"
                "注意：千万不要把最左边的大绿色能量豆图标和最右边的绿色加号【+】按钮框进去！（框到【+】会误判成永远有豆！）"
            ),
            allow_skip=True,
        )
        if pf_bar is not None:
            pf_count = ask_number_chinese(
                title="设置能量豆槽格数",
                prompt="你刚才框选的底部能量豆条一共有几个圆格？（常见为 4 或 5）",
                default_value=5,
                min_val=1,
                max_val=8,
            )
            slot_w = pf_bar.width / float(pf_count)
            for i in range(pf_count):
                pf_rects.append(
                    Rect(
                        x1=int(round(pf_bar.x1 + i * slot_w)),
                        y1=pf_bar.y1,
                        x2=int(round(pf_bar.x1 + (i + 1) * slot_w)),
                        y2=pf_bar.y2,
                    )
                )

        # 第 4 步（仅无尽模式）：框选左侧 5 行小推车区域
        mower_rects: List[Rect] = []
        if not is_main_world:
            mower_col = select_roi_chinese(
                frame,
                window_title=f"【{mode_cn}】第 4/{total_steps} 步：框选左侧 5 辆小推车（可选）",
                step_hint=(
                    f"【第 4/{total_steps} 步 - 框选 5 辆小推车】请从第 1 行小推车左上角拖到第 5 行小推车右下角（只框那一竖列推车），"
                    "用于战斗中监控推车是否被触发；如不需要监控可点【跳过这一步】。"
                ),
                allow_skip=True,
            )
            if mower_col is not None:
                row_h = mower_col.height / 5.0
                for r in range(5):
                    mower_rects.append(
                        Rect(
                            x1=mower_col.x1,
                            y1=int(round(mower_col.y1 + r * row_h)),
                            x2=mower_col.x2,
                            y2=int(round(mower_col.y1 + (r + 1) * row_h)),
                        )
                    )

        # 最后一步：点选兜底按钮（开始战斗 + 暂停）
        buttons: Dict[str, Point] = {}
        start_pt = select_point_chinese(
            frame,
            window_title=f"【{mode_cn}】第 {total_steps}/{total_steps} 步(1/2)：点选【开始战斗】按钮",
            step_hint="请点击画面上【开始战斗】按钮的中心位置（如果当前画面没有这个按钮，直接点【跳过这一步】）。",
            allow_skip=True,
        )
        if start_pt is not None:
            buttons["start_battle"] = start_pt

        pause_pt = select_point_chinese(
            frame,
            window_title=f"【{mode_cn}】第 {total_steps}/{total_steps} 步(2/2)：点选【暂停】按钮",
            step_hint="请点击画面右上角【暂停 ||】按钮的中心位置（没有可点【跳过这一步】）。",
            allow_skip=True,
        )
        if pause_pt is not None:
            buttons["pause"] = pause_pt

        # 保留同模式旧 Profile 里已标好的 Boss 抽卡位、顶部进度条和其他按钮
        existing_buff_rects: List[Rect] = []
        existing_progress_bar_rect = None
        try:
            old = load_device_profile(profile_name, scope=scope, root=PROJECT_ROOT)
            existing_buff_rects = old.buff_slot_rects
            existing_progress_bar_rect = old.progress_bar_rect
            for k, v in old.buttons.items():
                buttons.setdefault(k, v)
        except FileNotFoundError:
            pass

        profile = DeviceProfile(
            name=profile_name,
            screen_width=w,
            screen_height=h,
            lawn_rect=lawn_rect,
            seed_bar_rect=seed_rect,
            seed_slot_count=slot_count,
            seed_bar_orientation=orientation,
            plant_food_rects=pf_rects,
            lawnmower_rects=mower_rects,
            buff_slot_rects=existing_buff_rects,
            progress_bar_rect=existing_progress_bar_rect,
            buttons=buttons,
        )

        # 生成校验预览图并当场弹窗让用户肉眼确认是否对齐，没对齐立刻重框
        preview = frame.copy()
        for r in range(5):
            for c in range(9):
                cr = profile.get_cell_rect(r, c)
                cv2.rectangle(preview, (cr.x1, cr.y1), (cr.x2, cr.y2), (0, 255, 0), 2)
        for s in range(1, profile.seed_slot_count + 1):
            sr = profile.get_seed_slot_rect(s)
            cv2.rectangle(preview, (sr.x1, sr.y1), (sr.x2, sr.y2), (0, 220, 255), 2)
            cv2.putText(preview, f"#{s}", (sr.x1 + 4, sr.y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        for idx, pr in enumerate(profile.plant_food_rects, start=1):
            cv2.rectangle(preview, (pr.x1, pr.y1), (pr.x2, pr.y2), (255, 200, 0), 2)
            cv2.putText(preview, f"PF{idx}", (pr.x1 + 2, pr.y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
        for idx, mr in enumerate(profile.lawnmower_rects, start=1):
            cv2.rectangle(preview, (mr.x1, mr.y1), (mr.x2, mr.y2), (0, 120, 255), 2)
            cv2.putText(preview, f"M{idx}", (mr.x1 + 2, mr.y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 255), 1)
        if profile.progress_bar_rect is not None:
            pr = profile.progress_bar_rect
            cv2.rectangle(preview, (pr.x1, pr.y1), (pr.x2, pr.y2), (255, 0, 255), 2)
            cv2.putText(preview, "PROG", (pr.x1 + 2, max(16, pr.y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)

        aligned = confirm_preview_chinese(
            preview,
            window_title=f"【{mode_cn}】校准对齐校验预览",
            hint_text=(
                "请检查下方校验图：\n"
                "1. 绿色 5×9 网格是否正好压在每一块草坪/石砖格子上？\n"
                "2. 黄色 #1~#8 框是否正好紧贴每一张植物卡？\n"
                "对齐就点绿色【对齐没问题，保存配置】，歪了点橙色【没对齐，重新框选】！"
            ),
        )
        if aligned:
            save_path = save_device_profile(profile, scope=scope, root=PROJECT_ROOT)
            preview_path = get_profile_dir(profile_name, scope=scope, root=PROJECT_ROOT) / "calibration_preview.png"
            imwrite_unicode(preview_path, preview)
            # 无尽模式下同时留存一张干净原始画面作为设备通用复用底图（方便可视化编阵免重截）
            if not is_main_world:
                shared_map = get_shared_default_map_path(profile_name, root=PROJECT_ROOT)
                if not shared_map.is_file():
                    imwrite_unicode(shared_map, frame)
            print(f"\n【{mode_cn}】校准已完成并独立保存至: {save_path}")
            print(f"校验预览图已保存至: {preview_path}")
            return
        print("\n你选择了重新框选，现在重新开始第 1 步...")


def run_template_capture(adb: AdbClient, profile_name: str, scope: str = "endless") -> None:
    """纯中文交互式截取无尽挑战专用模板图，独立存入 profiles/<name>/endless/templates/。"""
    tpl_dir = get_profile_dir(profile_name, scope=scope, root=PROJECT_ROOT) / "templates"
    tpl_dir.mkdir(parents=True, exist_ok=True)

    print("\n================ 【无尽挑战】专用模板截取工具 ================")
    print(f"保存位置: {tpl_dir}（与主世界模板完全隔离）")
    for idx, (name, desc) in enumerate(ENDLESS_TEMPLATES, start=1):
        exists_flag = "[已截取]" if (tpl_dir / f"{name}.png").exists() else "[未截取]"
        print(f"  {idx:2d}. {name:<20s} {exists_flag} - {desc}")
    print("==============================================================")

    while True:
        raw = input("\n请输入要截取的无尽模板序号或名称（直接回车或输入 q 结束）: ").strip()
        if not raw or raw.lower() == "q":
            break
        if raw.isdigit() and 1 <= int(raw) <= len(ENDLESS_TEMPLATES):
            tpl_name, tpl_desc = ENDLESS_TEMPLATES[int(raw) - 1]
        else:
            tpl_name, tpl_desc = raw, f"自定义模板 {raw}"

        input(f"请将游戏切到包含【{tpl_desc}】的画面，按回车键立即截屏...")
        frame = adb.screencap()
        rect = select_roi_chinese(
            frame,
            window_title=f"【无尽模板截取】{tpl_name}",
            step_hint=f"请用鼠标拖拽框选目标区域：{tpl_desc}（尽量紧贴目标文字/图标，避开动态背景）",
            allow_skip=True,
        )
        if rect is None:
            print(f"已跳过模板 [{tpl_name}]。")
            continue

        patch = crop_rect(frame, rect)
        out_file = tpl_dir / f"{tpl_name}.png"
        imwrite_unicode(out_file, patch)
        print(f"无尽模板已保存: {out_file} ({patch.shape[1]}x{patch.shape[0]})")


def run_buff_slots_calibration(
    adb: AdbClient,
    profile_name: str,
    scope: str = "endless",
    interactive: bool = True,
) -> None:
    """在 Boss 关前抽卡补给界面纯中文标定免费选项槽位（严禁框选钻石购买位）。"""
    profile = load_device_profile(profile_name, scope=scope, root=PROJECT_ROOT)
    if interactive:
        print("\n请将游戏停留在【无尽挑战 - Boss 关前补给抽卡界面】。")
        input("准备好后按回车键截屏...")
    frame = adb.screencap()

    count = ask_number_chinese(
        title="Boss 免费补给槽数量",
        prompt="本界面有几个【免费】可选补给槽位？（默认 3，不要算钻石项）",
        default_value=3,
        min_val=1,
        max_val=5,
    )
    slots: List[Rect] = []
    for i in range(1, count + 1):
        rect = select_roi_chinese(
            frame,
            window_title=f"【Boss 免费抽卡位】第 {i}/{count} 个免费槽",
            step_hint=f"请框选第 {i} 个【免费】补给选项槽位（千万不要框到需要花钻石的选项！）。",
            allow_skip=True,
        )
        if rect is not None:
            slots.append(rect)

    confirm_pt = select_point_chinese(
        frame,
        window_title="【Boss 抽卡】点选确认进入按钮",
        step_hint="请点击选完免费补给后的【确认/继续】按钮中心（没有可点跳过）。",
        allow_skip=True,
    )
    profile.buff_slot_rects = slots
    if confirm_pt is not None:
        profile.buttons["buff_confirm"] = confirm_pt

    save_path = save_device_profile(profile, scope=scope, root=PROJECT_ROOT)
    print(f"已更新 {len(slots)} 个免费 Boss 补给槽位到: {save_path}")


def run_progress_bar_calibration(
    adb: AdbClient,
    profile_name: str,
    scope: str = "endless",
    interactive: bool = True,
) -> None:
    """单独框选顶部关卡波次进度条区域并当场校验绿色填充百分比（不影响已有网格/卡槽/小推车校准）。"""
    profile = load_device_profile(profile_name, scope=scope, root=PROJECT_ROOT)
    if interactive:
        print("\n================ 【无尽挑战】顶部关卡进度条单独校准 ================")
        print("请将游戏停留在【战斗进行中，能清晰看到顶部横向进度条】的画面（可点暂停前或刚出绿色进度条时截取）。")
        print("说明：程序直接按绿色进度条宽度计算 0%~100% 百分比，与旗子数量完全无关！")
        input("准备好后按回车键截屏...")
    frame = adb.screencap()

    while True:
        rect = select_roi_chinese(
            frame,
            window_title="【无尽顶部进度条校准】框选横向细长进度条轨道",
            step_hint=(
                "请紧贴框选顶部横向细长进度条轨道本身（从最左端 100% 拖到最右端 0%）：\n"
                "注意上下尽量贴紧进度条黑框，不要把上方红旗和下方植物叶子框进去！"
            ),
            allow_skip=True,
        )
        if rect is None:
            print("已取消顶部进度条校准，未修改配置。")
            return

        # 当场试读当前画面的绿色进度百分比并生成校验图，方便肉眼核对是否框准
        pct = read_level_progress_percent(frame, rect, direction="right_to_left")
        pct_text = f"{pct:.1f}%" if pct is not None else "无法读取"
        preview = frame.copy()
        cv2.rectangle(preview, (rect.x1, rect.y1), (rect.x2, rect.y2), (255, 0, 255), 2)
        cv2.putText(
            preview,
            f"PROG: {pct_text}",
            (rect.x1, max(24, rect.y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        ok = confirm_preview_chinese(
            preview,
            window_title="顶部进度条校准校验",
            hint_text=(
                f"当前框选区域识别到的波次进度为：【{pct_text}】（按中文版从右往左涨计算）。\n"
                "请确认紫色框是否正好紧贴横向绿色进度条轨道、且百分比读数与你肉眼看到的绿条长度基本一致？"
            ),
        )
        if ok:
            profile.progress_bar_rect = rect
            save_path = save_device_profile(profile, scope=scope, root=PROJECT_ROOT)
            print(f"\n顶部进度条坐标已保存至: {save_path}（实时试读进度: {pct_text}）")
            return
        print("\n你选择了重新框选顶部进度条...")


def run_plant_food_calibration(
    adb: AdbClient,
    profile_name: str,
    scope: str = "endless",
    interactive: bool = True,
) -> None:
    """单独重新框选底部中间的 4~5 个能量豆小圆洞并当场试读可用豆数（不影响已有网格/卡槽/小推车/进度条校准）。"""
    profile = load_device_profile(profile_name, scope=scope, root=PROJECT_ROOT)
    if interactive:
        print("\n================ 【无尽挑战】底部能量豆圆洞槽单独校准 ================")
        print("请将游戏停留在【战斗画面，能清晰看到底部能量豆条】。")
        print("重要：只紧贴框住中间那 4~5 个小圆洞，千万不要框到最左边大豆图标和最右边绿色【+】加号按钮！")
        input("准备好后按回车键截屏...")
    frame = adb.screencap()

    while True:
        pf_bar = select_roi_chinese(
            frame,
            window_title="【无尽底部豆槽校准】只框中间 4~5 个小圆洞（别框左右大豆和+号）",
            step_hint=(
                "请紧贴框住底部能量豆条中间那一排【小圆洞】（例如 5 个小黑洞/亮绿洞）：\n"
                "左边止步于第 1 个小圆洞左缘（不要框左边大能量豆图标），右边止步于最后 1 个小圆洞右缘（绝不要框右边绿色【+】号！）"
            ),
            allow_skip=True,
        )
        if pf_bar is None:
            print("已取消底部豆槽校准，未修改配置。")
            return

        default_cnt = len(profile.plant_food_rects) if 1 <= len(profile.plant_food_rects) <= 8 else 5
        pf_count = ask_number_chinese(
            title="设置能量豆圆洞格数",
            prompt="你刚才框选的中间小圆洞一共有几个？（常见为 4 或 5）",
            default_value=default_cnt,
            min_val=1,
            max_val=8,
        )
        pf_rects: List[Rect] = []
        slot_w = pf_bar.width / float(pf_count)
        for i in range(pf_count):
            pf_rects.append(
                Rect(
                    x1=int(round(pf_bar.x1 + i * slot_w)),
                    y1=pf_bar.y1,
                    x2=int(round(pf_bar.x1 + (i + 1) * slot_w)),
                    y2=pf_bar.y2,
                )
            )

        # 当场试读每个小圆洞核心绿占比并弹窗校验
        ratios = measure_plant_food_ratios(frame, pf_rects)
        ready_cnt = sum(1 for r in ratios if r >= 0.12)
        preview = frame.copy()
        for idx, (pr, ratio) in enumerate(zip(pf_rects, ratios), start=1):
            color = (0, 255, 0) if ratio >= 0.12 else (0, 180, 255)
            cv2.rectangle(preview, (pr.x1, pr.y1), (pr.x2, pr.y2), color, 2)
            cv2.putText(
                preview,
                f"{idx}:{ratio:.2f}",
                (pr.x1, max(18, pr.y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )

        ok = confirm_preview_chinese(
            preview,
            window_title="底部能量豆槽校准校验",
            hint_text=(
                f"当前识别到的可用能量豆为：【{ready_cnt}/{pf_count} 颗】（各槽核心绿占比={ratios}）。\n"
                "请核对：1) 每个方框是否正好套在 1 个小圆洞上、未碰到最右侧绿色【+】号？\n"
                "2) 识别出的豆数是否与游戏画面当前真实豆数完全一致（0 豆时应全部显示 0.00）？"
            ),
        )
        if ok:
            profile.plant_food_rects = pf_rects
            save_path = save_device_profile(profile, scope=scope, root=PROJECT_ROOT)
            print(f"\n底部 {pf_count} 个能量豆圆洞坐标已保存至: {save_path}（实时试读: {ready_cnt}/{pf_count} 颗, ratios={ratios}）")
            return
        print("\n你选择了重新框选底部能量豆圆洞...")


def run_shovel_calibration(
    adb: AdbClient,
    profile_name: str,
    scope: str = "endless",
    interactive: bool = True,
) -> None:
    """单独标定战斗界面【铲子】按钮中心点坐标（供场上自动铲旧植物换新植物使用）。"""
    profile = load_device_profile(profile_name, scope=scope, root=PROJECT_ROOT)
    if interactive:
        print("\n================ 【无尽挑战】铲子按钮单独标定 ================")
        print("请将游戏停留在【战斗或布阵画面，能看到铲子按钮】。")
        input("准备好后按回车键截屏...")
    frame = adb.screencap()
    pt = select_point_chinese(
        frame,
        window_title="【无尽铲子标定】点击铲子按钮中心",
        step_hint="请用鼠标左键点击游戏画面上【铲子】图标的中心位置，用于自动铲掉旧植物并改种新植物。",
        allow_skip=True,
    )
    if pt is None:
        print("已取消铲子坐标标定。")
        return
    profile.buttons["shovel"] = pt
    save_path = save_device_profile(profile, scope=scope, root=PROJECT_ROOT)
    print(f"已保存铲子按钮坐标 ({pt.x}, {pt.y}) 至: {save_path}")


def run_right_flag_calibration(
    adb: AdbClient,
    profile_name: str,
    scope: str = "endless",
    interactive: bool = True,
) -> None:
    """单独标定战斗开局右侧【旗子】按钮中心点坐标（全存档/全世界共享，用于进战自动点右侧旗子）。"""
    profile = load_device_profile(profile_name, scope=scope, root=PROJECT_ROOT)
    if interactive:
        print("\n================ 【无尽挑战】开局右侧旗子单独标定 ================")
        print("请将游戏停留在【战斗开局能看到右侧旗子】的画面。")
        input("准备好后按回车键截屏...")
    frame = adb.screencap()
    pt = select_point_chinese(
        frame,
        window_title="【无尽右侧旗子标定】点击右侧旗子中心",
        step_hint="请用鼠标左键点击游戏画面右侧【旗子】按钮的中心位置（一次标定，全部存档与世界共享）。",
        allow_skip=True,
    )
    if pt is None:
        print("已取消右侧旗子坐标标定。")
        return
    profile.buttons["right_flag"] = pt
    save_path = save_device_profile(profile, scope=scope, root=PROJECT_ROOT)
    print(f"已保存右侧旗子按钮坐标 ({pt.x}, {pt.y}) 至: {save_path}")


def run_endless_menu(adb: AdbClient, profile_name: str, scope: str = "endless") -> None:
    """在 Python 中展示无尽模板与进度条校准中文菜单（彻底规避 Windows cmd UTF-8 批处理断行乱码）。"""
    print("\n========================================================")
    print("  【脚本1：无尽挑战专用】界面模板、Boss抽卡、进度条与豆槽校准工具")
    print(f"  当前设备配置: {profile_name}（仅保存至 endless，与主世界完全隔离）")
    print("========================================================")
    print("请选择要执行的无尽校准任务：")
    print("  [1] 截取无尽专用按钮与界面模板图")
    print("  [2] 标定 Boss 关前【免费补给抽卡】槽位（停在抽卡界面时使用，绝不框钻石位）")
    print("  [3] 单独框选顶部【关卡波次进度条】（普通关按进度百分比区间喂豆专用）")
    print("  [4] 单独重框底部【能量豆小圆洞槽】（只框中间圆洞，绝不框右边绿色 + 号）")
    print("  [5] 单独标定战斗界面【铲子】按钮坐标（自动换植物功能专用）")
    choice = input("请输入序号（默认 1）: ").strip() or "1"

    if choice == "2":
        run_buff_slots_calibration(adb, profile_name, scope=scope)
    elif choice == "3":
        run_progress_bar_calibration(adb, profile_name, scope=scope)
    elif choice == "4":
        run_plant_food_calibration(adb, profile_name, scope=scope)
    elif choice == "5":
        run_shovel_calibration(adb, profile_name, scope=scope)
    else:
        run_template_capture(adb, profile_name, scope=scope)


def main() -> None:
    """校准工具命令行入口。"""
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="PVZ2 纯中文设备校准与模板截取工具（无尽/主世界隔离）")
    parser.add_argument("--config", default="config.yaml", help="全局配置文件路径（默认 config.yaml）")
    parser.add_argument("--profile", default="", help="指定 Profile 名称（默认读取配置文件中的 profile_name）")
    parser.add_argument(
        "--scope",
        choices=["endless", "main_world"],
        default="endless",
        help="模式隔离目录: endless(无尽挑战专用) | main_world(主世界刷盆栽专用)",
    )
    parser.add_argument("--serial", default="", help="指定 ADB 设备序列号或 ip:port")
    parser.add_argument(
        "--mode",
        choices=["layout", "template", "buff-slots", "progress-bar", "plant-food", "shovel", "menu"],
        default="layout",
        help="校准模式: layout(网格/卡槽/豆槽/推车) | template(模板) | buff-slots(Boss抽卡) | progress-bar(进度条) | plant-food(底部豆槽) | shovel(铲子坐标) | menu(中文菜单)",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        cfg_path = PROJECT_ROOT / "config.example.yaml"
    cfg = load_app_config(cfg_path)
    adb_cfg = cfg.get("adb", {})
    profile_name = args.profile or str(cfg.get("profile_name", "default_1280x720"))

    adb = AdbClient(
        adb_path=str(adb_cfg.get("adb_path", "adb")),
        serial=args.serial or str(adb_cfg.get("serial", "")),
        mode=str(adb_cfg.get("mode", "auto")),
        auto_connect_targets=list(adb_cfg.get("auto_connect_targets", [])),
        keep_screen_on=False,
    )
    adb.connect_and_select(interactive=True)

    if args.mode == "layout":
        run_layout_calibration(adb, profile_name, scope=args.scope)
    elif args.mode == "template":
        run_template_capture(adb, profile_name, scope=args.scope)
    elif args.mode == "buff-slots":
        run_buff_slots_calibration(adb, profile_name, scope=args.scope)
    elif args.mode == "progress-bar":
        run_progress_bar_calibration(adb, profile_name, scope=args.scope)
    elif args.mode == "plant-food":
        run_plant_food_calibration(adb, profile_name, scope=args.scope)
    elif args.mode == "shovel":
        run_shovel_calibration(adb, profile_name, scope=args.scope)
    elif args.mode == "menu":
        run_endless_menu(adb, profile_name, scope=args.scope)


if __name__ == "__main__":
    main()
