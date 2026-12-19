"""主线指定困难关循环刷「本周盆栽」（默认上限 15，支持自定义上限与目标数量）独立主入口（脚本 2）。

复用同一项目的 ADB、设备 Profile 校准、飞书纯文本通知与 10 分钟预期画面看门狗。
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

# 限制 OpenBLAS/OMP 线程数为 1，大幅降低与模拟器同跑时的内存占用，避免 OpenBLAS Memory allocation failed
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from main import setup_logging
from src.adb_client import AdbClient
from src.config import get_project_root, load_app_config, load_device_profile
from src.feishu import FeishuNotifier
from src.zen_farm_bot import (
    ZenFarmBot,
    load_zen_farm_plan,
    prompt_zen_pot_goal,
    run_zen_plan_wizard,
    run_zen_template_wizard,
    save_zen_farm_plan,
)
from tools.calibrate import run_layout_calibration


def parse_args() -> argparse.Namespace:
    """解析脚本 2 命令行参数。"""
    parser = argparse.ArgumentParser(description="PVZ2 主线指定困难关循环刷【本周盆栽】（默认上限 15，可自定义上限与目标）")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径（默认 config.yaml）")
    parser.add_argument("--profile", default="", help="指定设备 Profile 名称（独立存于 profiles/<名称>/main_world/）")
    parser.add_argument("--serial", default="", help="覆盖 ADB 设备序列号或 ip:port")
    parser.add_argument(
        "--mode",
        choices=["auto", "emulator", "usb", "wifi"],
        default="",
        help="覆盖 ADB 连接模式",
    )
    parser.add_argument("--setup-layout", action="store_true", help="校准主世界专用的 5x9 网格、卡槽与能量豆槽")
    parser.add_argument("--setup-plan", action="store_true", help="打开目标关卡点位与 5x9 种植队列编排向导")
    parser.add_argument("--setup-templates", action="store_true", help="打开主世界刷盆栽专用界面模板截取工具")
    parser.add_argument("--pot-max", type=int, default=0, help="直接指定本周盆栽上限（如 15；0 表示读取配置/交互确认）")
    parser.add_argument("--pot-target", type=int, default=0, help="直接指定要求达到多少个盆栽停机（如 12；0 表示读取配置/交互确认）")
    parser.add_argument("--no-prompt-pot", action="store_true", help="跳过启动时的盆栽上限/目标确认，直接按已保存配置运行")
    return parser.parse_args()


def main() -> None:
    """脚本 2 主流程入口：加载配置与 Profile -> 连通 ADB -> 按需编阵/截模板 -> 启动循环刷盆栽。"""
    args = parse_args()
    root_dir = get_project_root()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = root_dir / cfg_path

    app_cfg = load_app_config(cfg_path)
    setup_logging(app_cfg.get("logging", {}), root_dir)
    logger = logging.getLogger("zen_farm")

    profile_name = args.profile or str(app_cfg.get("profile_name", "default_1280x720"))

    adb_cfg = app_cfg.get("adb", {})
    delay_range = adb_cfg.get("action_delay_range", [0.25, 0.45])
    adb = AdbClient(
        adb_path=str(adb_cfg.get("adb_path", "adb")),
        serial=args.serial or str(adb_cfg.get("serial", "")),
        mode=args.mode or str(adb_cfg.get("mode", "auto")),
        auto_connect_targets=list(adb_cfg.get("auto_connect_targets", [])),
        tap_jitter_px=int(adb_cfg.get("tap_jitter_px", 4)),
        action_delay_range=(float(delay_range[0]), float(delay_range[1])),
        keep_screen_on=bool(adb_cfg.get("keep_screen_on", True)),
    )

    try:
        adb.connect_and_select(interactive=True)

        # 模式 0：主世界专用 5x9 网格与卡槽校准（独立存放在 main_world/，绝不与无尽混用）
        if args.setup_layout:
            run_layout_calibration(adb, profile_name, scope="main_world")
            return

        profile = load_device_profile(profile_name, scope="main_world", root=root_dir)

        # 模式 1：截取主世界刷盆栽专用界面模板（独立存放在 main_world/templates/）
        if args.setup_templates:
            run_zen_template_wizard(adb, profile, root_dir)
            return

        # 模式 2：配置目标关卡坐标与 5x9 种植队列
        if args.setup_plan:
            run_zen_plan_wizard(adb, profile, root_dir)
            return

        # 模式 3：正式启动循环刷盆栽（支持启动时自由填写本周盆栽上限与要求达成的目标数，并自动保存记住）
        zen_cfg = app_cfg.get("zen_farm", {})
        cfg_pot_max = max(1, int(zen_cfg.get("pot_max_limit", 15) or 15))
        cfg_pot_tgt = int(zen_cfg.get("pot_target_count", 0) or 0)
        plan = load_zen_farm_plan(
            profile.name,
            root_dir,
            default_max_limit=cfg_pot_max,
            default_target_count=cfg_pot_tgt,
        )
        just_created_plan = False
        if plan is None:
            print("\n未检测到已保存的主线刷盆栽方案，先进入向导配置目标关卡与阵容...")
            plan = run_zen_plan_wizard(adb, profile, root_dir)
            just_created_plan = True

        # 解析最终生效的盆栽上限与目标达成数：命令行参数优先 -> 否则启动交互确认（直接回车沿用上次配置）
        old_max, old_tgt = plan.pot_max_limit, plan.pot_target_count
        if args.pot_max > 0 or args.pot_target > 0:
            if args.pot_max > 0:
                plan.pot_max_limit = max(1, int(args.pot_max))
            if args.pot_target > 0:
                plan.pot_target_count = max(1, min(plan.pot_max_limit, int(args.pot_target)))
            else:
                plan.pot_target_count = min(plan.pot_max_limit, plan.pot_target_count)
        elif (not just_created_plan) and (not args.no_prompt_pot):
            plan.pot_max_limit, plan.pot_target_count = prompt_zen_pot_goal(
                default_max=plan.pot_max_limit,
                default_target=plan.pot_target_count,
            )

        if (plan.pot_max_limit != old_max) or (plan.pot_target_count != old_tgt):
            save_zen_farm_plan(plan, root_dir)

        feishu_cfg = app_cfg.get("feishu", {})
        notifier = FeishuNotifier(
            webhook_url=str(feishu_cfg.get("webhook_url", "")),
            enabled=bool(feishu_cfg.get("enabled", True)),
            secret=str(feishu_cfg.get("secret", "")),
            keyword_prefix=str(feishu_cfg.get("keyword_prefix", "[PVZ2无尽]")),
            cooldown_sec=int(feishu_cfg.get("cooldown_sec", 60)),
        )

        bot = ZenFarmBot(
            adb=adb,
            profile=profile,
            plan=plan,
            notifier=notifier,
            app_cfg=app_cfg,
            root_dir=root_dir,
        )
        bot.run_forever()
    except KeyboardInterrupt:
        logger.info("用户手动退出主线刷盆栽脚本。")
    finally:
        adb.cleanup()


if __name__ == "__main__":
    main()
