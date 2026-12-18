"""植物大战僵尸2无尽挑战自动化脚本主入口。

支持：
- 电脑安卓模拟器（MuMu / 雷电等）与安卓真机（USB / Wi-Fi 无线调试）统一 ADB 接入；
- 启动脚本那一刻捕获当前阵容并绑定卡槽与 Boss 喂豆目标格；
- 普通关与 Boss 关全自动轮询、局间自动补阵、Boss 自动免费抽卡与喂豆；
- 异常/熔断/防线危急即时暂停并通过飞书自定义机器人发送纯文本告警。
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# 限制 OpenBLAS/OMP 线程数为 1，大幅降低导入 numpy/opencv 时的虚拟内存占用（防止与模拟器同跑报 OpenBLAS 内存不足）
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from src.adb_client import AdbClient
from src.bot import EndlessBot
from src.config import (
    EndlessWorldConfig,
    LineupSnapshot,
    get_last_lineup_name,
    get_project_root,
    get_world_patches_dir,
    list_saved_lineups,
    load_app_config,
    load_device_profile,
    load_lineup_snapshot,
    load_world_config,
    merge_world_app_config,
    sanitize_lineup_name,
    save_last_lineup_name,
)
from src.feishu import FeishuNotifier
from src.lineup import LineupManager


def setup_logging(log_cfg: Dict[str, Any], root_dir: Path) -> None:
    """初始化控制台与文件双通道日志。"""
    level_name = str(log_cfg.get("level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)
    log_file = root_dir / str(log_cfg.get("file", "logs/pvz2_bot.log"))
    log_file.parent.mkdir(parents=True, exist_ok=True)

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s - %(message)s")
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(fmt)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(fmt)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)


def parse_args() -> argparse.Namespace:
    """解析命令行参数，支持快捷切换设备 Profile、起始关数与阵容捕获策略。"""
    parser = argparse.ArgumentParser(description="植物大战僵尸2 无尽挑战全自动挂机脚本")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径（默认 config.yaml）")
    parser.add_argument("--profile", default="", help="覆盖配置中的 profile_name（区分模拟器与不同真机）")
    parser.add_argument("--serial", default="", help="覆盖 ADB 设备序列号或 ip:port")
    parser.add_argument(
        "--mode",
        choices=["auto", "emulator", "usb", "wifi"],
        default="",
        help="覆盖 ADB 连接模式",
    )
    parser.add_argument("--start-level", type=int, default=0, help="指定当前起始关数（用于辅助判定逢 5 Boss 关）")
    parser.add_argument(
        "--save",
        default="",
        help="指定无尽存档名称（配合 --lineup 可直接命令行加载三层存档×世界配置）",
    )
    parser.add_argument(
        "--lineup",
        default="",
        help="指定无尽世界/阵容名称（如 神秘埃及 / 未来世界；不同世界独立保存阵容，共用按钮模板与坐标）",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="启动无尽挑战可视化控制中心界面（推荐）",
    )
    parser.add_argument(
        "--capture",
        action="store_true",
        help="强制以启动这一刻的当前画面重新捕获基准阵容与 Boss 喂豆目标格",
    )
    parser.add_argument(
        "--use-saved-lineup",
        action="store_true",
        help="直接复用已保存的阵容快照，跳过启动采阵询问",
    )
    parser.add_argument(
        "--test-feishu",
        action="store_true",
        help="仅发送一条纯文本测试消息到飞书 Webhook 并退出",
    )
    return parser.parse_args()


def _format_snapshot_brief(snap: LineupSnapshot) -> str:
    """将阵型快照格式化为单行中文摘要，供多世界选择菜单展示。"""
    lily_desc = ",".join(f"#{s}" for s in snap.power_lily_slots) or "未设"
    boss_cells = [(r + 1, c + 1) for r, c in snap.get_boss_feed_cells()]
    return (
        f"监控:{len(snap.cells)}格 | 空地:{len(snap.get_empty_cells())}格 | "
        f"喂豆:{boss_cells} | 能量花:{lily_desc} | 保存:{snap.captured_at}"
    )


def select_or_create_endless_lineup(
    profile_name: str,
    root_dir: Path,
    args: argparse.Namespace,
) -> Tuple[str, Optional[LineupSnapshot], bool]:
    """交互式选择无尽世界阵容：支持复用上次旧阵、切换其他已保存世界、重采当前阵容或添加新世界阵容。

    返回 (最终选定的世界/阵容名, 已有快照或 None, 是否需要立即重新采阵)。
    """
    # 分支 1：命令行显式指定了 --lineup <世界名>
    if (args.lineup or "").strip():
        chosen_name = sanitize_lineup_name(args.lineup)
        snap = load_lineup_snapshot(profile_name, scope="endless", root=root_dir, lineup_name=chosen_name)
        if args.capture or snap is None:
            if snap is None:
                print(f"\n未找到世界【{chosen_name}】的已有阵容，将以此刻画面新建该世界阵容。")
            return chosen_name, snap, True
        if args.use_saved_lineup:
            return chosen_name, snap, False
        print(f"\n检测到世界【{chosen_name}】已有旧阵（{_format_snapshot_brief(snap)}）。")
        sub = input("按 [回车] 直接复用该旧阵，输入 [r] 以此刻画面重新采阵覆盖: ").strip().lower()
        return chosen_name, snap, (sub == "r")

    # 分支 2：列出当前设备 Profile 下全部已保存的无尽世界阵容（按钮模板与坐标全共用）
    saved_list = list_saved_lineups(profile_name, scope="endless", root=root_dir)
    last_name = get_last_lineup_name(profile_name, scope="endless", root=root_dir)

    if not saved_list:
        print("\n================ 无尽挑战 - 首次添加世界阵容 ================")
        print(f"当前设备: {profile_name}（按钮模板与网格坐标所有无尽世界共用，仅阵型按世界隔离）")
        print("示例世界名：神秘埃及 / 海盗港湾 / 狂野西部 / 功夫世界 / 未来世界 / 黑暗时代 / 冰河世界 / 失落之城 / 摩登世界")
        raw_name = input("请为当前无尽世界起个名字（直接回车默认“默认世界”）: ").strip()
        chosen_name = sanitize_lineup_name(raw_name, default="默认世界")
        return chosen_name, None, True

    default_name, default_snap = saved_list[0]
    if args.use_saved_lineup:
        return default_name, default_snap, False

    if args.capture:
        raw_name = input(f"\n请输入要重新采阵的世界名称（直接回车覆盖【{default_name}】）: ").strip()
        chosen_name = sanitize_lineup_name(raw_name, default=default_name) if raw_name else default_name
        existing = dict(saved_list).get(chosen_name)
        return chosen_name, existing, True

    saved_map = dict(saved_list)
    print("\n================ 无尽挑战 - 世界阵容选择 ================")
    print(f"当前设备: {profile_name}（按钮模板与网格坐标全世界共用，无需重新校准）")
    print("已保存的世界阵容：")
    for idx, (name, snap) in enumerate(saved_list, start=1):
        star = " ★上次使用" if name == last_name else ""
        print(f"  [{idx}] {name}{star}  （{_format_snapshot_brief(snap)}）")
    print("\n请选择操作：")
    print(f"  [直接回车]  复用上次阵容【{default_name}】并直接开挂")
    print(f"  [1 ~ {len(saved_list)}]    换用对应编号的已有世界阵容（选定后可复用或重采）")
    print(f"  [r]        保留【{default_name}】，以此刻画面重新采阵覆盖")
    print("  [n]        添加新世界的阵容（起个新世界名并采阵保存）")
    print("=========================================================")

    while True:
        choice = input("请输入选择（回车/编号/r/n）: ").strip().lower()
        if choice == "":
            return default_name, default_snap, False
        if choice == "r":
            return default_name, default_snap, True
        if choice == "n":
            print("示例世界名：神秘埃及 / 海盗港湾 / 狂野西部 / 功夫世界 / 未来世界 / 黑暗时代 / 冰河世界 / 失落之城 / 摩登世界")
            raw_new = input("请输入新世界/阵容名称（输入 q 返回重选）: ").strip()
            if not raw_new or raw_new.lower() == "q":
                continue
            new_name = sanitize_lineup_name(raw_new)
            if new_name in saved_map:
                confirm = input(f"世界【{new_name}】已存在，输入 [y] 覆盖重采，其他键返回换名: ").strip().lower()
                if confirm != "y":
                    continue
                return new_name, saved_map[new_name], True
            return new_name, None, True
        if choice.isdigit() and 1 <= int(choice) <= len(saved_list):
            sel_name, sel_snap = saved_list[int(choice) - 1]
            sub = input(f"已选择世界【{sel_name}】。按 [回车] 直接复用该旧阵，输入 [r] 以此刻画面重新采阵覆盖: ").strip().lower()
            return sel_name, sel_snap, (sub == "r")
        print("输入无效，请按回车、输入列表编号、输入 r（重采当前）或输入 n（添加新世界）。")


def main() -> None:
    """主流程入口：加载配置 -> 连通飞书/ADB -> 捕获启动阵容 -> 启动状态机轮询。"""
    args = parse_args()
    root_dir = get_project_root()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = root_dir / cfg_path

    # 快捷启动可视化控制中心模式
    if args.gui:
        from src.endless_gui import EndlessControlCenterApp

        app = EndlessControlCenterApp(config_path=cfg_path, initial_profile=args.profile)
        app.run()
        return

    app_cfg = load_app_config(cfg_path)
    setup_logging(app_cfg.get("logging", {}), root_dir)
    logger = logging.getLogger("main")

    # 步骤 1：初始化飞书纯文本通知器，支持单独测试连通性
    feishu_cfg = app_cfg.get("feishu", {})
    notifier = FeishuNotifier(
        webhook_url=str(feishu_cfg.get("webhook_url", "")),
        enabled=bool(feishu_cfg.get("enabled", True)),
        secret=str(feishu_cfg.get("secret", "")),
        keyword_prefix=str(feishu_cfg.get("keyword_prefix", "[PVZ2无尽]")),
        cooldown_sec=int(feishu_cfg.get("cooldown_sec", 60)),
    )
    if args.test_feishu:
        ok = notifier.send_text(
            title="飞书通知连通性测试",
            content="收到此消息说明 PVZ2 无尽脚本的飞书纯文本告警配置正常！",
            force=True,
        )
        print("飞书测试消息发送成功！" if ok else "飞书测试消息发送失败，请检查 webhook_url、签名密钥或关键词设置。")
        return

    # 步骤 2：应用命令行覆盖参数并加载对应设备的校准 Profile
    profile_name = args.profile or str(app_cfg.get("profile_name", "default_1280x720"))
    if args.start_level > 0:
        app_cfg.setdefault("bot", {})["start_level"] = args.start_level

    profile = load_device_profile(profile_name, scope="endless", root=root_dir)

    # 步骤 3：建立 ADB 连接（统一兼容模拟器与 USB/Wi-Fi 安卓真机）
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

        # 步骤 4：若显式指定了 --save，则优先加载三层结构 saves/<存档>/worlds/<世界>/world_config.json
        world_cfg: Optional[EndlessWorldConfig] = None
        patches_dir: Optional[Path] = None
        effective_app_cfg = app_cfg

        if (args.save or "").strip():
            chosen_save = sanitize_lineup_name(args.save, default="默认存档")
            chosen_lineup_name = sanitize_lineup_name(args.lineup, default="神秘埃及")
            world_cfg = load_world_config(profile.name, chosen_save, chosen_lineup_name, root=root_dir)
            if world_cfg is None:
                raise FileNotFoundError(
                    f"未找到存档【{chosen_save}】下的世界【{chosen_lineup_name}】配置，请先在可视化界面中创建。"
                )
            if args.start_level > 0:
                world_cfg.current_level = args.start_level
            effective_app_cfg = merge_world_app_config(app_cfg, world_cfg)
            patches_dir = get_world_patches_dir(profile.name, chosen_save, chosen_lineup_name, root=root_dir)
            saved_snapshot = world_cfg.snapshot
            need_capture = False
            logger.info("已加载三层无尽配置: 存档【%s】/ 世界【%s】（第 %d 关）", chosen_save, chosen_lineup_name, world_cfg.current_level)
        else:
            # 兼容旧版命令行交互选择世界阵容
            chosen_lineup_name, saved_snapshot, need_capture = select_or_create_endless_lineup(
                profile_name=profile.name,
                root_dir=root_dir,
                args=args,
            )

        lineup_manager = LineupManager(
            adb=adb,
            profile=profile,
            lineup_cfg=effective_app_cfg.get("lineup", {}),
            safety_cfg=effective_app_cfg.get("safety", {}),
            snapshot=saved_snapshot,
            root_dir=root_dir,
            lineup_name=chosen_lineup_name,
            patches_dir=patches_dir,
        )

        if need_capture:
            print(
                f"\n即将为世界【{chosen_lineup_name}】捕获基准阵容："
                "请确认游戏停留在【能看清完整 5x9 阵型与左侧卡槽的关卡画面】（建议带上需补种植物与能量花，并留有空草坪格）。"
            )
            input("确认无误后按回车键捕获此刻阵容...")
            lineup_manager.capture_interactive()
        elif world_cfg is None:
            save_last_lineup_name(profile.name, chosen_lineup_name, scope="endless", root=root_dir)
            logger.info("复用已保存的无尽世界阵容: 【%s】", chosen_lineup_name)

        # 步骤 5：启动无尽模式自动轮询状态机
        bot = EndlessBot(
            adb=adb,
            profile=profile,
            lineup_manager=lineup_manager,
            notifier=notifier,
            app_cfg=effective_app_cfg,
            root_dir=root_dir,
            world_cfg=world_cfg,
        )
        bot.run_forever()
    except KeyboardInterrupt:
        logger.info("用户手动终止程序。")
    finally:
        adb.cleanup()


if __name__ == "__main__":
    main()
