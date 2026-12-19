"""《植物大战僵尸2》极速连种开局工具入口脚本（脚本 3）。

支持双方案实时切换（方案 A：ADB 持久化底层触摸注入 / 方案 B：Win32 原生窗口极速连点），
1 秒内完成指定列 5 棵植物连续种植并立刻点击「开始游戏」，支持全局快捷键（默认 F8）一键触发。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from src.config import get_project_root
from src.fast_plant_gui import FastPlantApp


def parse_args() -> argparse.Namespace:
    """解析命令行参数（支持指定配置文件与设备 Profile）。"""
    parser = argparse.ArgumentParser(description="植物大战僵尸2 极速连种开局工具（双方案）")
    parser.add_argument("--config", default="config.yaml", help="全局配置文件路径（默认 config.yaml）")
    parser.add_argument("--profile", default="", help="指定默认打开的设备 Profile 名称")
    return parser.parse_args()


def main() -> None:
    """启动极速连种开局悬浮控制窗。"""
    args = parse_args()
    root_dir = get_project_root()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = root_dir / cfg_path

    app = FastPlantApp(config_path=cfg_path, initial_profile=args.profile)
    app.run()


if __name__ == "__main__":
    main()
