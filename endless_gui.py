"""《植物大战僵尸2》无尽挑战可视化控制中心入口脚本。

直接运行即可打开纯中文可视化界面：
- 管理多设备 Profile、多存档（如大号/小号）与每个存档下的多个无尽世界；
- 每个世界仅需一张共享底图，直接在图上指定植物卡槽、喂豆格、空地、能量花与换植物任务；
- 界面化修改全部无尽参数、支持选卡自动换卡与实时一键识别诊断、直接启停挂机。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# 限制 OpenBLAS/OMP 线程数为 1，降低与模拟器同跑时的虚拟内存占用
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from src.config import get_project_root
from src.endless_gui import EndlessControlCenterApp


def parse_args() -> argparse.Namespace:
    """解析启动参数（支持指定全局配置文件与初始设备 Profile）。"""
    parser = argparse.ArgumentParser(description="植物大战僵尸2 无尽挑战可视化控制中心")
    parser.add_argument("--config", default="config.yaml", help="全局配置文件路径（默认 config.yaml）")
    parser.add_argument("--profile", default="", help="指定默认打开的设备 Profile 名称")
    return parser.parse_args()


def main() -> None:
    """启动无尽挑战可视化控制中心主窗口。"""
    args = parse_args()
    root_dir = get_project_root()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = root_dir / cfg_path

    app = EndlessControlCenterApp(config_path=cfg_path, initial_profile=args.profile)
    app.run()


if __name__ == "__main__":
    main()
