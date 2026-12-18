"""纯中文可视化交互界面工具模块（基于 Python 内置 tkinter，零额外依赖）。

替代 OpenCV 英文弹窗，为每一步校准、模板截取、预览校验与 5x9 编阵提供：
1. 醒目的中文步骤标题与详细操作引导；
2. 鼠标框选/点选实时预览与防误触校验（未画框点确认弹窗提醒，不崩溃）；
3. 直观中文按钮（确认/重选/跳过/撤销/保存），同时兼容快捷键。
"""

from __future__ import annotations

import base64
import tkinter as tk
from tkinter import messagebox
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from src.config import DeviceProfile, Point, Rect


def _bgr_to_tk_photo(
    frame: np.ndarray,
    max_width: int = 1120,
    max_height: int = 630,
    master: Optional[tk.Misc] = None,
) -> Tuple[tk.PhotoImage, float, int, int]:
    """将 OpenCV BGR 图像等比缩放到合适屏幕尺寸并转为 tkinter PhotoImage（兼容主窗口与 Toplevel 子弹窗）。"""
    h, w = frame.shape[:2]
    scale = min(1.0, max_width / float(max(1, w)), max_height / float(max(1, h)))
    disp_w = max(1, int(round(w * scale)))
    disp_h = max(1, int(round(h * scale)))
    disp = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame
    ok, png_buf = cv2.imencode(".png", disp)
    if not ok:
        raise RuntimeError("图像 PNG 编码失败，无法显示中文交互窗口。")
    b64 = base64.b64encode(png_buf.tobytes()).decode("ascii")
    photo = tk.PhotoImage(data=b64, master=master)
    return photo, scale, disp_w, disp_h


def _make_modal_window() -> Tuple[tk.Misc, bool]:
    """智能创建独立 Tk 根窗口或依附当前主界面的 Toplevel 模态子窗口，返回 (窗口对象, 是否独立mainloop)。"""
    default_root = getattr(tk, "_default_root", None)
    if default_root is not None:
        try:
            if default_root.winfo_exists():
                win = tk.Toplevel(default_root)
                win.transient(default_root)
                return win, False
        except tk.TclError:
            pass
    return tk.Tk(), True


def _run_modal_window(win: tk.Misc, is_standalone: bool) -> None:
    """运行窗口事件循环：独立模式进入 mainloop，子弹窗模式抓取焦点并 wait_window。"""
    if is_standalone:
        win.mainloop()
    else:
        try:
            win.grab_set()
        except tk.TclError:
            pass
        win.wait_window()


def _create_base_window(title: str, banner_text: str) -> Tuple[tk.Misc, tk.Label, bool]:
    """创建统一风格的中文顶部引导弹窗骨架，自动兼容独立运行与主 GUI 模态子窗口。"""
    root, is_standalone = _make_modal_window()
    root.title(title)
    root.configure(bg="#1E242B")
    root.resizable(False, False)

    # 顶部醒目中文步骤说明横幅
    banner = tk.Label(
        root,
        text=banner_text,
        bg="#155FA0",
        fg="#FFFFFF",
        font=("Microsoft YaHei UI", 11, "bold"),
        justify="left",
        anchor="w",
        padx=14,
        pady=10,
        wraplength=1080,
    )
    banner.pack(fill="x")
    root.lift()
    root.attributes("-topmost", True)
    root.after(200, lambda: root.attributes("-topmost", False))
    return root, banner, is_standalone


def select_roi_chinese(
    frame: np.ndarray,
    window_title: str,
    step_hint: str,
    allow_skip: bool = True,
) -> Optional[Rect]:
    """弹出纯中文框选窗口，让用户鼠标拖拽画出矩形区域，返回原图坐标系 Rect。"""
    root, _, is_standalone = _create_base_window(window_title, step_hint)
    photo, scale, disp_w, disp_h = _bgr_to_tk_photo(frame, master=root)

    canvas = tk.Canvas(root, width=disp_w, height=disp_h, cursor="crosshair", highlightthickness=0)
    canvas.pack(padx=10, pady=8)
    canvas.create_image(0, 0, anchor="nw", image=photo)
    canvas._photo = photo  # type: ignore[attr-defined]

    state: Dict[str, object] = {
        "start": None,
        "end": None,
        "rect_id": None,
        "text_id": None,
        "result": None,
        "cancelled": False,
    }

    lbl_info = tk.Label(
        root,
        text="当前未画框：请按住鼠标左键在画面上拖拽框选目标区域",
        bg="#1E242B",
        fg="#FFD54F",
        font=("Microsoft YaHei UI", 10),
    )
    lbl_info.pack(pady=(0, 6))

    def _clear_box() -> None:
        if state["rect_id"] is not None:
            canvas.delete(state["rect_id"])
            state["rect_id"] = None
        if state["text_id"] is not None:
            canvas.delete(state["text_id"])
            state["text_id"] = None
        state["start"] = None
        state["end"] = None
        lbl_info.config(text="已清空选框，请重新按住鼠标左键拖拽框选")

    def on_down(event: tk.Event) -> None:
        _clear_box()
        x = max(0, min(disp_w, int(event.x)))
        y = max(0, min(disp_h, int(event.y)))
        state["start"] = (x, y)
        state["end"] = (x, y)
        state["rect_id"] = canvas.create_rectangle(x, y, x, y, outline="#00E5FF", width=3)

    def on_move(event: tk.Event) -> None:
        if state["start"] is None or state["rect_id"] is None:
            return
        x1, y1 = state["start"]  # type: ignore[misc]
        x2 = max(0, min(disp_w, int(event.x)))
        y2 = max(0, min(disp_h, int(event.y)))
        state["end"] = (x2, y2)
        canvas.coords(state["rect_id"], x1, y1, x2, y2)
        rw = int(round(abs(x2 - x1) / scale))
        rh = int(round(abs(y2 - y1) / scale))
        lbl_info.config(text=f"已框选区域尺寸：{rw} × {rh} 像素（确认无误点【确认所选区域】或按回车）")

    def on_confirm(_event: object = None) -> None:
        if state["start"] is None or state["end"] is None:
            messagebox.showinfo("请先画框", "请先按住鼠标左键在游戏画面上拖出一个方框！", parent=root)
            return
        x1, y1 = state["start"]  # type: ignore[misc]
        x2, y2 = state["end"]  # type: ignore[misc]
        if abs(x2 - x1) < 5 or abs(y2 - y1) < 5:
            messagebox.showinfo("选框过小", "框选区域太小了，请重新按住鼠标左键拖拽一个清晰的方框。", parent=root)
            return
        state["result"] = Rect(
            x1=int(round(min(x1, x2) / scale)),
            y1=int(round(min(y1, y2) / scale)),
            x2=int(round(max(x1, x2) / scale)),
            y2=int(round(max(y1, y2) / scale)),
        )
        root.destroy()

    def on_skip(_event: object = None) -> None:
        state["result"] = None
        state["cancelled"] = True
        root.destroy()

    canvas.bind("<ButtonPress-1>", on_down)
    canvas.bind("<B1-Motion>", on_move)

    btn_bar = tk.Frame(root, bg="#1E242B")
    btn_bar.pack(pady=(0, 12))
    tk.Button(
        btn_bar,
        text="确认所选区域 (回车)",
        command=on_confirm,
        bg="#1976D2",
        fg="#FFFFFF",
        font=("Microsoft YaHei UI", 10, "bold"),
        padx=18,
        pady=6,
    ).pack(side="left", padx=8)
    tk.Button(
        btn_bar,
        text="重新画框",
        command=_clear_box,
        bg="#455A64",
        fg="#FFFFFF",
        font=("Microsoft YaHei UI", 10),
        padx=14,
        pady=6,
    ).pack(side="left", padx=8)
    if allow_skip:
        tk.Button(
            btn_bar,
            text="跳过这一步 (Esc)",
            command=on_skip,
            bg="#616161",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 10),
            padx=14,
            pady=6,
        ).pack(side="left", padx=8)

    root.bind("<Return>", on_confirm)
    root.bind("<space>", on_confirm)
    if allow_skip:
        root.bind("<Escape>", on_skip)
    root.protocol("WM_DELETE_WINDOW", on_skip)
    _run_modal_window(root, is_standalone)
    return state["result"]  # type: ignore[return-value]


def select_point_chinese(
    frame: np.ndarray,
    window_title: str,
    step_hint: str,
    allow_skip: bool = True,
) -> Optional[Point]:
    """弹出纯中文单点标定窗口，让用户鼠标左键点击目标按钮中心，返回原图坐标系 Point。"""
    root, _, is_standalone = _create_base_window(window_title, step_hint)
    photo, scale, disp_w, disp_h = _bgr_to_tk_photo(frame, master=root)

    canvas = tk.Canvas(root, width=disp_w, height=disp_h, cursor="crosshair", highlightthickness=0)
    canvas.pack(padx=10, pady=8)
    canvas.create_image(0, 0, anchor="nw", image=photo)
    canvas._photo = photo  # type: ignore[attr-defined]

    state: Dict[str, object] = {"pt": None, "markers": [], "result": None}
    lbl_info = tk.Label(
        root,
        text="当前未选点：请在画面上点击目标按钮中心位置",
        bg="#1E242B",
        fg="#FFD54F",
        font=("Microsoft YaHei UI", 10),
    )
    lbl_info.pack(pady=(0, 6))

    def on_click(event: tk.Event) -> None:
        for mid in state["markers"]:  # type: ignore[attr-defined]
            canvas.delete(mid)
        x = max(0, min(disp_w, int(event.x)))
        y = max(0, min(disp_h, int(event.y)))
        state["pt"] = (x, y)
        m1 = canvas.create_oval(x - 9, y - 9, x + 9, y + 9, outline="#00FF66", width=3)
        m2 = canvas.create_line(x - 16, y, x + 16, y, fill="#00FF66", width=2)
        m3 = canvas.create_line(x, y - 16, x, y + 16, fill="#00FF66", width=2)
        state["markers"] = [m1, m2, m3]
        ox, oy = int(round(x / scale)), int(round(y / scale))
        lbl_info.config(text=f"已选中坐标：({ox}, {oy})（确认无误点【确认所选点位】或按回车）")

    def on_confirm(_event: object = None) -> None:
        if state["pt"] is None:
            messagebox.showinfo("请先点选", "请先用鼠标左键在画面上点击目标位置！", parent=root)
            return
        x, y = state["pt"]  # type: ignore[misc]
        state["result"] = Point(x=int(round(x / scale)), y=int(round(y / scale)))
        root.destroy()

    def on_skip(_event: object = None) -> None:
        state["result"] = None
        root.destroy()

    canvas.bind("<ButtonPress-1>", on_click)

    btn_bar = tk.Frame(root, bg="#1E242B")
    btn_bar.pack(pady=(0, 12))
    tk.Button(
        btn_bar,
        text="确认所选点位 (回车)",
        command=on_confirm,
        bg="#1976D2",
        fg="#FFFFFF",
        font=("Microsoft YaHei UI", 10, "bold"),
        padx=18,
        pady=6,
    ).pack(side="left", padx=8)
    if allow_skip:
        tk.Button(
            btn_bar,
            text="跳过这一步 (Esc)",
            command=on_skip,
            bg="#616161",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 10),
            padx=14,
            pady=6,
        ).pack(side="left", padx=8)

    root.bind("<Return>", on_confirm)
    root.bind("<space>", on_confirm)
    if allow_skip:
        root.bind("<Escape>", on_skip)
    root.protocol("WM_DELETE_WINDOW", on_skip)
    _run_modal_window(root, is_standalone)
    return state["result"]  # type: ignore[return-value]


def ask_seed_bar_options_chinese(default_count: int = 8, default_orient: str = "vertical") -> Tuple[int, str]:
    """弹出纯中文选项对话框，设置卡槽总数和排列方向（避免来回切换黑框）。"""
    root, is_standalone = _make_modal_window()
    root.title("设置植物卡槽数量与方向")
    root.configure(bg="#F5F7FA")
    root.resizable(False, False)
    root.geometry("420x215")
    root.lift()
    root.attributes("-topmost", True)
    root.after(200, lambda: root.attributes("-topmost", False))

    tk.Label(
        root,
        text="请确认你刚才框选的植物卡槽参数：",
        bg="#F5F7FA",
        font=("Microsoft YaHei UI", 11, "bold"),
    ).pack(pady=(16, 10))

    frm_cnt = tk.Frame(root, bg="#F5F7FA")
    frm_cnt.pack(pady=4)
    tk.Label(frm_cnt, text="卡槽总格数（常见为 7 或 8）：", bg="#F5F7FA", font=("Microsoft YaHei UI", 10)).pack(side="left")
    var_cnt = tk.StringVar(value=str(default_count))
    tk.Spinbox(frm_cnt, from_=1, to=12, width=5, textvariable=var_cnt, font=("Microsoft YaHei UI", 10)).pack(side="left", padx=6)

    frm_ori = tk.Frame(root, bg="#F5F7FA")
    frm_ori.pack(pady=8)
    tk.Label(frm_ori, text="卡槽排列方向：", bg="#F5F7FA", font=("Microsoft YaHei UI", 10)).pack(side="left")
    var_ori = tk.StringVar(value=default_orient)
    tk.Radiobutton(
        frm_ori, text="左侧竖排 (推荐)", variable=var_ori, value="vertical", bg="#F5F7FA", font=("Microsoft YaHei UI", 10)
    ).pack(side="left", padx=4)
    tk.Radiobutton(
        frm_ori, text="顶部横排", variable=var_ori, value="horizontal", bg="#F5F7FA", font=("Microsoft YaHei UI", 10)
    ).pack(side="left", padx=4)

    result = {"count": default_count, "orient": default_orient}

    def on_ok() -> None:
        raw = var_cnt.get().strip()
        result["count"] = max(1, int(raw)) if raw.isdigit() else default_count
        result["orient"] = var_ori.get()
        root.destroy()

    tk.Button(
        root,
        text="确定并继续下一步",
        command=on_ok,
        bg="#1976D2",
        fg="#FFFFFF",
        font=("Microsoft YaHei UI", 10, "bold"),
        padx=20,
        pady=6,
    ).pack(pady=(14, 10))

    root.protocol("WM_DELETE_WINDOW", on_ok)
    _run_modal_window(root, is_standalone)
    return int(result["count"]), str(result["orient"])


def ask_number_chinese(title: str, prompt: str, default_value: int = 5, min_val: int = 1, max_val: int = 10) -> int:
    """弹出纯中文整数选择对话框（如设置底部能量豆槽格数）。"""
    root, is_standalone = _make_modal_window()
    root.title(title)
    root.configure(bg="#F5F7FA")
    root.resizable(False, False)
    root.geometry("380x165")
    root.lift()
    root.attributes("-topmost", True)
    root.after(200, lambda: root.attributes("-topmost", False))

    tk.Label(root, text=prompt, bg="#F5F7FA", font=("Microsoft YaHei UI", 10, "bold")).pack(pady=(18, 10))
    var_num = tk.StringVar(value=str(default_value))
    tk.Spinbox(root, from_=min_val, to=max_val, width=6, textvariable=var_num, font=("Microsoft YaHei UI", 11)).pack(pady=4)

    res = {"val": default_value}

    def on_ok() -> None:
        raw = var_num.get().strip()
        res["val"] = max(min_val, min(max_val, int(raw))) if raw.isdigit() else default_value
        root.destroy()

    tk.Button(
        root,
        text="确定",
        command=on_ok,
        bg="#1976D2",
        fg="#FFFFFF",
        font=("Microsoft YaHei UI", 10, "bold"),
        padx=24,
        pady=5,
    ).pack(pady=(12, 8))
    root.protocol("WM_DELETE_WINDOW", on_ok)
    _run_modal_window(root, is_standalone)
    return int(res["val"])


def confirm_preview_chinese(frame: np.ndarray, window_title: str, hint_text: str) -> bool:
    """展示带网格校验线的中文预览图，返回 True 表示用户确认对齐保存，False 表示重新校准。"""
    root, _, is_standalone = _create_base_window(window_title, hint_text)
    photo, _, disp_w, disp_h = _bgr_to_tk_photo(frame, master=root)

    canvas = tk.Canvas(root, width=disp_w, height=disp_h, highlightthickness=0)
    canvas.pack(padx=10, pady=8)
    canvas.create_image(0, 0, anchor="nw", image=photo)
    canvas._photo = photo  # type: ignore[attr-defined]

    confirmed = {"ok": True}

    def on_save() -> None:
        confirmed["ok"] = True
        root.destroy()

    def on_redo() -> None:
        confirmed["ok"] = False
        root.destroy()

    btn_bar = tk.Frame(root, bg="#1E242B")
    btn_bar.pack(pady=(0, 12))
    tk.Button(
        btn_bar,
        text="对齐没问题，保存配置",
        command=on_save,
        bg="#2E7D32",
        fg="#FFFFFF",
        font=("Microsoft YaHei UI", 10, "bold"),
        padx=20,
        pady=6,
    ).pack(side="left", padx=10)
    tk.Button(
        btn_bar,
        text="没对齐，重新框选",
        command=on_redo,
        bg="#D84315",
        fg="#FFFFFF",
        font=("Microsoft YaHei UI", 10, "bold"),
        padx=18,
        pady=6,
    ).pack(side="left", padx=10)

    root.protocol("WM_DELETE_WINDOW", on_save)
    _run_modal_window(root, is_standalone)
    return bool(confirmed["ok"])


def edit_endless_lineup_chinese(
    base_frame: np.ndarray,
    profile: DeviceProfile,
    cluster_of: Dict[Tuple[int, int], int],
    cluster_members: Dict[int, List[Tuple[int, int]]],
    cluster_colors: List[Tuple[int, int, int]],
    initial_power_lily_slots: Optional[List[int]] = None,
    lineup_name: str = "默认世界",
) -> Tuple[Dict[Tuple[int, int], List[int]], Set[Tuple[int, int]], Set[Tuple[int, int]], List[int]]:
    """无尽挑战专用纯中文启动采阵绑定窗口，支持绑定植物卡槽、空草坪、Boss 喂豆格与能量花卡槽。"""
    world_tag = f"【{lineup_name}】" if lineup_name else ""
    hint = (
        f"【无尽启动采阵 {world_tag}】1) 点草坪格子再点【绑卡槽 #1~#8】（或按 1~8）绑定植物（瓷砖不会被吃，只绑上层植物即可）；2) 空草坪点【标为空草坪(0)】；\n"
        "3) 喂豆目标点【Boss喂豆 [豆]】；4) 直接点左侧【能量花卡槽图片】或下方【花#1~#8】标记能量花卡槽；完成后点绿色【保存阵容并开始挂机】。"
    )
    root, _, is_standalone = _create_base_window(f"无尽挑战{world_tag} - 启动时刻阵容绑定（纯中文向导）", hint)
    photo, scale, disp_w, disp_h = _bgr_to_tk_photo(base_frame, max_width=1100, max_height=515, master=root)

    canvas = tk.Canvas(root, width=disp_w, height=disp_h, cursor="hand2", highlightthickness=0)
    canvas.pack(padx=10, pady=5)
    canvas._photo = photo  # type: ignore[attr-defined]

    coords = [(r, c) for r in range(5) for c in range(9)]
    slot_bindings: Dict[Tuple[int, int], List[int]] = {pos: [] for pos in coords}
    empty_cells: Set[Tuple[int, int]] = set()
    boss_targets: Set[Tuple[int, int]] = set()
    # 标记为能量花（支持能量花 + 模仿者多选）的卡槽集合（1~N）
    power_lily_slots: Set[int] = {
        int(s)
        for s in (initial_power_lily_slots or [])
        if 1 <= int(s) <= profile.seed_slot_count
    }
    lily_buttons: Dict[int, tk.Button] = {}
    state: Dict[str, object] = {
        "sel": (0, 0),
        "group_mode": True,
        "append_mode": False,
        "saved": False,
    }

    lbl_status = tk.Label(root, text="", bg="#1E242B", fg="#FFD54F", font=("Microsoft YaHei UI", 10))
    lbl_status.pack(pady=(0, 3))

    def _rgb_hex(bgr: Tuple[int, int, int]) -> str:
        return f"#{bgr[2]:02x}{bgr[1]:02x}{bgr[0]:02x}"

    def _refresh_lily_buttons() -> None:
        """同步刷新能量花卡槽按钮的高亮状态。"""
        for s_idx, btn in lily_buttons.items():
            active = s_idx in power_lily_slots
            btn.config(
                bg="#2E7D32" if active else "#37474F",
                text=f"花#{s_idx}✓" if active else f"花#{s_idx}",
            )

    def redraw() -> None:
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=photo)
        sel: Tuple[int, int] = state["sel"]  # type: ignore[assignment]
        g_mode = bool(state["group_mode"])
        active_targets = cluster_members[cluster_of[sel]] if g_mode else [sel]

        # 绘制左侧/顶部卡槽编号，并对标记为能量花的卡槽做绿色高亮提示
        for s_idx in range(1, profile.seed_slot_count + 1):
            sr = profile.get_seed_slot_rect(s_idx)
            is_lily = s_idx in power_lily_slots
            canvas.create_rectangle(
                sr.x1 * scale,
                sr.y1 * scale,
                sr.x2 * scale,
                sr.y2 * scale,
                outline="#00FF66" if is_lily else "#FFD600",
                width=3 if is_lily else 2,
            )
            slot_label = f"#{s_idx}[花]" if is_lily else f"#{s_idx}"
            canvas.create_text(
                sr.x1 * scale + (26 if is_lily else 14),
                sr.y1 * scale + 14,
                text=slot_label,
                fill="#00FF66" if is_lily else "#FFFF00",
                font=("Microsoft YaHei UI", 9 if is_lily else 10, "bold"),
            )

        # 绘制 5x9 网格与绑定状态
        for pos in coords:
            r, c = pos
            rect = profile.get_cell_rect(r, c)
            x1, y1, x2, y2 = rect.x1 * scale, rect.y1 * scale, rect.x2 * scale, rect.y2 * scale
            color = "#FFFF00" if pos == sel else _rgb_hex(cluster_colors[cluster_of[pos]])
            thick = 4 if pos == sel else (3 if pos in active_targets else 1)
            canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=thick)

            if pos in empty_cells:
                label, lcolor = "空地", "#CFD8DC"
            elif slot_bindings[pos]:
                label = "+".join(str(s) for s in slot_bindings[pos])
                lcolor = "#00FF66"
            else:
                label = f"组{cluster_of[pos] + 1}"
                lcolor = color

            if pos in boss_targets:
                label = f"{label}[豆]"
                lcolor = "#FFD740"

            canvas.create_text(
                (x1 + x2) / 2, y2 - 12, text=label, fill="#000000", font=("Microsoft YaHei UI", 9, "bold")
            )
            canvas.create_text(
                (x1 + x2) / 2 - 1, y2 - 13, text=label, fill=lcolor, font=("Microsoft YaHei UI", 9, "bold")
            )

        bound_cnt = sum(1 for p in coords if slot_bindings[p])
        unbound_cnt = sum(1 for p in coords if (not slot_bindings[p]) and (p not in empty_cells))
        lily_str = ",".join(f"#{s}" for s in sorted(power_lily_slots)) if power_lily_slots else "未设置"
        lbl_status.config(
            text=(
                f"选中：{sel[0]+1}行{sel[1]+1}列  |  模式：{'整组' if g_mode else '单格'}  |  "
                f"已绑：{bound_cnt}  |  空地：{len(empty_cells)}  |  未绑：{unbound_cnt}  |  "
                f"喂豆：{len(boss_targets)}  |  能量花：{lily_str}"
            )
        )
        _refresh_lily_buttons()

    def _targets() -> List[Tuple[int, int]]:
        sel: Tuple[int, int] = state["sel"]  # type: ignore[assignment]
        return cluster_members[cluster_of[sel]] if bool(state["group_mode"]) else [sel]

    def bind_slot(slot_num: int) -> None:
        if slot_num < 1 or slot_num > profile.seed_slot_count:
            return
        for p in _targets():
            empty_cells.discard(p)
            if bool(state["append_mode"]):
                if slot_num not in slot_bindings[p]:
                    slot_bindings[p].append(slot_num)
            else:
                slot_bindings[p] = [slot_num]
        redraw()

    def toggle_power_lily_slot(slot_num: int) -> None:
        """切换指定卡槽是否为能量花卡槽（支持多选，如同时带能量花和模仿者）。"""
        if slot_num < 1 or slot_num > profile.seed_slot_count:
            return
        if slot_num in power_lily_slots:
            power_lily_slots.remove(slot_num)
        else:
            power_lily_slots.add(slot_num)
        redraw()

    def mark_empty() -> None:
        for p in _targets():
            slot_bindings[p] = []
            empty_cells.add(p)
        redraw()

    def toggle_boss_bean() -> None:
        sel: Tuple[int, int] = state["sel"]  # type: ignore[assignment]
        if sel in boss_targets:
            boss_targets.remove(sel)
        else:
            boss_targets.add(sel)
        redraw()

    def toggle_group() -> None:
        state["group_mode"] = not bool(state["group_mode"])
        btn_group.config(text=f"模式：{'整组批量' if state['group_mode'] else '单格精修'} (G)")
        redraw()

    def toggle_append() -> None:
        state["append_mode"] = not bool(state["append_mode"])
        btn_layer.config(text=f"叠种：{'追加多层(+)' if state['append_mode'] else '覆盖单卡'} (A)")
        redraw()

    def on_canvas_click(event: tk.Event) -> None:
        ox, oy = event.x / scale, event.y / scale
        # 优先判断是否点击了卡槽区域：直接点卡槽图片即可快捷标记/取消能量花卡槽
        for s_idx in range(1, profile.seed_slot_count + 1):
            sr = profile.get_seed_slot_rect(s_idx)
            if sr.x1 <= ox <= sr.x2 and sr.y1 <= oy <= sr.y2:
                toggle_power_lily_slot(s_idx)
                return

        lr = profile.lawn_rect
        if lr.x1 <= ox <= lr.x2 and lr.y1 <= oy <= lr.y2:
            col = min(8, max(0, int((ox - lr.x1) / (lr.width / 9.0))))
            row = min(4, max(0, int((oy - lr.y1) / (lr.height / 5.0))))
            state["sel"] = (row, col)
            redraw()

    def on_save(_event: object = None) -> None:
        # 检查是否还有既没绑卡槽也没标空地的格子（防止深浅棋盘格被分成不同组导致漏绑前排）
        unbound_cells = [p for p in coords if (not slot_bindings[p]) and (p not in empty_cells)]
        if unbound_cells:
            sample = "、".join(f"{r + 1}行{c + 1}列" for r, c in unbound_cells[:8])
            more = f" 等共 {len(unbound_cells)} 格" if len(unbound_cells) > 8 else f"（共 {len(unbound_cells)} 格）"
            proceed_unbound = messagebox.askyesno(
                "提示：还有未绑定格子",
                f"检测到还有格子既未绑定卡槽、也未标为空草坪：{sample}{more}。\n"
                "注意：未绑定卡槽的格子在被吃空后【不会自动补种】！（同类植物若跨浅/深草坪格可能被自动分成 2 组，请检查是否漏绑）。\n\n"
                "选【否】返回继续绑定，选【是】确认这些格子不需要补种并直接保存。",
                parent=root,
            )
            if not proceed_unbound:
                return

        # 若用户设置了能量花卡槽却未标注任何空地，温和提醒一下以提升空地检测与种花准确度
        if power_lily_slots and not empty_cells:
            proceed = messagebox.askyesno(
                "提示：尚未标记空草坪",
                "你已标记能量花卡槽，但还没有使用【标为空草坪 (0)】标出空地。\n"
                "建议至少点选空草坪并按 0 标记（用于精准识别被吃空的格子以及挑选安全空地种能量花）。\n\n"
                "选【否】返回继续标记空地，选【是】仍直接保存（脚本会自动从未绑定格子中挑空位）。",
                parent=root,
            )
            if not proceed:
                return
        state["saved"] = True
        root.destroy()

    def on_cancel(_event: object = None) -> None:
        state["saved"] = False
        root.destroy()

    canvas.bind("<ButtonPress-1>", on_canvas_click)

    # 第一排按钮：卡槽 1 ~ N 快捷绑定（绑给选中的草坪格）
    row1 = tk.Frame(root, bg="#1E242B")
    row1.pack(pady=2)
    tk.Label(row1, text="绑定植物卡槽：", bg="#1E242B", fg="#FFFFFF", font=("Microsoft YaHei UI", 9)).pack(side="left", padx=4)
    for s_idx in range(1, profile.seed_slot_count + 1):
        tk.Button(
            row1,
            text=f"卡槽 #{s_idx}",
            command=lambda idx=s_idx: bind_slot(idx),
            bg="#0277BD",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=8,
            pady=3,
        ).pack(side="left", padx=2)
    tk.Button(
        row1,
        text="标为空草坪 (0)",
        command=mark_empty,
        bg="#546E7A",
        fg="#FFFFFF",
        font=("Microsoft YaHei UI", 9),
        padx=10,
        pady=3,
    ).pack(side="left", padx=6)

    # 第二排按钮：标记能量花卡槽（用于自动存豆与 Boss 应急补豆）
    row_lily = tk.Frame(root, bg="#1E242B")
    row_lily.pack(pady=2)
    tk.Label(
        row_lily,
        text="能量花卡槽(点选或点图上卡槽)：",
        bg="#1E242B",
        fg="#A5D6A7",
        font=("Microsoft YaHei UI", 9, "bold"),
    ).pack(side="left", padx=4)
    for s_idx in range(1, profile.seed_slot_count + 1):
        btn = tk.Button(
            row_lily,
            text=f"花#{s_idx}",
            command=lambda idx=s_idx: toggle_power_lily_slot(idx),
            bg="#37474F",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=8,
            pady=2,
        )
        btn.pack(side="left", padx=2)
        lily_buttons[s_idx] = btn

    # 第三排按钮：模式切换、Boss 喂豆与保存
    row2 = tk.Frame(root, bg="#1E242B")
    row2.pack(pady=(3, 8))
    btn_group = tk.Button(
        row2, text="模式：整组批量 (G)", command=toggle_group, bg="#37474F", fg="#FFFFFF", font=("Microsoft YaHei UI", 9), padx=10, pady=4
    )
    btn_group.pack(side="left", padx=5)
    btn_layer = tk.Button(
        row2, text="叠种：覆盖单卡 (A)", command=toggle_append, bg="#37474F", fg="#FFFFFF", font=("Microsoft YaHei UI", 9), padx=10, pady=4
    )
    btn_layer.pack(side="left", padx=5)
    tk.Button(
        row2,
        text="标记/取消 Boss喂豆格 [豆] (B)",
        command=toggle_boss_bean,
        bg="#F57C00",
        fg="#FFFFFF",
        font=("Microsoft YaHei UI", 9, "bold"),
        padx=12,
        pady=4,
    ).pack(side="left", padx=5)
    tk.Button(
        row2,
        text="保存阵容并开始挂机 (回车/S)",
        command=on_save,
        bg="#2E7D32",
        fg="#FFFFFF",
        font=("Microsoft YaHei UI", 10, "bold"),
        padx=16,
        pady=4,
    ).pack(side="left", padx=8)
    tk.Button(
        row2,
        text="取消",
        command=on_cancel,
        bg="#616161",
        fg="#FFFFFF",
        font=("Microsoft YaHei UI", 9),
        padx=12,
        pady=4,
    ).pack(side="left", padx=4)

    def on_key(event: tk.Event) -> None:
        ch = (event.char or "").lower()
        if ch in "123456789":
            bind_slot(int(ch))
        elif ch == "0":
            mark_empty()
        elif ch == "g":
            toggle_group()
        elif ch == "a":
            toggle_append()
        elif ch == "b":
            toggle_boss_bean()
        elif ch == "s":
            on_save()

    root.bind("<Key>", on_key)
    root.bind("<Return>", on_save)
    root.bind("<Escape>", on_cancel)
    root.protocol("WM_DELETE_WINDOW", on_cancel)
    redraw()
    _run_modal_window(root, is_standalone)

    if not state["saved"]:
        raise KeyboardInterrupt("用户取消了无尽阵容绑定")
    return slot_bindings, empty_cells, boss_targets, sorted(power_lily_slots)


def edit_zen_planting_plan_chinese(
    base_frame: np.ndarray,
    profile: DeviceProfile,
    initial_steps: List[Tuple[int, int, int, bool]],
    initial_feed_cells: List[Tuple[int, int]],
) -> Optional[Tuple[List[Tuple[int, int, int, bool]], List[Tuple[int, int]]]]:
    """主世界刷盆栽专用纯中文 5x9 有序种植阵容编排窗口。"""
    hint = (
        "【主世界 5×9 种植阵容编排】请先点草坪格子（想一整列全种同植物可切【整列5格】），"
        "再点下方【种 #1~#8】（或按数字键 1~8）按先后顺序排入种植队列；排完点绿色【保存阵容方案】。"
    )
    root, _, is_standalone = _create_base_window("主世界刷盆栽 - 5×9 种植阵容编排（纯中文向导）", hint)
    photo, scale, disp_w, disp_h = _bgr_to_tk_photo(base_frame, max_width=1100, max_height=560, master=root)

    canvas = tk.Canvas(root, width=disp_w, height=disp_h, cursor="hand2", highlightthickness=0)
    canvas.pack(padx=10, pady=6)
    canvas._photo = photo  # type: ignore[attr-defined]

    steps: List[Tuple[int, int, int, bool]] = list(initial_steps)
    feed_cells: List[Tuple[int, int]] = list(initial_feed_cells)
    state: Dict[str, object] = {
        "sel": (2, 0),
        "col_mode": False,
        "repeat_mode": False,
        "saved": False,
    }

    lbl_status = tk.Label(root, text="", bg="#1E242B", fg="#FFD54F", font=("Microsoft YaHei UI", 10))
    lbl_status.pack(pady=(0, 4))

    def redraw() -> None:
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=photo)
        sel: Tuple[int, int] = state["sel"]  # type: ignore[assignment]
        c_mode = bool(state["col_mode"])

        # 绘制卡槽编号
        for s_idx in range(1, profile.seed_slot_count + 1):
            sr = profile.get_seed_slot_rect(s_idx)
            canvas.create_rectangle(
                sr.x1 * scale, sr.y1 * scale, sr.x2 * scale, sr.y2 * scale, outline="#FFD600", width=2
            )
            canvas.create_text(
                sr.x1 * scale + 14,
                sr.y1 * scale + 14,
                text=f"#{s_idx}",
                fill="#FFFF00",
                font=("Microsoft YaHei UI", 10, "bold"),
            )

        # 汇总每个格子已排入的步骤序号
        cell_tags: Dict[Tuple[int, int], List[str]] = {}
        for idx, (rr, cc, slot_i, rep) in enumerate(steps, start=1):
            cell_tags.setdefault((rr, cc), []).append(f"{idx}:#{slot_i}{'*' if rep else ''}")

        for r in range(5):
            for c in range(9):
                rect = profile.get_cell_rect(r, c)
                x1, y1, x2, y2 = rect.x1 * scale, rect.y1 * scale, rect.x2 * scale, rect.y2 * scale
                is_active = (c == sel[1]) if c_mode else ((r, c) == sel)
                canvas.create_rectangle(
                    x1, y1, x2, y2, outline="#FFFF00" if is_active else "#66BB6A", width=3 if is_active else 1
                )
                tags = cell_tags.get((r, c), [])
                label = ",".join(tags[-2:])
                if (r, c) in feed_cells:
                    label = f"{label}[豆]" if label else "[豆]"
                if label:
                    canvas.create_text((x1 + x2) / 2, y2 - 12, text=label, fill="#000000", font=("Microsoft YaHei UI", 9, "bold"))
                    canvas.create_text(
                        (x1 + x2) / 2 - 1,
                        y2 - 13,
                        text=label,
                        fill="#FFD740" if (r, c) in feed_cells else "#00FF66",
                        font=("Microsoft YaHei UI", 9, "bold"),
                    )

        lbl_status.config(
            text=(
                f"当前选中：{sel[0]+1}行{sel[1]+1}列  |  放置模式：{'整列5格一键添加' if c_mode else '单格放置'}  |  "
                f"消耗卡循环：{'开启(*)' if state['repeat_mode'] else '关闭'}  |  已编排总步数：{len(steps)}"
            )
        )

    def add_step(slot_num: int) -> None:
        if slot_num < 1 or slot_num > profile.seed_slot_count:
            return
        sel: Tuple[int, int] = state["sel"]  # type: ignore[assignment]
        rep = bool(state["repeat_mode"])
        targets = [(rr, sel[1]) for rr in range(5)] if bool(state["col_mode"]) else [sel]
        for tr, tc in targets:
            steps.append((tr, tc, slot_num, rep))
        redraw()

    def undo_step() -> None:
        if steps:
            steps.pop()
            redraw()

    def clear_steps() -> None:
        steps.clear()
        redraw()

    def toggle_col() -> None:
        state["col_mode"] = not bool(state["col_mode"])
        btn_col.config(text=f"模式：{'整列5格' if state['col_mode'] else '单格'} (G)")
        redraw()

    def toggle_repeat() -> None:
        state["repeat_mode"] = not bool(state["repeat_mode"])
        btn_rep.config(text=f"消耗卡循环：{'开(*)' if state['repeat_mode'] else '关'} (R)")
        redraw()

    def toggle_feed() -> None:
        sel: Tuple[int, int] = state["sel"]  # type: ignore[assignment]
        if sel in feed_cells:
            feed_cells.remove(sel)
        else:
            feed_cells.append(sel)
        redraw()

    def on_canvas_click(event: tk.Event) -> None:
        ox, oy = event.x / scale, event.y / scale
        lr = profile.lawn_rect
        if lr.x1 <= ox <= lr.x2 and lr.y1 <= oy <= lr.y2:
            col = min(8, max(0, int((ox - lr.x1) / (lr.width / 9.0))))
            row = min(4, max(0, int((oy - lr.y1) / (lr.height / 5.0))))
            state["sel"] = (row, col)
            redraw()

    def on_save(_event: object = None) -> None:
        state["saved"] = True
        root.destroy()

    def on_cancel(_event: object = None) -> None:
        state["saved"] = False
        root.destroy()

    canvas.bind("<ButtonPress-1>", on_canvas_click)

    row1 = tk.Frame(root, bg="#1E242B")
    row1.pack(pady=3)
    tk.Label(row1, text="放置植物：", bg="#1E242B", fg="#FFFFFF", font=("Microsoft YaHei UI", 9)).pack(side="left", padx=4)
    for s_idx in range(1, profile.seed_slot_count + 1):
        tk.Button(
            row1,
            text=f"种 #{s_idx}",
            command=lambda idx=s_idx: add_step(idx),
            bg="#0277BD",
            fg="#FFFFFF",
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=9,
            pady=4,
        ).pack(side="left", padx=3)

    row2 = tk.Frame(root, bg="#1E242B")
    row2.pack(pady=(4, 10))
    btn_col = tk.Button(
        row2, text="模式：单格 (G)", command=toggle_col, bg="#37474F", fg="#FFFFFF", font=("Microsoft YaHei UI", 9), padx=10, pady=5
    )
    btn_col.pack(side="left", padx=4)
    btn_rep = tk.Button(
        row2, text="消耗卡循环：关 (R)", command=toggle_repeat, bg="#37474F", fg="#FFFFFF", font=("Microsoft YaHei UI", 9), padx=10, pady=5
    )
    btn_rep.pack(side="left", padx=4)
    tk.Button(
        row2, text="撤销上一步 (Z)", command=undo_step, bg="#546E7A", fg="#FFFFFF", font=("Microsoft YaHei UI", 9), padx=10, pady=5
    ).pack(side="left", padx=4)
    tk.Button(
        row2, text="清空全部 (C)", command=clear_steps, bg="#795548", fg="#FFFFFF", font=("Microsoft YaHei UI", 9), padx=10, pady=5
    ).pack(side="left", padx=4)
    tk.Button(
        row2, text="喂豆格 [豆] (B)", command=toggle_feed, bg="#F57C00", fg="#FFFFFF", font=("Microsoft YaHei UI", 9), padx=10, pady=5
    ).pack(side="left", padx=4)
    tk.Button(
        row2,
        text="保存阵容方案 (回车/S)",
        command=on_save,
        bg="#2E7D32",
        fg="#FFFFFF",
        font=("Microsoft YaHei UI", 10, "bold"),
        padx=16,
        pady=5,
    ).pack(side="left", padx=8)
    tk.Button(
        row2, text="取消", command=on_cancel, bg="#616161", fg="#FFFFFF", font=("Microsoft YaHei UI", 9), padx=10, pady=5
    ).pack(side="left", padx=4)

    def on_key(event: tk.Event) -> None:
        ch = (event.char or "").lower()
        if ch in "123456789":
            add_step(int(ch))
        elif ch == "g":
            toggle_col()
        elif ch == "r":
            toggle_repeat()
        elif ch == "z":
            undo_step()
        elif ch == "c":
            clear_steps()
        elif ch == "b":
            toggle_feed()
        elif ch == "s":
            on_save()

    root.bind("<Key>", on_key)
    root.bind("<Return>", on_save)
    root.bind("<Escape>", on_cancel)
    root.protocol("WM_DELETE_WINDOW", on_cancel)
    redraw()
    _run_modal_window(root, is_standalone)

    if not state["saved"]:
        return None
    return steps, sorted(feed_cells)
