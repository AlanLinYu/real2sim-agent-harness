"""
Real2Sim Agent Harness — 效果优先 1080p 全屏演示视频合成器（约 38–40 秒 @ 25fps）。

设计风格：克制、直接、去话术化（参考顶会机器人论文 Demo 风格，主体画面通透无冗长推销文案）：
  - Shot 1 (2.2s): 开场直切 7-DOF Franka 场景画面 + 简洁项目标题
  - Shot 2 (4.4s): 100% 全屏实拍 RGB-D vs Cycles 64spp 动态卷帘
  - Shot 3 (3.4s): 3D 重建房间自由机位环绕漫游（展示完整物理连通办公椅与立体空间）
  - Shot 4 (6.2s): MuJoCo 3.x 实时物理求解（接触力矢量）vs Cycles 光追 1:1 同步分屏
  - Shot 5 (7.4s): Franka 7-DOF 38mm 桌面微距特写 + 帧精确同步 Eye-in-Hand 手眼视角
  - Shot 6 (3.2s): 4 个 OpenUSD Digital Cousins 全屏快切
  - Shot 7 (8.4s): 暖光 Digital Cousin 跨布局大跨度抓取（复用同一 Python 策略）
  - Shot 8 (3.4s): 简短工程辅助视图（SAM+LiDAR / 深度残差 + Real2Sim Studio）
  - Shot 9 (2.4s): 极简收尾（仅项目名 + GitHub 仓库地址，无冗长自我标榜卡片）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SCENE_DIR = ROOT / "data" / "rgbd_scenes" / "arkit_40753679_desk"
ASSETS_DIR = ROOT / "assets"

W, H = 1920, 1080
FPS = 25

BG = (16, 18, 23)
TEXT = (244, 246, 250)
SUB = (196, 204, 218)
BLUE = (107, 142, 255)
GREEN = (74, 222, 128)
AMBER = (251, 191, 36)
INDIGO = (155, 174, 255)
CYAN = (56, 189, 248)


def _cn_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    if mono:
        cands = [r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\msyh.ttc"]
    else:
        cands = [r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]
    for p in cands:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


F_HERO = _cn_font(54, bold=True)
F_SUB = _cn_font(24, bold=False)
F_PILL = _cn_font(20, bold=True)
F_HUD = _cn_font(18, bold=False)
F_MICRO = _cn_font(16, bold=True)
F_MONO = _cn_font(22, bold=True, mono=True)


def _fit_cover(img: Image.Image, tw: int, th: int) -> Image.Image:
    im = img.convert("RGB")
    sw, sh = im.size
    scale = max(tw / sw, th / sh)
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - tw) // 2
    y0 = (nh - th) // 2
    return im.crop((x0, y0, x0 + tw, y0 + th))


def _fit_contain(img: Image.Image, tw: int, th: int, bg=BG) -> Image.Image:
    im = img.convert("RGB")
    sw, sh = im.size
    scale = min(tw / sw, th / sh)
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (tw, th), bg)
    out.paste(im, ((tw - nw) // 2, (th - nh) // 2))
    return out


def _ken_burns_frame(img_rgb: Image.Image, u: float, z0: float = 1.0, z1: float = 1.05, dx: float = 0.0, dy: float = 0.0) -> Image.Image:
    s = 0.5 - 0.5 * np.cos(np.pi * float(u))
    zoom = z0 + (z1 - z0) * s
    base = _fit_cover(img_rgb, W, H)
    cw = max(1, int(round(W / zoom)))
    ch = max(1, int(round(H / zoom)))
    cx = W * 0.5 + dx * s * (W - cw) * 0.5
    cy = H * 0.5 + dy * s * (H - ch) * 0.5
    x0 = int(round(max(0, min(W - cw, cx - cw * 0.5))))
    y0 = int(round(max(0, min(H - ch, cy - ch * 0.5))))
    return base.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.Resampling.LANCZOS)


def _apply_bottom_scrim(im: Image.Image, height: int = 200, max_alpha: int = 175) -> Image.Image:
    rgba = im.convert("RGBA")
    grad = np.zeros((H, W, 4), dtype=np.uint8)
    y_start = max(0, H - height)
    ys = np.linspace(0.0, 1.0, H - y_start, dtype=np.float32)
    alphas = np.clip((ys ** 1.45) * max_alpha, 0, 255).astype(np.uint8)
    grad[y_start:, :, 0] = 10
    grad[y_start:, :, 1] = 12
    grad[y_start:, :, 2] = 16
    grad[y_start:, :, 3] = alphas[:, None]
    return Image.alpha_composite(rgba, Image.fromarray(grad, mode="RGBA")).convert("RGB")


def _draw_glass_pill(
    im: Image.Image,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont = F_PILL,
    accent: Tuple[int, int, int] = BLUE,
    text_color: Tuple[int, int, int] = TEXT,
    bg_alpha: int = 188,
    pad_x: int = 18,
    pad_y: int = 10,
    dot: bool = True,
    align_right: bool = False,
    align_center: bool = False,
) -> Image.Image:
    rgba = im.convert("RGBA")
    ov = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    bb = d.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    dot_space = 20 if dot else 0
    bw = tw + pad_x * 2 + dot_space
    bh = th + pad_y * 2 + 2

    if align_right:
        x0 = x - bw
    elif align_center:
        x0 = x - bw // 2
    else:
        x0 = x
    y0 = y

    d.rounded_rectangle(
        [(x0, y0), (x0 + bw, y0 + bh)],
        radius=bh // 2,
        fill=(14, 17, 24, bg_alpha),
        outline=(accent[0], accent[1], accent[2], 165),
        width=2,
    )
    if dot:
        r = 5
        cx = x0 + pad_x + r
        cy = y0 + bh // 2
        d.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill=(accent[0], accent[1], accent[2], 255))
    tx = x0 + pad_x + dot_space
    ty = y0 + (bh - th) // 2 - bb[1]
    d.text((tx, ty), text, font=font, fill=(text_color[0], text_color[1], text_color[2], 255))
    return Image.alpha_composite(rgba, ov).convert("RGB")


def _draw_progress_pill(
    im: Image.Image,
    x: int,
    y: int,
    stage_text: str,
    meta_text: str,
    pct: float,
    accent: Tuple[int, int, int] = GREEN,
    width: int = 760,
) -> Image.Image:
    rgba = im.convert("RGBA")
    ov = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    bh = 64
    d.rounded_rectangle(
        [(x, y), (x + width, y + bh)],
        radius=15,
        fill=(14, 17, 24, 192),
        outline=(255, 255, 255, 40),
        width=1,
    )
    d.ellipse([(x + 18, y + 16), (x + 28, y + 26)], fill=(accent[0], accent[1], accent[2], 255))
    d.text((x + 38, y + 10), stage_text, font=F_PILL, fill=(244, 246, 250, 255))
    mb = d.textbbox((0, 0), meta_text, font=F_HUD)
    d.text((x + width - 18 - (mb[2] - mb[0]), y + 12), meta_text, font=F_HUD, fill=(190, 200, 218, 255))

    bx0, by0, bx1, by1 = x + 18, y + 45, x + width - 18, y + 52
    d.rounded_rectangle([(bx0, by0), (bx1, by1)], radius=4, fill=(255, 255, 255, 36))
    fill_w = max(8, int(round((bx1 - bx0) * max(0.0, min(1.0, pct)))))
    d.rounded_rectangle([(bx0, by0), (bx0 + fill_w, by1)], radius=4, fill=(accent[0], accent[1], accent[2], 245))
    return Image.alpha_composite(rgba, ov).convert("RGB")


def _dissolve_sequences(seqs: List[List[np.ndarray]], fade_frames: int = 8) -> List[np.ndarray]:
    if not seqs:
        return []
    out: List[np.ndarray] = list(seqs[0])
    for nxt in seqs[1:]:
        if not nxt:
            continue
        k = min(fade_frames, len(out) // 3, len(nxt) // 3)
        if k >= 2:
            tail = out[-k:]
            head = nxt[:k]
            blended = []
            for i in range(k):
                alpha = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / (k + 1))
                f = (tail[i].astype(np.float32) * (1.0 - alpha) + head[i].astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
                blended.append(f)
            out[-k:] = blended
            out.extend(nxt[k:])
        else:
            out.extend(nxt)
    return out


def _shot1_opening_hero(m3_dir: Path) -> List[np.ndarray]:
    hero_src = Image.open(m3_dir / "cycles_replay_150f" / "cycles_main_0090.png").convert("RGB")
    frames: List[np.ndarray] = []
    n = 55
    for i in range(n):
        u = i / max(1, n - 1)
        im = _ken_burns_frame(hero_src, u, z0=1.00, z1=1.06, dx=0.14, dy=-0.06)
        im = _apply_bottom_scrim(im, height=300, max_alpha=205)
        d = ImageDraw.Draw(im)
        d.text((54, H - 188), "Real2Sim Agent Harness", font=F_HERO, fill=TEXT)
        d.text((56, H - 112), "Apple RGB-D  →  3D 物理重建  →  7-DOF 机械臂抓取", font=F_SUB, fill=SUB)
        d.rounded_rectangle([(56, H - 64), (240, H - 60)], radius=2, fill=GREEN)
        frames.append(np.asarray(im))
    return frames


def _shot2_fullscreen_curtain(run_dir: Path, sc: dict) -> List[np.ndarray]:
    real_im = _fit_cover(Image.open(SCENE_DIR / "rgb.png"), W, H)
    sim_im = _fit_cover(Image.open(run_dir / "frozen_delivery" / "final_v2_64spp_sim_rgb.png"), W, H)
    plane_err = sc["rgbd_alignment_metrics"]["primary_planes_max_abs_bias_cm"]
    mae_cm = sc["rgbd_alignment_metrics"]["depth_mae_cm"]
    frames: List[np.ndarray] = []
    n = 110
    for i in range(n):
        t = i / max(1, n - 1)
        if t < 0.42:
            u = t / 0.42
            wipe = 0.88 - 0.74 * (0.5 - 0.5 * np.cos(np.pi * u))
        elif t < 0.72:
            u = (t - 0.42) / 0.30
            wipe = 0.14 + 0.48 * (0.5 - 0.5 * np.cos(np.pi * u))
        else:
            u = (t - 0.72) / 0.28
            wipe = 0.62 * (1.0 - (0.5 - 0.5 * np.cos(np.pi * u)))
        sx = int(round(W * wipe))

        fr = sim_im.copy()
        if sx > 0:
            fr.paste(real_im.crop((0, 0, sx, H)), (0, 0))
        d = ImageDraw.Draw(fr)
        if 4 < sx < W - 4:
            d.line([(sx, 0), (sx, H)], fill=(255, 255, 255), width=3)
            d.ellipse([(sx - 18, H // 2 - 18), (sx + 18, H // 2 + 18)], fill=(18, 22, 30), outline=(255, 255, 255), width=3)

        fr = _apply_bottom_scrim(fr, height=140, max_alpha=140)
        if sx > 240:
            fr = _draw_glass_pill(fr, 44, 38, "Real RGB-D", font=F_PILL, accent=BLUE)
        if sx < W - 260:
            fr = _draw_glass_pill(fr, W - 44, 38, "Cycles 3D Sim", font=F_PILL, accent=GREEN, align_right=True)
        fr = _draw_glass_pill(
            fr,
            44,
            H - 82,
            f"主平面偏差 {plane_err:.2f} cm · 深度 MAE {mae_cm:.1f} cm · 0 穿模 0 脱节",
            font=F_HUD,
            accent=GREEN,
            dot=False,
        )
        frames.append(np.asarray(fr))
    return frames


def _shot3_room_3d_orbit(cinema_dir: Path, sc: dict) -> List[np.ndarray]:
    orb_files = sorted((cinema_dir / "room_orbit_75f").glob("orbit_*.png"))
    if not orb_files:
        raise FileNotFoundError("Missing room_orbit_75f frames!")
    meshes = sc["geometry_audit"]["mesh_count"]
    frames: List[np.ndarray] = []
    for p in orb_files:
        im = _fit_cover(Image.open(p), W, H)
        im = _apply_bottom_scrim(im, height=130, max_alpha=135)
        im = _draw_glass_pill(im, 44, 38, "3D 空间环绕", font=F_PILL, accent=CYAN)
        im = _draw_glass_pill(im, 44, H - 82, f"{meshes} 网格 · 全家具组内物理连通", font=F_HUD, accent=CYAN, dot=False)
        frames.append(np.asarray(im))
    frames.extend([frames[-1]] * 10)
    return frames


def _shot4_mujoco_cycles_sync(m3_dir: Path, cinema_dir: Path) -> List[np.ndarray]:
    mj_files = sorted((cinema_dir / "mujoco_sync_150f").glob("mujoco_sync_*.png"))
    cy_files = sorted((m3_dir / "cycles_replay_150f").glob("cycles_main_*.png"))
    n = min(len(mj_files), len(cy_files))
    if n == 0:
        raise FileNotFoundError("Missing mujoco_sync_150f or cycles_replay_150f frames!")

    half_w = W // 2
    frames: List[np.ndarray] = []
    for i in range(n):
        im_l = _fit_cover(Image.open(mj_files[i]), half_w, H)
        im_r = _fit_cover(Image.open(cy_files[i]), half_w, H)
        comp = Image.new("RGB", (W, H), BG)
        comp.paste(im_l, (0, 0))
        comp.paste(im_r, (half_w, 0))
        d = ImageDraw.Draw(comp)
        d.line([(half_w, 0), (half_w, H)], fill=(255, 255, 255), width=3)

        comp = _apply_bottom_scrim(comp, height=135, max_alpha=150)
        comp = _draw_glass_pill(comp, 36, 36, "MuJoCo 3.x 物理求解 (实时接触力)", font=F_PILL, accent=AMBER)
        comp = _draw_glass_pill(comp, W - 36, 36, "Cycles 光追同步", font=F_PILL, accent=GREEN, align_right=True)
        comp = _draw_glass_pill(
            comp,
            W // 2,
            H - 82,
            "2.0s 重力沉降 0.000 mm · 6D 物理轨迹 1:1 驱动渲染",
            font=F_HUD,
            accent=GREEN,
            dot=True,
            align_center=True,
        )
        frames.append(np.asarray(comp))
    frames.extend([frames[-1]] * 10)
    return frames


def _shot5_macro_closeup(m3_dir: Path, cinema_dir: Path, m3: dict) -> Tuple[List[np.ndarray], List[Image.Image]]:
    macro_files = sorted((cinema_dir / "macro_150f").glob("frame_*.png"))
    wrist_files = sorted((m3_dir / "cycles_replay_150f").glob("cycles_wrist_*.png"))
    if not macro_files:
        raise FileNotFoundError("Missing macro_150f frames!")

    orig_traj = json.loads((m3_dir / "physics_trajectory.json").read_text(encoding="utf-8"))
    n_kfs = int(orig_traj["num_keyframes"])
    seg1 = np.linspace(int(n_kfs * 0.10), int(n_kfs * 0.30), 22, endpoint=False)
    seg2 = np.linspace(int(n_kfs * 0.30), int(n_kfs * 0.52), 44, endpoint=False)
    seg3 = np.linspace(int(n_kfs * 0.52), int(n_kfs * 0.76), 34, endpoint=False)
    seg4 = np.linspace(int(n_kfs * 0.76), n_kfs - 1, len(macro_files) - 100)
    macro_kfs = [int(round(x)) for x in np.concatenate([seg1, seg2, seg3, seg4])]
    orig_150_kfs = np.linspace(0, n_kfs - 1, max(1, len(wrist_files)))

    pen_mm = round(float(m3["franka_grasp"]["final_physics_metrics"]["max_penetration_m"]) * 1000.0, 3)

    frames: List[np.ndarray] = []
    n_tot = len(macro_files)
    key_snaps: List[Image.Image] = []
    for i, mp in enumerate(macro_files):
        im = _fit_cover(Image.open(mp), W, H)
        im = _apply_bottom_scrim(im, height=145, max_alpha=145)

        if wrist_files:
            kf_i = macro_kfs[i]
            w_idx = int(np.argmin(np.abs(orig_150_kfs - kf_i)))
            w_im = _fit_cover(Image.open(wrist_files[w_idx]), 352, 264)
            px, py = W - 352 - 42, 38
            rgba = im.convert("RGBA")
            ov = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            od.rounded_rectangle(
                [(px - 5, py - 5), (px + 357, py + 269)],
                radius=14,
                fill=(14, 17, 24, 210),
                outline=(107, 142, 255, 200),
                width=2,
            )
            im = Image.alpha_composite(rgba, ov).convert("RGB")
            im.paste(w_im, (px, py))
            im = _draw_glass_pill(im, px + 10, py + 10, "Eye-in-Hand", font=F_MICRO, accent=BLUE, pad_x=12, pad_y=6)

        im = _draw_glass_pill(im, 44, 38, "Franka 7-DOF 夹爪特写", font=F_PILL, accent=GREEN)

        pct = (i + 1) / max(1, n_tot)
        if pct < 0.22:
            stage = "趋近目标"
        elif pct < 0.50:
            stage = "平行夹爪摩擦夹持与起吊"
        elif pct < 0.74:
            stage = "悬空平移"
        else:
            stage = "放置至目标区域并撤离"

        im = _draw_progress_pill(
            im,
            x=W - 760 - 44,
            y=H - 94,
            stage_text=stage,
            meta_text=f"最大接触穿透 {pen_mm:.3f} mm",
            pct=pct,
            accent=GREEN,
            width=760,
        )
        if i in (28, 82, n_tot - 1):
            key_snaps.append(im.copy())
        frames.append(np.asarray(im))

    frames.extend([frames[-1]] * 35)
    return frames, key_snaps


def _shot6_cousins_rhythm(m3: dict) -> Tuple[List[np.ndarray], Image.Image]:
    cousins = m3["digital_cousins"]
    sub_seqs: List[List[np.ndarray]] = []
    accents = [BLUE, AMBER, CYAN, INDIGO]

    grid = Image.new("RGB", (1600, 900), BG)
    gd = ImageDraw.Draw(grid)
    pw, ph = 772, 424
    short_names = ["原始孪生", "暖光 + 布局重排", "冷光 + 镜像布局", "夜间 + 随机位姿"]
    for i, item in enumerate(cousins[:4]):
        r, c_i = divmod(i, 2)
        gx, gy = 20 + c_i * 792, 18 + r * 442
        im_src = Image.open(item["png"]).convert("RGB")
        grid.paste(_fit_cover(im_src, pw, ph), (gx, gy))
        gd.rounded_rectangle([(gx, gy), (gx + pw, gy + ph)], radius=8, outline=(70, 80, 98), width=2)

        clr = item.get("min_prop_clearance_m")
        sub_txt = f"OpenUSD .usda · 最小物体间距 {clr * 100:.1f} cm" if (i > 0 and clr is not None) else "OpenUSD .usda · 原始场景"
        seq: List[np.ndarray] = []
        n_f = 22
        for f_i in range(n_f):
            u = f_i / max(1, n_f - 1)
            fr = _ken_burns_frame(im_src, u, z0=1.00, z1=1.03)
            fr = _apply_bottom_scrim(fr, height=130, max_alpha=145)
            fr = _draw_glass_pill(fr, 44, 38, f"OpenUSD Digital Cousins · {short_names[i]}", font=F_PILL, accent=accents[i % 4])
            fr = _draw_glass_pill(fr, 44, H - 82, sub_txt, font=F_HUD, accent=GREEN, dot=True)
            seq.append(np.asarray(fr))
        sub_seqs.append(seq)

    return _dissolve_sequences(sub_seqs, fade_frames=5), grid


def _shot7_cousin_transfer(cinema_dir: Path) -> Tuple[List[np.ndarray], Image.Image]:
    c_dir = cinema_dir / "cousin_transfer_warm"
    c_files = sorted((c_dir / "cousin_sweep_175f").glob("frame_*.png"))
    rep = json.loads((c_dir / "cousin_transfer_report.json").read_text(encoding="utf-8"))
    if not c_files:
        raise FileNotFoundError("Missing cousin_sweep_175f frames!")

    dist_cm = rep["transfer_distance_cm"]
    pen_mm = round(float(rep["physics_metrics"]["max_penetration_m"]) * 1000.0, 3)

    frames: List[np.ndarray] = []
    n_tot = len(c_files)
    mid_snap: Optional[Image.Image] = None
    for i, cp in enumerate(c_files):
        im = _fit_cover(Image.open(cp), W, H)
        im = _apply_bottom_scrim(im, height=145, max_alpha=145)
        im = _draw_glass_pill(im, 44, 38, f"跨布局抓取 · {dist_cm:.1f} cm", font=F_PILL, accent=AMBER)
        im = _draw_glass_pill(im, W - 44, 38, "复用同一 Python 策略", font=F_PILL, accent=GREEN, align_right=True)
        pct = (i + 1) / max(1, n_tot)
        if pct < 0.30:
            stage = "读取新布局位姿 · 趋近目标"
        elif pct < 0.50:
            stage = "摩擦夹持并提离桌面"
        elif pct < 0.78:
            stage = f"跨桌平移 {dist_cm:.1f} cm"
        else:
            stage = "精准放置至新目标位"

        im = _draw_progress_pill(
            im,
            x=44,
            y=H - 94,
            stage_text=stage,
            meta_text=f"2.0s 沉降 0.000 mm · 穿透 {pen_mm:.3f} mm",
            pct=pct,
            accent=AMBER if pct < 0.80 else GREEN,
            width=820,
        )
        if i == n_tot // 2:
            mid_snap = im.copy()
        frames.append(np.asarray(im))

    frames.extend([frames[-1]] * 35)
    return frames, (mid_snap or Image.fromarray(frames[-1]))


def _shot8_side_dish(run_dir: Path, sc: dict) -> List[np.ndarray]:
    sam_im = Image.open(run_dir / "prior" / "semantic_3d_overlay.png").convert("RGB")
    diag_im = Image.open(run_dir / "frozen_delivery" / "final_v2_64spp_diagnostic_2x2.png").convert("RGB")
    mae_cm = sc["rgbd_alignment_metrics"]["depth_mae_cm"]
    base_a = Image.new("RGB", (W, H), BG)
    base_a.paste(_fit_contain(sam_im, 896, 760, bg=(22, 25, 32)), (48, 148))
    base_a.paste(_fit_contain(diag_im, 896, 760, bg=(22, 25, 32)), (976, 148))
    d = ImageDraw.Draw(base_a)
    d.rounded_rectangle([(46, 146), (946, 910)], radius=14, outline=(56, 66, 86), width=2)
    d.rounded_rectangle([(974, 146), (1874, 910)], radius=14, outline=(56, 66, 86), width=2)
    base_a = _draw_glass_pill(base_a, 48, 44, "SAM + LiDAR 3D 感知", font=F_PILL, accent=BLUE)
    base_a = _draw_glass_pill(base_a, 976, 44, f"深度残差审计 (MAE {mae_cm:.1f} cm)", font=F_PILL, accent=GREEN)

    seq_a = [np.asarray(_ken_burns_frame(base_a, i / 41.0, z0=1.00, z1=1.02)) for i in range(42)]

    studio_p = ASSETS_DIR / "studio_route_a_visual.png"
    if not studio_p.is_file():
        studio_p = run_dir / "frozen_delivery" / "final_v2_64spp_overview.png"
    st_src = Image.open(studio_p).convert("RGB")
    seq_b: List[np.ndarray] = []
    for i in range(45):
        u = i / 44.0
        fr = _ken_burns_frame(st_src, u, z0=1.00, z1=1.035, dx=0.0, dy=-0.08)
        fr = _apply_bottom_scrim(fr, height=130, max_alpha=155)
        fr = _draw_glass_pill(fr, 44, 38, "Real2Sim Studio", font=F_PILL, accent=INDIGO)
        seq_b.append(np.asarray(fr))

    return _dissolve_sequences([seq_a, seq_b], fade_frames=6)


def _shot9_minimal_closing(cinema_dir: Path, m3_dir: Path) -> List[np.ndarray]:
    """极简克制收尾（2.4s，60f）：无冗长推销文案、无自我标榜卡片，仅保留项目名与仓库地址。"""
    c_files = sorted((cinema_dir / "cousin_transfer_warm" / "cousin_sweep_175f").glob("frame_*.png"))
    bg_src = Image.open(c_files[-1] if c_files else (m3_dir / "cycles_replay_150f" / "cycles_main_0149.png")).convert("RGB")
    bg_blur = _fit_cover(bg_src, W, H).filter(ImageFilter.GaussianBlur(radius=16))
    bg_dark = Image.blend(bg_blur, Image.new("RGB", (W, H), (10, 12, 18)), 0.74)

    rgba = bg_dark.convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    title = "Real2Sim Agent Harness"
    tb = d.textbbox((0, 0), title, font=F_HERO)
    d.text(((W - (tb[2] - tb[0])) // 2, 420), title, font=F_HERO, fill=(246, 248, 252, 255))

    url = "github.com/AlanLinYu/real2sim-agent-harness"
    ub = d.textbbox((0, 0), url, font=F_MONO)
    uw = (ub[2] - ub[0]) + 64
    ux0 = (W - uw) // 2
    d.rounded_rectangle(
        [(ux0, 520), (ux0 + uw, 578)],
        radius=29,
        fill=(22, 28, 44, 215),
        outline=(BLUE[0], BLUE[1], BLUE[2], 190),
        width=2,
    )
    d.text((ux0 + 32, 536), url, font=F_MONO, fill=(186, 204, 255, 255))

    card = Image.alpha_composite(rgba, ov).convert("RGB")
    return [np.asarray(card)] * 60


def main() -> None:
    ap = argparse.ArgumentParser(description="Build clean full-screen 1080p showcase MP4")
    ap.add_argument("extra_copy", nargs="?", type=Path, default=None)
    ap.add_argument("--run-dir", type=Path, default=ROOT / "outputs/runs/route_a_v2")
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    m3_dir = run_dir / "m3_delivery"
    cinema_dir = m3_dir / "cinema_assets"

    sc = json.loads((run_dir / "frozen_delivery" / "scorecard.json").read_text(encoding="utf-8"))
    m3 = json.loads((m3_dir / "m3_summary.json").read_text(encoding="utf-8"))

    s1 = _shot1_opening_hero(m3_dir)
    s2 = _shot2_fullscreen_curtain(run_dir, sc)
    s3 = _shot3_room_3d_orbit(cinema_dir, sc)
    s4 = _shot4_mujoco_cycles_sync(m3_dir, cinema_dir)
    s5, macro_snaps = _shot5_macro_closeup(m3_dir, cinema_dir, m3)
    s6, cousins_grid = _shot6_cousins_rhythm(m3)
    s7, cousin_mid = _shot7_cousin_transfer(cinema_dir)
    s8 = _shot8_side_dish(run_dir, sc)
    s9 = _shot9_minimal_closing(cinema_dir, m3_dir)

    # 同步更新精选 README 资产图
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / "frozen_delivery" / "final_v2_64spp_diagnostic_2x2.png", ASSETS_DIR / "route_a_v1_diagnostic_2x2.png")
    shutil.copy2(run_dir / "frozen_delivery" / "final_v2_64spp_overview.png", ASSETS_DIR / "route_a_v1_overview.png")
    cousins_grid.save(ASSETS_DIR / "route_a_v1_digital_cousins_grid.png", optimize=True)
    franka_grid = Image.new("RGB", (1600, 900), BG)
    grid_imgs = [
        Image.fromarray(s4[55]),
        macro_snaps[0] if len(macro_snaps) > 0 else Image.fromarray(s5[30]),
        macro_snaps[-1] if len(macro_snaps) > 0 else Image.fromarray(s5[-1]),
        cousin_mid,
    ]
    for idx, gim in enumerate(grid_imgs):
        r, c_i = divmod(idx, 2)
        franka_grid.paste(_fit_cover(gim, 772, 424), (20 + c_i * 792, 18 + r * 442))
    franka_grid.save(ASSETS_DIR / "route_a_v1_franka_grasp_grid.png", optimize=True)

    qa_dir = run_dir / "video_qa_frames_clean"
    qa_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(s1[25]).save(qa_dir / "qa_01_opening.png")
    Image.fromarray(s2[32]).save(qa_dir / "qa_02_curtain.png")
    Image.fromarray(s3[45]).save(qa_dir / "qa_03_orbit.png")
    Image.fromarray(s4[55]).save(qa_dir / "qa_04_mujoco_cycles_sync.png")
    Image.fromarray(s5[60]).save(qa_dir / "qa_05_macro_grasp.png")
    Image.fromarray(s5[155]).save(qa_dir / "qa_06_macro_placed.png")
    Image.fromarray(s6[32]).save(qa_dir / "qa_07_cousins_cut.png")
    Image.fromarray(s7[95]).save(qa_dir / "qa_08_cousin_transfer.png")
    Image.fromarray(s9[10]).save(qa_dir / "qa_09_closing.png")

    all_frames = _dissolve_sequences([s1, s2, s3, s4, s5, s6, s7, s8, s9], fade_frames=8)

    out_mp4 = ROOT / "outputs" / "real2sim_v2_end2end_showcase_1080p.mp4"
    writer = imageio.get_writer(
        str(out_mp4),
        fps=FPS,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=8,
        ffmpeg_params=["-crf", "19", "-preset", "medium", "-movflags", "+faststart"],
    )
    try:
        for fr in all_frames:
            writer.append_data(fr)
    finally:
        writer.close()

    if args.extra_copy is not None and args.extra_copy.parent.is_dir():
        shutil.copy2(out_mp4, args.extra_copy)
        print(f"[SHOWCASE] Synced extra copy -> {args.extra_copy}", flush=True)

    print(
        f"[SHOWCASE] Encoded {len(all_frames)} frames ({len(all_frames) / FPS:.1f}s @ {FPS}fps, "
        f"{out_mp4.stat().st_size / (1024 * 1024):.2f} MB) -> {out_mp4}",
        flush=True,
    )


if __name__ == "__main__":
    main()
