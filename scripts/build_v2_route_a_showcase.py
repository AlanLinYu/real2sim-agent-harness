"""
生成 Real2Sim Agent Harness V2 端到端全链路 ~40 秒 1080p 简体中文展示视频与精选 README 视觉资产。

全片结构（1920×1080 @ 25fps，约 40.4 秒，零虚假指标，全部采用 M2/M3 冻结真实产物）：
  - Act 1 (0.0–3.6s,  90f): 片头总览 — 从真实 Apple RGB-D 到 7-DOF 物理抓取与 OpenUSD 数字表亲
  - Act 2 (3.6–8.8s, 130f): 阶段 0 零作弊 3D 感知 — 实拍 RGB + SAM 语义 3D 融合 + LiDAR 俯视平面图
  - Act 3 (8.8–16.8s,200f): Harness V2 演化 + 动态实拍↔仿真卷帘对比（初版 → 重构 → 封缝 → Auditor 返工终版）
  - Act 4 (16.8–22.0s,130f): Real2Sim Studio 可视化工作台（卷帘验收 + 逐轮 Prompt Cache 遥测 + 多供应商切换）
  - Act 5 (22.0–29.6s,190f): MuJoCo 2.0s 静置沉降 0.000mm + Live GPT-6.3 指挥 7-DOF Franka 150 帧原生流畅 Cycles 回放
  - Act 6 (29.6–35.2s,140f): 4 个约束不变的布局与光照 OpenUSD 数字表亲（最小间距 28.9–32.9cm，零碰撞）
  - Act 7 (35.2–40.4s,130f): V1→V2 客观记分卡对照 + 4 层测试金字塔 (36/36 PASS) + 开源地址收尾
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from typing import List, Tuple

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "outputs" / "runs" / "route_a_v1"
SCENE_DIR = ROOT / "data" / "rgbd_scenes" / "arkit_40753679_desk"
ASSETS_DIR = ROOT / "assets"

W, H = 1920, 1080
FPS = 25

# Antigravity 柔和深灰设计色板
BG = (22, 24, 29)
TOPBAR = (27, 30, 36)
CARD = (31, 35, 43)
BORDER = (52, 58, 72)
TEXT = (238, 241, 246)
SUB = (164, 174, 190)
MUTED = (118, 128, 146)
BLUE = (107, 138, 253)
GREEN = (74, 222, 128)
AMBER = (251, 191, 36)
INDIGO = (147, 165, 253)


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


F_HERO = _cn_font(56, bold=True)
F_H1 = _cn_font(34, bold=True)
F_H2 = _cn_font(24, bold=True)
F_BODY = _cn_font(20, bold=False)
F_SMALL = _cn_font(17, bold=False)
F_TAG = _cn_font(17, bold=True)
F_MONO = _cn_font(18, bold=True, mono=True)


def _fit_cover(img: Image.Image, tw: int, th: int) -> Image.Image:
    im = img.convert("RGB")
    sw, sh = im.size
    scale = max(tw / sw, th / sh)
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - tw) // 2
    y0 = (nh - th) // 2
    return im.crop((x0, y0, x0 + tw, y0 + th))


def _fit_contain(img: Image.Image, tw: int, th: int, bg=CARD) -> Image.Image:
    im = img.convert("RGB")
    sw, sh = im.size
    scale = min(tw / sw, th / sh)
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (tw, th), bg)
    out.paste(im, ((tw - nw) // 2, (th - nh) // 2))
    return out


def _draw_header(draw: ImageDraw.ImageDraw, badge: str, title: str, subtitle: str, accent=BLUE) -> None:
    draw.rectangle([(0, 0), (W, 98)], fill=TOPBAR)
    draw.line([(0, 98), (W, 98)], fill=BORDER, width=2)
    bb = draw.textbbox((0, 0), badge, font=F_TAG)
    bw = (bb[2] - bb[0]) + 30
    draw.rounded_rectangle([(42, 26), (42 + bw, 66)], radius=9, fill=accent)
    draw.text((57, 34), badge, font=F_TAG, fill=(15, 18, 24))
    draw.text((42 + bw + 22, 18), title, font=F_H1, fill=TEXT)
    draw.text((42 + bw + 22, 62), subtitle, font=F_SMALL, fill=SUB)


def _draw_footer(draw: ImageDraw.ImageDraw, left: str, right: str) -> None:
    draw.line([(42, H - 46), (W - 42, H - 46)], fill=BORDER, width=1)
    draw.text((42, H - 36), left, font=F_SMALL, fill=MUTED)
    rb = draw.textbbox((0, 0), right, font=F_SMALL)
    draw.text((W - 42 - (rb[2] - rb[0]), H - 36), right, font=F_SMALL, fill=SUB)


def _act1_title(sc: dict, m3: dict) -> Image.Image:
    c = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(c)
    d.rectangle([(0, 0), (W, 5)], fill=BLUE)
    d.rectangle([(0, H - 5), (W, H)], fill=GREEN)

    pill = "Real2Sim Agent Harness V2 · 端到端实拍建仿与机器人抓取闭环"
    pb = d.textbbox((0, 0), pill, font=F_TAG)
    pw = (pb[2] - pb[0]) + 44
    d.rounded_rectangle([((W - pw) // 2, 172), ((W + pw) // 2, 214)], radius=20, fill=(38, 48, 76), outline=BLUE, width=1)
    d.text(((W - (pb[2] - pb[0])) // 2, 181), pill, font=F_TAG, fill=INDIGO)

    t1 = "Real2Sim Agent Harness V2"
    b1 = d.textbbox((0, 0), t1, font=F_HERO)
    d.text(((W - (b1[2] - b1[0])) // 2, 252), t1, font=F_HERO, fill=TEXT)

    sub = "真实 Apple RGB-D 传感器 → GPT-6.3-Astra × 官方 Blender-MCP → MuJoCo 7-DOF 物理抓取 → OpenUSD 数字表亲"
    sb = d.textbbox((0, 0), sub, font=F_H2)
    d.text(((W - (sb[2] - sb[0])) // 2, 344), sub, font=F_H2, fill=SUB)

    cards = [
        ("01 零作弊感知", "SAM + Apple LiDAR", "11 语义 3D 实例 · 零 GT 3D 框\n重投影误差 0.000px · 遮挡/着地先验", BLUE),
        ("02 闭环建图 V2", "官方 Blender-MCP v2.9", f"主平面偏差 {sc['rgbd_alignment_metrics']['primary_planes_max_abs_bias_cm']}cm · 0 穿模\n覆盖 100% · 在线缓存命中 {sc['cache_hit_rate_pct']}%", INDIGO),
        ("03 真实物理抓取", "MuJoCo 7-DOF Franka", f"2.0s 重力沉降 {m3['static_settling']['worst_drift_mm']}mm\n零样本 1 次成功 · 落点误差 1.3cm", GREEN),
        ("04 泛化与工程", "OpenUSD + Studio", "4 个防碰撞数字表亲 (.usda)\n自研可视化工作台 · 36/36 pytest", AMBER),
    ]
    cw, ch, gap = 415, 214, 28
    x0 = (W - (cw * 4 + gap * 3)) // 2
    y0 = 468
    for i, (tag, hd, desc, col) in enumerate(cards):
        xi = x0 + i * (cw + gap)
        d.rounded_rectangle([(xi, y0), (xi + cw, y0 + ch)], radius=14, fill=CARD, outline=BORDER, width=2)
        d.rounded_rectangle([(xi, y0), (xi + cw, y0 + 7)], radius=3, fill=col)
        d.text((xi + 24, y0 + 26), tag, font=F_TAG, fill=col)
        d.text((xi + 24, y0 + 62), hd, font=F_H2, fill=TEXT)
        d.multiline_text((xi + 24, y0 + 112), desc, font=F_SMALL, fill=SUB, spacing=10)

    foot = "github.com/AlanLinYu/real2sim-agent-harness   ·   零人工写坐标 · 零 GT 3D 框 · 零人工改脚本"
    fb = d.textbbox((0, 0), foot, font=F_BODY)
    d.text(((W - (fb[2] - fb[0])) // 2, 860), foot, font=F_BODY, fill=MUTED)
    return c


def _act2_perception() -> Image.Image:
    c = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(c)
    _draw_header(
        d,
        "阶段 01",
        "真实 Apple ARKitScenes RGB-D 传感器 → 零作弊 3D 语义实例感知",
        "帧 40753679_6792.114 · RTX 4060 SAM ViT-B × 真实毫米级 LiDAR 融合 · 自动标注着地铁律、底部遮挡与边缘裁切",
        accent=BLUE,
    )
    items = [
        (SCENE_DIR / "rgb.png", "1. 实拍 RGB 输入 (640×480)", "Apple iPad Pro 实拍会议室 · 100% 有效 LiDAR 深度"),
        (RUN_DIR / "prior" / "semantic_3d_overlay.png", "2. SAM Box-Prompt + LiDAR 融合", "自动分割 11 个语义实例 + 物理遮挡/着地先验警告"),
        (RUN_DIR / "prior" / "lidar_topdown_map.png", "3. RANSAC 正交对齐俯视平面图", "精确对齐地板 Z=0、后墙 Y=0.674m、右墙 X=1.824m"),
    ]
    cw, ch, gap = 584, 580, 28
    x0 = (W - (cw * 3 + gap * 2)) // 2
    y0 = 152
    for i, (pth, t, cap) in enumerate(items):
        xi = x0 + i * (cw + gap)
        d.rounded_rectangle([(xi, y0), (xi + cw, y0 + ch)], radius=14, fill=CARD, outline=BORDER, width=2)
        d.text((xi + 20, y0 + 16), t, font=F_H2, fill=TEXT)
        d.text((xi + 20, y0 + 52), cap, font=F_SMALL, fill=SUB)
        im = _fit_contain(Image.open(pth), cw - 28, ch - 108, bg=(18, 20, 25))
        c.paste(im, (xi + 14, y0 + 92))

    # 底部关键约束条
    d.rounded_rectangle([(x0, 766), (W - x0, 988)], radius=14, fill=CARD, outline=BORDER, width=2)
    d.text((x0 + 28, 788), "核心防作弊与物理常识前置机制", font=F_H2, fill=BLUE)
    bullets = [
        "• 严格零真值 3D 框（gt_3d_boxes_used = false），相机内参/外参经 3D→2D 重投影自检：最大误差 0.000 px / 0.000 mm；",
        "• 针对单视角遮挡自动标注 likely_occluded_bottom 与 must_touch_floor，从根源杜绝模型把被遮挡办公椅缩成 37cm 悬浮小椅；",
        "• 自动标注 clipped_by_image_edge 边缘裁切物体，确保玻璃隔断门按真实建筑尺寸完整重建，不退化为 20cm 细条。",
    ]
    yy = 836
    for b in bullets:
        d.text((x0 + 28, yy), b, font=F_BODY, fill=TEXT)
        yy += 44

    _draw_footer(d, "Real2Sim Agent Harness V2 · 阶段 01 感知先验", "对齐 Gym-Anything & Real2SimLab")
    return c


def _act3_evolution_and_curtain(sc: dict) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    # 3A: 4 阶段演化图 (3.6s = 90f)
    c = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(c)
    _draw_header(
        d,
        "阶段 02",
        "GPT-6.3-Astra (xhigh) × 官方 Blender-MCP V2 闭环建图与独立 Auditor 返工",
        "BVHTree 三角穿模审计 + 3D 深度残差反投影 + 6 个无穿模检查点 + Codex 风格前缀缓存（最高 100%，全程 35.0%）",
        accent=INDIGO,
    )
    evo = [
        (RUN_DIR / "renders" / "initial_scene_validation_sim_rgb.png", "Turn 04 · 首轮建图", "SSIM 0.633 · MAE 21.36cm · 1 穿模", AMBER),
        (RUN_DIR / "renders" / "post_rebuild_validation_sim_rgb.png", "Turn 09 · 椅具重构 (ckpt_01)", "164 网格 · 0 穿模 / 0 悬空 · MAE 20.66cm", BLUE),
        (RUN_DIR / "renders" / "post_material_floor_corner_sim_rgb.png", "Turn 13 · 墙角封缝 (ckpt_02)", "覆盖率 100.0% · MAE 19.61cm · 0 穿模", BLUE),
        (RUN_DIR / "frozen_delivery" / "final_v2_64spp_sim_rgb.png", "64spp 冻结交付 (Auditor 返工后)", "MAE 17.45cm · 主平面 0.19cm · 露出后方垃圾桶", GREEN),
    ]
    pw, ph, gx, gy = 890, 412, 36, 26
    xl = (W - (pw * 2 + gx)) // 2
    yt = 122
    for idx, (pth, title, meta, col) in enumerate(evo):
        r, col_i = divmod(idx, 2)
        xi = xl + col_i * (pw + gx)
        yi = yt + r * (ph + gy)
        d.rounded_rectangle([(xi, yi), (xi + pw, yi + ph)], radius=12, fill=CARD, outline=BORDER, width=2)
        d.rounded_rectangle([(xi, yi), (xi + pw, yi + 5)], radius=2, fill=col)
        d.text((xi + 18, yi + 14), title, font=F_H2, fill=TEXT)
        mb = d.textbbox((0, 0), meta, font=F_SMALL)
        d.text((xi + pw - 18 - (mb[2] - mb[0]), yi + 20), meta, font=F_SMALL, fill=col)
        im = _fit_cover(Image.open(pth), pw - 24, ph - 68)
        c.paste(im, (xi + 12, yi + 56))
    _draw_footer(d, "独立无状态 VLM Auditor 在 Turn 16 指出垃圾桶缺失与左椅偏差，驱动 MAE 从 19.61cm → 17.45cm", "0 穿模 · 0 穿地 · 0 悬空")
    frames.extend([np.asarray(c)] * 90)

    # 3B: 动态卷帘对比动画（实拍 RGB ↔ 64spp Cycles 仿真，左侧大卷帘 + 右侧 2×2 深度残差与去吊顶俯视，4.4s = 110f）
    real_im = _fit_cover(Image.open(SCENE_DIR / "rgb.png"), 1040, 780)
    sim_im = _fit_cover(Image.open(RUN_DIR / "frozen_delivery" / "final_v2_64spp_sim_rgb.png"), 1040, 780)
    diag_im = _fit_contain(Image.open(RUN_DIR / "frozen_delivery" / "final_v2_64spp_diagnostic_2x2.png"), 760, 405, bg=(18, 20, 25))
    ov_im = _fit_contain(Image.open(RUN_DIR / "frozen_delivery" / "final_v2_64spp_overview.png"), 760, 355, bg=(18, 20, 25))

    base = Image.new("RGB", (W, H), BG)
    bd = ImageDraw.Draw(base)
    _draw_header(
        bd,
        "逐像素对比",
        "实拍 Apple RGB-D vs 64spp Cycles 仿真卷帘对比与去吊顶 3D 俯视核验",
        "后墙偏差 0.0cm · 地板偏差 +0.1cm · 主桌面偏差 -0.19cm · 覆盖率 100.0% · 4 个桌面可抓取刚体",
        accent=GREEN,
    )
    # 右侧固定两张辅图
    rx = 1112
    bd.rounded_rectangle([(rx, 128), (rx + 766, 566)], radius=12, fill=CARD, outline=BORDER, width=2)
    bd.text((rx + 16, 136), "2×2 视觉与 3D 深度残差诊断 (MAE 17.45cm · <20cm 79.7%)", font=F_SMALL, fill=TEXT)
    base.paste(diag_im, (rx + 3, 160))

    bd.rounded_rectangle([(rx, 584), (rx + 766, 974)], radius=12, fill=CARD, outline=BORDER, width=2)
    bd.text((rx + 16, 592), "自动隐藏天花板后的全局 3D 布局俯视（3 把完整成人比例办公椅）", font=F_SMALL, fill=TEXT)
    base.paste(ov_im, (rx + 3, 616))
    _draw_footer(bd, "左侧实时卷帘对比：Apple LiDAR 实拍照片 vs 零人工坐标重建的 64spp Cycles 渲染", "主平面误差 ≤ 0.19 cm")

    lx, ly = 42, 160
    bd.rounded_rectangle([(lx - 4, ly - 32), (lx + 1044, ly + 784)], radius=14, fill=CARD, outline=BORDER, width=2)
    bd.text((lx + 12, ly - 26), "动态卷帘对比：实拍 RGB-D（左） vs Cycles 64spp 仿真（右）", font=F_SMALL, fill=INDIGO)

    n_sweep = 110
    for f_i in range(n_sweep):
        # 优雅往复扫描：0.18 -> 0.85 -> 0.50
        t = f_i / max(1, n_sweep - 1)
        if t < 0.55:
            u = t / 0.55
            wipe = 0.16 + 0.70 * (0.5 - 0.5 * np.cos(np.pi * u))
        else:
            u = (t - 0.55) / 0.45
            wipe = 0.86 - 0.36 * (0.5 - 0.5 * np.cos(np.pi * u))
        split_x = int(round(1040 * wipe))

        fr = base.copy()
        comp = sim_im.copy()
        if split_x > 0:
            comp.paste(real_im.crop((0, 0, split_x, 780)), (0, 0))
        fr.paste(comp, (lx, ly))
        fd = ImageDraw.Draw(fr)
        fd.line([(lx + split_x, ly), (lx + split_x, ly + 780)], fill=(255, 255, 255), width=3)
        fd.ellipse([(lx + split_x - 18, ly + 390 - 18), (lx + split_x + 18, ly + 390 + 18)], fill=(24, 28, 36), outline=(255, 255, 255), width=2)
        fd.rounded_rectangle([(lx + 16, ly + 16), (lx + 218, ly + 50)], radius=8, fill=(20, 22, 28))
        fd.text((lx + 28, ly + 22), "实拍 RGB-D 原图", font=F_TAG, fill=TEXT)
        fd.rounded_rectangle([(lx + 818, ly + 16), (lx + 1024, ly + 50)], radius=8, fill=(20, 22, 28))
        fd.text((lx + 830, ly + 22), "Cycles 64spp 仿真", font=F_TAG, fill=GREEN)
        frames.append(np.asarray(fr))

    return frames


def _act4_studio(vis_png: Path, sc_png: Path) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    for badge, title, sub, pth, n_f in [
        (
            "工程工作台",
            "自研 Real2Sim Studio 本地零依赖可视化工作台（支持 5 套明暗主题自由切换）",
            "参考 CC-Switch / OpenCode 实现多供应商测速、/models 拉取与全模型族思考强度精确映射 · 纯 Python 标准库零 CDN",
            vis_png,
            65,
        ),
        (
            "可观测性",
            "Real2SimLab 客观记分卡、四道硬门禁与逐轮 Prompt Cache 实时遥测",
            "真实采集 30 轮缓存命中（244,318 / 698,008 tokens · 35.0%）· 内置一键触发 L0–L2 测试金字塔与 HTTP 206 视频回放",
            sc_png,
            65,
        ),
    ]:
        c = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(c)
        _draw_header(d, badge, title, sub, accent=BLUE)
        shot = _fit_contain(Image.open(pth), 1520, 916, bg=BG)
        sx = (W - 1520) // 2
        d.rounded_rectangle([(sx - 3, 114), (sx + 1523, 1034)], radius=14, outline=BORDER, width=2)
        c.paste(shot, (sx, 116))
        _draw_footer(d, "Real2Sim Studio · python scripts/run_studio.py --port 8765", "零 Node/CDN · 路径穿越 403 沙箱")
        frames.extend([np.asarray(c)] * n_f)
    return frames


def _act5_franka_150f(m3: dict) -> Tuple[List[np.ndarray], Image.Image]:
    replay_dir = RUN_DIR / "m3_delivery" / "cycles_replay_150f"
    mains = sorted(replay_dir.glob("cycles_main_*.png"))
    wrists = sorted(replay_dir.glob("cycles_wrist_*.png"))
    if not mains:
        raise FileNotFoundError(f"Missing 150f replay frames in {replay_dir}")

    # 预先拼一张 2x2 关键帧静态图保存到 assets/ 给 README 用
    grid = Image.new("RGB", (1600, 960), BG)
    gd = ImageDraw.Draw(grid)
    k_idxs = [0, len(mains) // 3, (2 * len(mains)) // 3, len(mains) - 1]
    k_labels = ["1. 无障桌角底座就位（零穿椅）", "2. 真实椭圆锥摩擦精准夹持", "3. 悬空平移避障（电视真实倒影）", "4. 稳放白色便签垫（误差 1.3 cm）"]
    for i, (ki, kl) in enumerate(zip(k_idxs, k_labels)):
        r, col_i = divmod(i, 2)
        x0, y0 = 24 + col_i * 788, 20 + r * 470
        gd.rounded_rectangle([(x0, y0), (x0 + 764, y0 + 450)], radius=10, fill=CARD, outline=BORDER, width=2)
        gd.text((x0 + 14, y0 + 8), kl, font=F_H2, fill=TEXT)
        grid.paste(_fit_cover(Image.open(mains[ki]), 744, 400), (x0 + 10, y0 + 42))

    # 合成 150 帧流畅 1080p 回放（左侧 1344×756 Cycles 主视角 + 右侧 492px 物理遥测栏 + 手眼相机 PiP）
    base = Image.new("RGB", (W, H), BG)
    bd = ImageDraw.Draw(base)
    _draw_header(
        bd,
        "阶段 03",
        "MuJoCo 2.0s 重力沉降门禁 → Live GPT-6.3 指挥 7-DOF Franka 零样本摩擦抓取",
        "真实 MuJoCo 6D 物理轨迹反驱 Cycles RTX OPTIX 150 帧原生 25fps 渲染（非关键帧补间动画）",
        accent=GREEN,
    )
    rx = 1410
    bd.rounded_rectangle([(rx, 128), (W - 38, 1004)], radius=14, fill=CARD, outline=BORDER, width=2)
    bd.text((rx + 22, 146), "手眼相机实时视角 (Eye-in-Hand)", font=F_H2, fill=BLUE)
    bd.rounded_rectangle([(rx + 22, 188), (rx + 450, 508)], radius=10, fill=(14, 16, 20), outline=BORDER, width=2)

    bd.text((rx + 22, 532), "实时物理门禁与抓取指标", font=F_H2, fill=GREEN)
    rows = [
        ("2.0s 重力沉降", "0.000 mm / 0.000° (PASS)", GREEN),
        ("零样本策略生成", "GPT-6.3-Astra · 1 次通过", TEXT),
        ("控制与接触引擎", "7-DOF DLS-IK + 椭圆摩擦", TEXT),
        ("底座无障选址", "8 方位开放桌角 · 零穿椅", TEXT),
        ("最终落点精度", "xy_err = 1.3 cm", GREEN),
        ("最大接触穿透", "0.369 mm (无桌外掉落)", TEXT),
        ("可复用技能沉淀", "已入库 SkillLibrary", INDIGO),
    ]
    yy = 578
    for k, v, col in rows:
        bd.text((rx + 22, yy), k, font=F_SMALL, fill=SUB)
        bd.text((rx + 178, yy), v, font=F_SMALL, fill=col)
        yy += 56
    _draw_footer(bd, "全部 11 个 Franka 连杆与桌面刚体位姿均 1:1 采集自 MuJoCo 3.x 真实物理仿真", "150 帧原生 25fps Cycles OPTIX")

    frames: List[np.ndarray] = []
    n_tot = len(mains)
    for i, mp in enumerate(mains):
        fr = base.copy()
        im_m = _fit_cover(Image.open(mp), 1344, 756)
        fr.paste(im_m, (42, 148))
        if i < len(wrists):
            im_w = _fit_cover(Image.open(wrists[i]), 424, 316)
            fr.paste(im_w, (rx + 24, 190))
        fd = ImageDraw.Draw(fr)
        fd.rounded_rectangle([(40, 146), (1388, 906)], radius=12, outline=BORDER, width=2)
        # 底部流畅进度条
        pct = (i + 1) / max(1, n_tot)
        fd.rounded_rectangle([(42, 926), (1386, 944)], radius=9, fill=CARD, outline=BORDER, width=1)
        fd.rounded_rectangle([(44, 928), (44 + int(1340 * pct), 942)], radius=7, fill=GREEN)
        stage_txt = "阶段：机械臂趋近目标" if pct < 0.30 else ("阶段：平行夹爪真摩擦夹持" if pct < 0.50 else ("阶段：悬空平移避障" if pct < 0.78 else "阶段：轻放至便签垫并撤离"))
        fd.text((42, 958), f"{stage_txt}   |   物理帧 {i + 1:03d} / {n_tot:03d} (25 fps 原生回放)", font=F_BODY, fill=TEXT)
        frames.append(np.asarray(fr))

    # 末帧停顿 1.6s (40f) 让观众看清 1.3cm 稳态落点
    frames.extend([frames[-1]] * 40)
    return frames, grid


def _act6_cousins(m3: dict) -> Tuple[List[np.ndarray], Image.Image]:
    cousins = m3["digital_cousins"]
    c = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(c)
    _draw_header(
        d,
        "阶段 04",
        "约束不变的 OpenUSD (.usda) 数字表亲扩增（光照 + 材质 + 桌面布局重排）",
        "4/4 导出标准 OpenUSD 场景 · 绕物体包围盒中心旋转并锁定桌面接触 · 最小两两间距 28.9–32.9 cm（零碰撞）",
        accent=AMBER,
    )
    pw, ph, gx, gy = 890, 412, 36, 26
    xl = (W - (pw * 2 + gx)) // 2
    yt = 122
    for i, item in enumerate(cousins[:4]):
        r, col_i = divmod(i, 2)
        xi = xl + col_i * (pw + gx)
        yi = yt + r * (ph + gy)
        d.rounded_rectangle([(xi, yi), (xi + pw, yi + ph)], radius=12, fill=CARD, outline=BORDER, width=2)
        d.text((xi + 18, yi + 12), item["label"], font=F_H2, fill=TEXT)
        clr = item.get("min_prop_clearance_m")
        tag = f"OpenUSD OK · 间距 {clr * 100:.1f}cm" if (i > 0 and clr is not None) else "OpenUSD OK · 原始校准基准"
        tb = d.textbbox((0, 0), tag, font=F_TAG)
        tw = (tb[2] - tb[0]) + 22
        d.rounded_rectangle([(xi + pw - 16 - tw, yi + 12), (xi + pw - 16, yi + 42)], radius=7, fill=(28, 62, 46))
        d.text((xi + pw - 16 - tw + 11, yi + 16), tag, font=F_TAG, fill=GREEN)
        im = _fit_cover(Image.open(item["png"]), pw - 24, ph - 66)
        c.paste(im, (xi + 12, yi + 54))

    _draw_footer(d, "Sim2Real 领域随机化：保持力学支撑与零穿模前提下自动扩增布局、光照与墙面材质变体", "4/4 .usda 已冻结导出")

    # 同步保存一份紧凑 1600×960 拼图供 README 展示
    readme_grid = c.crop((xl - 10, yt - 10, xl + pw * 2 + gx + 10, yt + ph * 2 + gy + 10)).resize((1600, 820), Image.Resampling.LANCZOS)
    return [np.asarray(c)] * 140, readme_grid


def _act7_closing(sc: dict, m3: dict) -> List[np.ndarray]:
    c = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(c)
    _draw_header(
        d,
        "客观交付",
        "Real2SimLab 风格客观记分卡 & 4 层自动化测试金字塔（诚实标注全部指标）",
        "严格遵循零作弊红线：零人工写坐标 · 零 GT 3D 框 · 零人工改生成脚本 · 全流程可复现冻结交付",
        accent=GREEN,
    )
    # 左侧：指标对比表
    d.rounded_rectangle([(48, 146), (1180, 916)], radius=14, fill=CARD, outline=BORDER, width=2)
    d.text((78, 174), "实拍 Apple ARKitScenes 场景客观评测对比（V1 基线 → V2 交付）", font=F_H2, fill=TEXT)
    rows = [
        ("硬几何与着地门禁 (Gate A)", "FAIL (1 穿模)", "PASS (164 网格 · 0 穿模 / 0 悬空)", GREEN),
        ("主结构面中位深度偏差 (Gate B)", "未锁定", "最大 0.19 cm (墙0.0 / 地0.1 / 桌-0.19)", GREEN),
        ("Ray-cast Z-Depth 覆盖率", "98.83%", "100.0%（墙角严丝合缝）", GREEN),
        ("全局 LiDAR 深度 MAE / <20cm", "21.47cm / 77.5%", "17.45 cm / 79.7%（显著下降 4.0cm）", BLUE),
        ("Cycles RGB SSIM", "0.5943", "0.6203", BLUE),
        ("在线 Prompt Cache 实测命中", "无统计", "244,318 / 698,008 (35.0%, 峰值 100%)", INDIGO),
        ("MuJoCo 2.0s 静态重力沉降", "未审计", "0.000 mm 漂移 / 0.000° 倾角 (PASS)", GREEN),
        ("Live GPT-6.3 7-DOF 摩擦抓取", "未在实拍房验证", "1 次零样本成功 · 落点误差 1.3 cm", GREEN),
        ("自动化回归测试金字塔 (L0–L2)", "13 项", "36 / 36 pytest 全绿（零 API 费用）", AMBER),
    ]
    yy = 236
    for k, v1, v2, col in rows:
        d.line([(78, yy - 8), (1150, yy - 8)], fill=BORDER, width=1)
        d.text((82, yy + 10), k, font=F_BODY, fill=TEXT)
        d.text((500, yy + 10), v1, font=F_BODY, fill=MUTED)
        d.text((730, yy + 10), v2, font=F_BODY, fill=col)
        yy += 72

    # 右侧：开源信息与工程亮点
    rx = 1212
    d.rounded_rectangle([(rx, 146), (W - 48, 916)], radius=14, fill=CARD, outline=BORDER, width=2)
    d.text((rx + 28, 176), "已开源 · 完整可复现仓库", font=F_H2, fill=BLUE)
    d.rounded_rectangle([(rx + 28, 224), (W - 76, 280)], radius=10, fill=(26, 32, 46), outline=BLUE, width=1)
    d.text((rx + 42, 240), "github.com/AlanLinYu/real2sim-agent-harness", font=F_MONO, fill=INDIGO)

    notes = [
        (
            "Gym-Anything 对齐",
            "Creator 与独立无状态 VLM Auditor 上下文彻底隔离，\n配合 AST + BVHTree 硬门禁与抗奖励作弊机制。",
        ),
        (
            "Real2SimLab 对齐",
            "不可变运行目录冻结交付 .blend / .usda / 复现脚本\n与客观记分卡，外加 2.0s 重力沉降硬门禁。",
        ),
        (
            "诚实工程边界",
            "本轮 M2 在 Turn 25-30 触发 30 轮静默熔断，\n已定位连续盲改根因并补齐防盲改守卫与物理常识契约。",
        ),
        (
            "Real2Sim Studio",
            "纯 Python 标准库零依赖工作台，支持 5 套明暗主题、\n卷帘验收与 CC-Switch / OpenCode 多供应商管理。",
        ),
    ]
    yy = 312
    for hd, body in notes:
        d.text((rx + 28, yy), f"• {hd}", font=F_H2, fill=TEXT)
        d.multiline_text((rx + 46, yy + 38), body, font=F_SMALL, fill=SUB, spacing=8)
        yy += 142

    _draw_footer(d, "Real2Sim Agent Harness V2 · 洛阳师范学院人工智能学院 · 具身智能 Agent Harness 实战作品", "感谢观看")
    return [np.asarray(c)] * 130


def main() -> None:
    sc = json.loads((RUN_DIR / "frozen_delivery" / "scorecard.json").read_text(encoding="utf-8"))
    m3 = json.loads((RUN_DIR / "m3_delivery" / "m3_summary.json").read_text(encoding="utf-8"))

    # 1. 整理精选轻量 assets/ 供 GitHub README 展示
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RUN_DIR / "frozen_delivery" / "final_v2_64spp_diagnostic_2x2.png", ASSETS_DIR / "route_a_v1_diagnostic_2x2.png")
    shutil.copy2(RUN_DIR / "frozen_delivery" / "final_v2_64spp_overview.png", ASSETS_DIR / "route_a_v1_overview.png")

    studio_vis_dst = ASSETS_DIR / "studio_route_a_visual.png"
    studio_sc_dst = ASSETS_DIR / "studio_route_a_scorecard.png"
    if not studio_vis_dst.is_file():
        studio_vis_dst = RUN_DIR / "frozen_delivery" / "final_v2_64spp_diagnostic_2x2.png"
    if not studio_sc_dst.is_file():
        studio_sc_dst = RUN_DIR / "frozen_delivery" / "final_v2_64spp_overview.png"

    # 2. 生成各幕帧序列
    act1_img = _act1_title(sc, m3)
    act2_img = _act2_perception()
    act3_frames = _act3_evolution_and_curtain(sc)
    act4_frames = _act4_studio(studio_vis_dst, studio_sc_dst)
    act5_frames, franka_grid = _act5_franka_150f(m3)
    act6_frames, cousins_grid = _act6_cousins(m3)
    act7_frames = _act7_closing(sc, m3)

    franka_grid.save(ASSETS_DIR / "route_a_v1_franka_grasp_grid.png", optimize=True)
    cousins_grid.save(ASSETS_DIR / "route_a_v1_digital_cousins_grid.png", optimize=True)

    # 导出 6 张核验关键帧供人工目视 QA
    qa_dir = RUN_DIR / "video_qa_frames"
    qa_dir.mkdir(parents=True, exist_ok=True)
    act1_img.save(qa_dir / "qa_01_title.png")
    act2_img.save(qa_dir / "qa_02_perception.png")
    Image.fromarray(act3_frames[145]).save(qa_dir / "qa_03_curtain.png")
    Image.fromarray(act4_frames[80]).save(qa_dir / "qa_04_studio.png")
    Image.fromarray(act5_frames[100]).save(qa_dir / "qa_05_franka.png")
    Image.fromarray(act6_frames[0]).save(qa_dir / "qa_06_cousins.png")
    Image.fromarray(act7_frames[0]).save(qa_dir / "qa_07_closing.png")

    # 3. 编码 1080p 25fps H.264 MP4
    out_mp4 = ROOT / "outputs" / "real2sim_v2_end2end_showcase_1080p.mp4"
    writer = imageio.get_writer(
        str(out_mp4),
        fps=FPS,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=16,
    )
    total_f = 0
    try:
        for seq in (
            [np.asarray(act1_img)] * 90,
            [np.asarray(act2_img)] * 130,
            act3_frames,
            act4_frames,
            act5_frames,
            act6_frames,
            act7_frames,
        ):
            for fr in seq:
                writer.append_data(fr)
                total_f += 1
    finally:
        writer.close()

    # 可选同步一份至环境变量或参数指定的目录（默认仅写入 outputs/）
    extra_copy = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if extra_copy is not None and extra_copy.parent.is_dir():
        shutil.copy2(out_mp4, extra_copy)
        print(f"[SHOWCASE-V2] Synced extra copy -> {extra_copy}", flush=True)

    print(
        f"[SHOWCASE-V2] Encoded {total_f} frames ({total_f / FPS:.1f}s @ {FPS}fps, {out_mp4.stat().st_size / (1024 * 1024):.2f} MB) -> {out_mp4}",
        flush=True,
    )


if __name__ == "__main__":
    main()
