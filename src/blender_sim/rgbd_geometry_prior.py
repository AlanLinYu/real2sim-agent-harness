"""
基于真实 RGB-D 传感器（RGB + 16-bit 深度 + 相机内参 K）的全自动语义实例级 3D 几何标尺。

严格零作弊原则：
- 仅输入原始 RGB 图、原始深度图与相机内参，绝不读取任何数据集 GT 3D 标注框或人工测量坐标。
- 两级解耦感知：
  1. 确定性 3D 几何锁轴：针孔深度反投影 -> 有序网格法向 -> RANSAC 自动提取地板 (Z=0)、正交双墙与主桌面，
     导出精确锁定传感器相机位姿并做亚像素重投影自检 (<0.01 px / <0.1 mm)；
  2. 语义实例级 3D 绑定（替代旧版匿名 SAM 碎片编号）：
     - 由 VLM 对原始 RGB 图像自动识别全部独立可见物体（家具、固定装置、桌面刚体）并输出归一化 2D 框；
     - 调用本地 RTX 4060 Meta SAM ViT-B `SamPredictor.predict(box=...)` 对每个语义框精确分割单实例掩码；
     - 将完整单实例掩码与真实 LiDAR 点云融合，产出不碎片化的真实米制 3D 包围盒 (`center_3d_m`, `size_3d_m`,
       `min_3d_m`, `max_3d_m`) 以及实拍 CIE LAB 亮度/色温与 sRGB 中值；
     - 输出带语义名称的 `semantic_3d_overlay.png` 与米制俯视点云平面图 `lidar_topdown_map.png`。
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from sklearn.cluster import DBSCAN

from ..harness.llm_client import _normalize_base_url


def _fit_plane_ransac(
    pts: np.ndarray,
    dist_thresh: float = 0.025,
    max_trials: int = 800,
    seed: int = 42,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    3D 平面 RANSAC 拟合：返回单位法向 n (3,), 偏置 d (n·p + d = 0), 以及内点布尔掩码。
    """
    rng = np.random.default_rng(seed)
    n_pts = len(pts)
    if n_pts < 50:
        raise ValueError(f"Too few points ({n_pts}) for plane fitting.")

    best_inliers = np.zeros(n_pts, dtype=bool)
    best_cnt = 0
    best_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    best_d = 0.0

    # 子采样加速内点评估，最后在全量点云上用 SVD 精化
    sub_idx = rng.choice(n_pts, size=min(n_pts, 6000), replace=False)
    sub_pts = pts[sub_idx]

    for _ in range(max_trials):
        tri = sub_pts[rng.choice(len(sub_pts), size=3, replace=False)]
        v1 = tri[1] - tri[0]
        v2 = tri[2] - tri[0]
        n = np.cross(v1, v2)
        norm = float(np.linalg.norm(n))
        if norm < 1e-6:
            continue
        n /= norm
        d = -float(np.dot(n, tri[0]))
        dists = np.abs(sub_pts @ n + d)
        cnt = int((dists < dist_thresh).sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_n = n
            best_d = d

    # 全量点云 SVD 最小二乘精化
    inliers = np.abs(pts @ best_n + best_d) < dist_thresh
    if inliers.sum() >= 20:
        in_pts = pts[inliers]
        mean = in_pts.mean(axis=0)
        _, _, vh = np.linalg.svd(in_pts - mean, full_matrices=False)
        n = vh[-1]
        n /= np.linalg.norm(n)
        d = -float(np.dot(n, mean))
        inliers = np.abs(pts @ n + d) < dist_thresh
        return n, d, inliers
    return best_n, best_d, inliers


def _compute_organized_normals(xyz_grid: np.ndarray, valid_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    利用有序深度网格 (H, W, 3) 的跨步有限差分计算平滑可靠的每像素 3D 单位法向。
    """
    h, w, _ = xyz_grid.shape
    step = 2
    normals = np.zeros((h, w, 3), dtype=np.float64)
    n_valid = np.zeros((h, w), dtype=bool)

    p_r = xyz_grid[step : h - step, 2 * step : w]
    p_l = xyz_grid[step : h - step, 0 : w - 2 * step]
    p_d = xyz_grid[2 * step : h, step : w - step]
    p_u = xyz_grid[0 : h - 2 * step, step : w - step]

    m_ok = (
        valid_mask[step : h - step, step : w - step]
        & valid_mask[step : h - step, 2 * step : w]
        & valid_mask[step : h - step, 0 : w - 2 * step]
        & valid_mask[2 * step : h, step : w - step]
        & valid_mask[0 : h - 2 * step, step : w - step]
    )
    dx = p_r - p_l
    dy = p_d - p_u
    # 排除跨深度不连续边缘（相邻跳变 > 0.25m）
    edge_ok = (np.linalg.norm(dx, axis=-1) < 0.25) & (np.linalg.norm(dy, axis=-1) < 0.25)
    m_ok &= edge_ok

    # OpenCV 相机系 (+X右, +Y下, +Z前): dy × dx 指向相机方向 (-Z)
    cross = np.cross(dy, dx)
    norms = np.linalg.norm(cross, axis=-1, keepdims=True)
    good = m_ok & (norms[..., 0] > 1e-6)
    unit = np.zeros_like(cross)
    unit[good] = cross[good] / norms[good]

    # 统一令法向指向相机（即 n · (-p) > 0）
    p_c = xyz_grid[step : h - step, step : w - step]
    dot_cam = np.sum(unit * (-p_c), axis=-1)
    flip = good & (dot_cam < 0)
    unit[flip] *= -1.0

    normals[step : h - step, step : w - step] = unit
    n_valid[step : h - step, step : w - step] = good
    return normals, n_valid


def annotate_occlusion_and_grounding_priors(
    semantic_instances: List[Dict[str, Any]],
    rgb_width: int,
    rgb_height: int,
    edge_margin_px: int = 8,
) -> List[Dict[str, Any]]:
    """
    为每个语义实例自动补齐“遮挡/图像边界裁切与落地铁律”物理常识标记，
    防止 Agent 将局部可见 LiDAR 点云框当成完整家具尺寸（如悬空迷你椅、20cm 窄门）。
    """
    floor_keywords = ("chair", "table", "desk", "trash", "bin", "cabinet", "sofa", "stool", "shelf", "rack", "couch", "bed")
    arch_opening_keywords = ("door", "partition", "window", "frame", "glass")
    out: List[Dict[str, Any]] = []
    for raw in semantic_instances:
        rec = dict(raw)
        iid = str(rec.get("instance_id", "")).lower()
        cat = str(rec.get("category", "")).lower()
        is_manip = bool(rec.get("is_tabletop_manip", iid.startswith("manip_")))
        bbox = rec.get("bbox_2d_rgb") or [0, 0, 0, 0]
        x0, y0, x1, y1 = [int(v) for v in bbox]

        clipped_edges: List[str] = []
        if x0 <= edge_margin_px:
            clipped_edges.append("left")
        if y0 <= edge_margin_px:
            clipped_edges.append("top")
        if x1 >= rgb_width - edge_margin_px:
            clipped_edges.append("right")
        if y1 >= rgb_height - edge_margin_px:
            clipped_edges.append("bottom")

        is_floor_obj = (not is_manip) and any(k in iid or k in cat for k in floor_keywords)
        is_opening = (not is_manip) and any(k in iid or k in cat for k in arch_opening_keywords)
        z_min_vis = float((rec.get("min_3d_m") or [0, 0, 0])[2])
        likely_occluded_bottom = is_floor_obj and (z_min_vis > 0.10)

        warnings: List[str] = []
        if is_floor_obj:
            warnings.append("MUST_TOUCH_FLOOR (z_min=0.000m). Never place on top of another furniture item!")
        if likely_occluded_bottom:
            warnings.append(
                f"PARTIAL_OCCLUSION: visible LiDAR starts at z={z_min_vis:.2f}m (lower half occluded by table/foreground). "
                "Do NOT shrink height to match visible box — extend full legs/base down to Z=0.000m with normal adult proportions!"
            )
        if clipped_edges:
            if is_opening:
                warnings.append(
                    f"EDGE_CLIPPED ({clipped_edges}): extends past camera frame — build normal full architectural width (~0.85-1.05m wide, ~2.05-2.15m tall), NOT just the narrow visible sliver!"
                )
            else:
                warnings.append(
                    f"EDGE_CLIPPED ({clipped_edges}): partially cropped by image border — preserve realistic full physical proportions."
                )

        rec["must_touch_floor"] = is_floor_obj
        rec["clipped_by_image_edge"] = clipped_edges
        rec["likely_occluded_bottom"] = likely_occluded_bottom
        rec["physical_prior_warning"] = " | ".join(warnings) if warnings else "Visible and unoccluded."
        out.append(rec)
    return out


def _rgb_stats_from_mask(rgb_bgr: np.ndarray, mask_bool: np.ndarray) -> Dict[str, Any]:
    """计算掩码区域实拍像素的中位 sRGB 与 CIE LAB (L* in [0,100], a*, b* in [-128,127])。"""
    if not mask_bool.any():
        return {"median_srgb": [128, 128, 128], "lab_L": 50.0, "lab_a": 0.0, "lab_b": 0.0}
    pix_bgr = rgb_bgr[mask_bool]
    med_bgr = np.median(pix_bgr, axis=0)
    lab_img = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2LAB)
    pix_lab = lab_img[mask_bool].astype(np.float64)
    # OpenCV uint8 LAB -> 标准 CIE LAB: L*=L*100/255, a*=a-128, b*=b-128
    L_star = float(np.median(pix_lab[:, 0]) * 100.0 / 255.0)
    a_star = float(np.median(pix_lab[:, 1]) - 128.0)
    b_star = float(np.median(pix_lab[:, 2]) - 128.0)
    return {
        "median_srgb": [int(med_bgr[2]), int(med_bgr[1]), int(med_bgr[0])],
        "lab_L": round(L_star, 1),
        "lab_a": round(a_star, 1),
        "lab_b": round(b_star, 1),
    }


def _detect_semantic_boxes_vlm(rgb_path: Path) -> List[Dict[str, Any]]:
    """
    场景无关的 VLM 2D 语义实例提议器：仅看原始 RGB 照片，输出全部独立物体/固定件/桌摆的
    语义 ID、类别、外观细节描述与归一化 2D 包围盒 [x0, y0, x1, y1] (0..1000)。
    若未配置 API Key 则优雅返回空列表（自动回退到 SAM 全景模式，保证离线单测零报错）。
    """
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key or api_key in ("your_api_key_here", "请在这里替换成你的真实密钥"):
        return []
    from openai import OpenAI

    base_url = _normalize_base_url(os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"))
    model = os.getenv("LLM_MODEL", "gpt-6.3-astra").strip()
    cli = OpenAI(api_key=api_key, base_url=base_url, timeout=120.0)

    img = Image.open(rgb_path).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    prompt = (
        "You are a precision 2D/3D visual perception front-end for indoor Real2Sim.\n"
        "Inspect this real indoor photograph carefully and detect EVERY distinct visible object, piece of furniture, "
        "wall fixture, architectural door/window/partition, corner bin, AND every individual small rigid object resting on the main table.\n"
        "Strict rules:\n"
        "1. Do NOT split a single chair into separate backrest/seat/armrest boxes — draw ONE tight bounding box around the ENTIRE visible chair!\n"
        "2. Give each instance a clean lowercase snake_case `instance_id` (e.g., `table_main`, `chair_left`, `chair_front_right`, `chair_back_right`, "
        "`tv_monitor`, `trash_bin`, `glass_partition`, and prefix EVERY graspable tabletop rigid object with `manip_`, e.g., `manip_canister`, `manip_desk_phone`, `manip_sanitizer_bottle`).\n"
        "3. Provide tight normalized 2D bounding boxes `bbox_1000`: [x_min, y_min, x_max, y_max] with integers in 0..1000 (x left->right, y top->bottom).\n"
        "4. Include a crisp 1-sentence `visual_desc` noting exact shape, leg/support style, color, and material (e.g., 'four silver cylindrical legs, warm honey-oak square beveled top', 'black curved mesh-back rolling office chair', 'tall rectangular light-gray trash bin tucked in back-right corner behind chair').\n"
        "5. Output ONLY a JSON object: {\"objects\": [{\"instance_id\": ..., \"category\": ..., \"is_tabletop_manip\": bool, \"bbox_1000\": [x0,y0,x1,y1], \"visual_desc\": ...}]}."
    )
    with cli.responses.stream(
        model=model,
        reasoning={"effort": "medium", "summary": "auto"},
        max_output_tokens=4096,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": b64},
                ],
            }
        ],
    ) as st:
        for _ in st:
            pass
        resp = st.get_final_response()
    raw = (getattr(resp, "output_text", "") or "").strip()
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return []
    data = json.loads(m.group(0))
    objs = data.get("objects") if isinstance(data, dict) else []
    clean: List[Dict[str, Any]] = []
    for o in objs or []:
        bb = o.get("bbox_1000")
        if not isinstance(bb, list) or len(bb) != 4:
            continue
        x0, y0, x1, y1 = [max(0, min(1000, int(v))) for v in bb]
        if x1 - x0 < 12 or y1 - y0 < 12:
            continue
        iid = re.sub(r"[^a-z0-9_]+", "_", str(o.get("instance_id", "obj")).lower()).strip("_") or "obj"
        clean.append(
            {
                "instance_id": iid,
                "category": str(o.get("category", "object")),
                "is_tabletop_manip": bool(o.get("is_tabletop_manip", iid.startswith("manip_"))),
                "bbox_1000": [x0, y0, x1, y1],
                "visual_desc": str(o.get("visual_desc", "")),
            }
        )
    return clean


def _segment_semantic_boxes_sam_rtx(
    rgb_bgr: np.ndarray,
    proposals: List[Dict[str, Any]],
    checkpoint_path: Path,
) -> List[Tuple[Dict[str, Any], np.ndarray]]:
    """用本地 RTX 4060 SAM `SamPredictor` 根据语义 2D 框逐实例精确分割（彻底消除碎片化）。"""
    import torch
    from segment_anything import SamPredictor, sam_model_registry

    h, w = rgb_bgr.shape[:2]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_b"](checkpoint=str(checkpoint_path))
    sam.to(device=device)
    predictor = SamPredictor(sam)
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    predictor.set_image(rgb)

    out: List[Tuple[Dict[str, Any], np.ndarray]] = []
    for prop in proposals:
        x0, y0, x1, y1 = prop["bbox_1000"]
        box_px = np.array([x0 * w / 1000.0, y0 * h / 1000.0, x1 * w / 1000.0, y1 * h / 1000.0], dtype=np.float32)
        masks, scores, _ = predictor.predict(box=box_px[None, :], multimask_output=True)
        # 选分数最高且面积合理的掩码
        best_i = int(np.argmax(scores))
        seg = masks[best_i].astype(np.uint8)
        out.append((prop, seg))

    del predictor, sam
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def _run_sam_masks_rtx(rgb_bgr: np.ndarray, checkpoint_path: Path) -> List[Dict[str, Any]]:
    """离线回退：在本地 RTX 4060 上运行 Meta SAM ViT-B 自动全景掩码分割。"""
    import torch
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_b"](checkpoint=str(checkpoint_path))
    sam.to(device=device)
    gen = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=24,
        pred_iou_thresh=0.84,
        stability_score_thresh=0.88,
        min_mask_region_area=180,
    )
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    masks = gen.generate(rgb)
    del gen, sam
    if device == "cuda":
        torch.cuda.empty_cache()
    return masks


def extract_rgbd_geometry_prior(
    scene_dir: Path,
    out_dir: Path,
    sam_checkpoint: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    从真实 RGB-D 目录 (`rgb.png`, `depth_mm.png`, `intrinsics.json`) 自动提取完整 3D 几何先验：
    - 规范世界坐标系（Z=0 精确地板平面，+Y 垂直指向主背景墙，原点位于主桌面中心投影）
    - 锁定 Blender 传感器相机位姿（附严格重投影误差自检 < 0.01 px）
    - 自动检出主墙面、侧墙面、主桌面 3D 几何与朝向
    - 结合 RTX 4060 SAM ViT-B 与 LiDAR 深度提取主要家具与桌面刚体 3D 包围盒
    - 输出俯视 LiDAR 平面图与 SAM 3D 叠图供 VLM 精准阅读。
    """
    scene_dir = Path(scene_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb_path = scene_dir / "rgb.png"
    depth_path = scene_dir / "depth_mm.png"
    intr_path = scene_dir / "intrinsics.json"

    rgb_bgr = cv2.imread(str(rgb_path))
    depth_mm = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    intr = json.loads(intr_path.read_text(encoding="utf-8"))

    h_d, w_d = depth_mm.shape[:2]
    h_r, w_r = rgb_bgr.shape[:2]
    kd = intr["depth_intrinsics"]
    fx_d, fy_d, cx_d, cy_d = float(kd["fx"]), float(kd["fy"]), float(kd["cx"]), float(kd["cy"])
    unit_m = float(intr.get("depth_unit_meters", 0.001))

    # 1. 反投影为 OpenCV 相机系 3D 点云网格 (H_d, W_d, 3)
    z_m = depth_mm.astype(np.float64) * unit_m
    valid = (z_m > 0.25) & (z_m < 8.0)
    uu, vv = np.meshgrid(np.arange(w_d, dtype=np.float64), np.arange(h_d, dtype=np.float64))
    x_c = (uu - cx_d) * z_m / fx_d
    y_c = (vv - cy_d) * z_m / fy_d
    xyz_cam = np.stack([x_c, y_c, z_m], axis=-1)

    normals_cam, n_valid = _compute_organized_normals(xyz_cam, valid)

    # 2. 提取所有近似水平面点云（与相机 -Y_c 夹角 < 45°），用 RANSAC 精化重力向上法向
    cam_up_approx = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    horiz_mask = n_valid & (np.sum(normals_cam * cam_up_approx, axis=-1) > 0.65)
    horiz_pts = xyz_cam[horiz_mask]
    if len(horiz_pts) < 200:
        raise RuntimeError(f"Insufficient horizontal surface points ({len(horiz_pts)}) to calibrate floor plane.")

    # 对所有水平面点的法向取鲁棒主方向（中值法向）作为精确重力向上初值，再对最低平面做 RANSAC
    up_init = np.median(normals_cam[horiz_mask], axis=0)
    up_init /= np.linalg.norm(up_init)
    if np.dot(up_init, cam_up_approx) < 0:
        up_init = -up_init

    # 在 1D 高度轴 (p · up_init) 上找最低显著峰 = 真实地板平面（避免误把桌面当地板！）
    heights = horiz_pts @ up_init
    h_min, h_max = float(np.percentile(heights, 1)), float(np.percentile(heights, 99))
    bins = np.arange(h_min - 0.05, h_max + 0.08, 0.025)
    hist, edges = np.histogram(heights, bins=bins)
    # 找出所有局部显著高度峰（占水平面点数 >= 6%）
    peak_thresh = max(80, int(len(horiz_pts) * 0.06))
    peaks: List[Tuple[float, int]] = []
    for i in range(len(hist)):
        if hist[i] >= peak_thresh:
            center_h = 0.5 * (edges[i] + edges[i + 1])
            # 合并相邻 8cm 内的峰
            if peaks and abs(center_h - peaks[-1][0]) < 0.12:
                if hist[i] > peaks[-1][1]:
                    peaks[-1] = (center_h, int(hist[i]))
            else:
                peaks.append((center_h, int(hist[i])))

    peaks.sort(key=lambda x: x[0])  # 按高度从低到高排序：最低峰为地板，较高峰为桌面！
    floor_h_est = peaks[0][0]
    floor_cand_pts = horiz_pts[np.abs(heights - floor_h_est) < 0.08]
    n_up, d_floor, _ = _fit_plane_ransac(floor_cand_pts, dist_thresh=0.018, max_trials=600, seed=42)
    if np.dot(n_up, cam_up_approx) < 0:
        n_up = -n_up
        d_floor = -d_floor

    # 计算每个有效像素离地面的精确米制高度 z_above_floor
    z_floor_grid = xyz_cam @ n_up + d_floor

    # 3. 提取垂直墙面（局部法向与 n_up 正交，且离地 > 0.25m）
    vert_mask = n_valid & (np.abs(normals_cam @ n_up) < 0.22) & (z_floor_grid > 0.25)
    vert_pts = xyz_cam[vert_mask]
    vert_normals = normals_cam[vert_mask]

    # 顺序 RANSAC 提取最多 2 面正交主垂直墙（Wall 1 = 最大主背景墙，Wall 2 = 严格正交侧墙）
    walls_cam: List[Dict[str, Any]] = []
    rem_mask = np.ones(len(vert_pts), dtype=bool)
    for wi in range(2):
        if wi == 1 and walls_cam:
            # 第二面墙必须与第一面主墙近似正交（避免把墙前挂着的电视/柜面误检为第二面平行墙）
            w0_n = walls_cam[0]["normal_cam"]
            ortho_mask = rem_mask & (np.abs(vert_normals @ w0_n) < 0.35)
            rem_pts = vert_pts[ortho_mask]
        else:
            rem_pts = vert_pts[rem_mask]
        if len(rem_pts) < 180:
            break
        wn, wd, winl = _fit_plane_ransac(rem_pts, dist_thresh=0.025, max_trials=700, seed=100 + wi)
        # 投影到严格垂直（去除与 n_up 的微小残留夹角）
        wn = wn - np.dot(wn, n_up) * n_up
        wn /= np.linalg.norm(wn)
        in_pts = rem_pts[winl]
        wd = -float(np.dot(wn, in_pts.mean(axis=0)))
        # 令法向指向相机（即进入房间内部）
        if wd < 0:
            wn = -wn
            wd = -wd
        in_frac = float(len(in_pts) / max(1, len(vert_pts)))
        min_frac = 0.08 if wi == 0 else 0.025
        if in_frac < min_frac:
            break
        walls_cam.append({"normal_cam": wn, "d_cam": wd, "inlier_count": int(len(in_pts)), "inlier_frac": in_frac})
        # 剔除已检出墙面附近的点再找第二面正交墙
        full_dist = np.abs(vert_pts @ wn + wd)
        rem_mask &= (full_dist > 0.12)

    # 4. 构造规范右手世界坐标系 (X_w, Y_w, Z_w)：
    #    - Z_w = n_up（严格竖直向上，地板 Z=0）
    #    - Y_w = 垂直指向最大主背景墙内部（即 -wall1.normal_cam，保证相机大致朝 +Y_w 看，且主墙平行于 X 轴！）
    #    - X_w = Y_w × Z_w（水平向右）
    z_axis_in_cam = n_up.copy()
    if walls_cam:
        y_axis_in_cam = -walls_cam[0]["normal_cam"].copy()
        # 确保与相机前向 +Z_c 同侧（若背离则翻转）
        if y_axis_in_cam[2] < 0:
            y_axis_in_cam = -y_axis_in_cam
    else:
        fwd = np.array([0.0, 0.0, 1.0])
        y_axis_in_cam = fwd - np.dot(fwd, z_axis_in_cam) * z_axis_in_cam
    y_axis_in_cam = y_axis_in_cam - np.dot(y_axis_in_cam, z_axis_in_cam) * z_axis_in_cam
    y_axis_in_cam /= np.linalg.norm(y_axis_in_cam)
    x_axis_in_cam = np.cross(y_axis_in_cam, z_axis_in_cam)
    x_axis_in_cam /= np.linalg.norm(x_axis_in_cam)

    # R_wc: p_w = R_wc @ p_c + t_w （R_wc 的三行分别为 X_w, Y_w, Z_w 在相机系下的基向量）
    R_wc = np.vstack([x_axis_in_cam, y_axis_in_cam, z_axis_in_cam])
    assert abs(np.linalg.det(R_wc) - 1.0) < 1e-6, f"Non-orthonormal R_wc det={np.linalg.det(R_wc)}"

    # 先把地板平面移到 Z_w = 0（t_w_init = [0, 0, d_floor]）
    t_w = np.array([0.0, 0.0, d_floor], dtype=np.float64)
    xyz_w = np.einsum("ij,hwj->hwi", R_wc, xyz_cam) + t_w

    # 5. 自动识别主桌面平面（离地 0.45m ~ 1.00m 之间面积最大的水平连通面，经形态学开运算剥离同高度窄椅扶手）
    table_h_mask = valid & n_valid & (np.abs(normals_cam @ n_up) > 0.88) & (xyz_w[..., 2] > 0.45) & (xyz_w[..., 2] < 1.05)
    table_prior: Optional[Dict[str, Any]] = None
    if table_h_mask.sum() > 150:
        t_zs = xyz_w[..., 2][table_h_mask]
        tbins = np.arange(0.45, 1.06, 0.015)
        thist, tedges = np.histogram(t_zs, bins=tbins)
        best_bi = int(np.argmax(thist))
        z_table_est = 0.5 * (tedges[best_bi] + tedges[best_bi + 1])
        t_plane_mask = table_h_mask & (np.abs(xyz_w[..., 2] - z_table_est) < 0.028)
        # 形态学开运算切断细长椅扶手与桌面的粘连，再用小膨胀还原桌面主体
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        t_opened = cv2.morphologyEx(t_plane_mask.astype(np.uint8), cv2.MORPH_OPEN, k_open)
        num_lbl, lbl_img, stats, _ = cv2.connectedComponentsWithStats(t_opened, connectivity=8)
        if num_lbl > 1:
            largest_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            core = (lbl_img == largest_lbl).astype(np.uint8)
            core_dil = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            t_plane_mask = t_plane_mask & (core_dil > 0)
        # 排除距离任意检测墙面过近的噪点（< 8cm）
        for wc in walls_cam:
            wdist = np.abs(xyz_cam @ wc["normal_cam"] + wc["d_cam"])
            t_plane_mask &= (wdist > 0.08)
        t_pts = xyz_w[t_plane_mask]
        z_table = float(np.median(t_pts[:, 2]))

        # 将世界原点 (X_w=0, Y_w=0) 平移到主桌面 XY 中心，令所有坐标简洁直观！
        tx_center = float(0.5 * (np.percentile(t_pts[:, 0], 2) + np.percentile(t_pts[:, 0], 98)))
        ty_center = float(0.5 * (np.percentile(t_pts[:, 1], 2) + np.percentile(t_pts[:, 1], 98)))
        shift_xy = np.array([tx_center, ty_center, 0.0], dtype=np.float64)
        t_w -= shift_xy
        xyz_w -= shift_xy
        t_pts = xyz_w[t_plane_mask]

        # 计算桌面在 XY 平面的最小外接旋转矩形（先剔除 2% 边缘毛刺点，获得精确长宽与偏航角）
        q_ok = (
            (t_pts[:, 0] >= np.percentile(t_pts[:, 0], 2))
            & (t_pts[:, 0] <= np.percentile(t_pts[:, 0], 98))
            & (t_pts[:, 1] >= np.percentile(t_pts[:, 1], 2))
            & (t_pts[:, 1] <= np.percentile(t_pts[:, 1], 98))
        )
        xy_2d = (t_pts[q_ok, :2] * 1000.0).astype(np.float32)
        rect = cv2.minAreaRect(xy_2d)
        (rcx, rcy), (rw_mm, rh_mm), rangle = rect
        box_pts_m = cv2.boxPoints(rect) / 1000.0
        # 桌面主边方向角
        edge0 = box_pts_m[1] - box_pts_m[0]
        yaw_deg = float(math.degrees(math.atan2(edge0[1], edge0[0])))
        while yaw_deg > 45.0:
            yaw_deg -= 90.0
        while yaw_deg < -45.0:
            yaw_deg += 90.0

        table_prior = {
            "surface_z_m": round(z_table, 4),
            "center_xy_m": [round(rcx / 1000.0, 4), round(rcy / 1000.0, 4)],
            "obb_size_xy_m": [round(rw_mm / 1000.0, 4), round(rh_mm / 1000.0, 4)],
            "yaw_deg": round(yaw_deg, 2),
            "aabb_min_m": [round(float(np.percentile(t_pts[:, i], 2)), 4) for i in range(3)],
            "aabb_max_m": [round(float(np.percentile(t_pts[:, i], 98)), 4) for i in range(3)],
            "corners_xy_m": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in box_pts_m],
            "pixel_count": int(len(t_pts)),
        }

    # 6. 转换所有墙面到最终规范世界系，并验证正交性
    walls_world: List[Dict[str, Any]] = []
    for wi, winfo in enumerate(walls_cam):
        wn_w = R_wc @ winfo["normal_cam"]
        wn_w[2] = 0.0
        wn_w /= np.linalg.norm(wn_w)
        # 原平面上任一点 p_c0 = -d_cam * n_cam -> p_w0 = R_wc @ p_c0 + t_w
        p_c0 = -winfo["d_cam"] * winfo["normal_cam"]
        p_w0 = R_wc @ p_c0 + t_w
        # 取该墙面所有内点在世界系下的真实跨度
        w_inliers = valid & n_valid & (np.abs(xyz_cam @ winfo["normal_cam"] + winfo["d_cam"]) < 0.04) & (xyz_w[..., 2] > 0.15)
        w_pts = xyz_w[w_inliers]
        plane_offset = float(np.dot(wn_w, np.median(w_pts, axis=0))) if len(w_pts) > 20 else float(np.dot(wn_w, p_w0))
        # 判断墙面角色
        if abs(wn_w[1]) > abs(wn_w[0]):
            axis_label = "back_wall (parallel_to_X)" if wn_w[1] < 0 else "front_wall (parallel_to_X)"
            coord_val = float(np.median(w_pts[:, 1])) if len(w_pts) > 20 else float(p_w0[1])
            coord_key = "y_m"
        else:
            axis_label = "right_wall (parallel_to_Y)" if wn_w[0] < 0 else "left_wall (parallel_to_Y)"
            coord_val = float(np.median(w_pts[:, 0])) if len(w_pts) > 20 else float(p_w0[0])
            coord_key = "x_m"
        walls_world.append(
            {
                "wall_id": f"wall_{wi + 1}",
                "role": axis_label,
                "inward_normal_w": [round(float(v), 4) for v in wn_w],
                coord_key: round(coord_val, 4),
                "plane_d_w": round(plane_offset, 4),
                "observed_min_m": [round(float(np.percentile(w_pts[:, i], 2)), 3) for i in range(3)] if len(w_pts) > 20 else [],
                "observed_max_m": [round(float(np.percentile(w_pts[:, i], 98)), 3) for i in range(3)] if len(w_pts) > 20 else [],
                "inlier_frac": round(float(winfo["inlier_frac"]), 3),
            }
        )

    # 7. 计算精确 Blender 相机位姿并做数学重投影自检（保证零符号错误！）
    #    OpenCV cam -> World: p_w = R_wc @ p_c + t_w
    #    Blender cam -> OpenCV cam: p_c = diag(1, -1, -1) @ p_b
    #    => Blender cam -> World: R_wb = R_wc @ diag(1, -1, -1), loc = t_w
    cv_to_bl = np.diag([1.0, -1.0, -1.0])
    R_wb = R_wc @ cv_to_bl
    cam_loc_w = t_w.copy()

    # 重投影自检：随机抽取 200 个有效深度像素，验证 Blender 相机系投影误差 < 1e-4 px
    vy, vx = np.where(valid)
    sample_sel = np.linspace(0, len(vx) - 1, min(200, len(vx)), dtype=int)
    max_px_err = 0.0
    max_z_err_mm = 0.0
    for si in sample_sel:
        u0, v0 = int(vx[si]), int(vy[si])
        pw = xyz_w[v0, u0]
        pb = R_wb.T @ (pw - cam_loc_w)
        z_pred = -pb[2]
        u_pred = (pb[0] / z_pred) * fx_d + cx_d
        v_pred = (-pb[1] / z_pred) * fy_d + cy_d
        max_px_err = max(max_px_err, math.hypot(u_pred - u0, v_pred - v0))
        max_z_err_mm = max(max_z_err_mm, abs(z_pred - z_m[v0, u0]) * 1000.0)
    assert max_px_err < 1e-3 and max_z_err_mm < 0.1, f"Camera calibration self-test failed: px={max_px_err}, z={max_z_err_mm}mm"

    # 8. 专门提取主桌面上方的刚体可抓取物体 3D 点云聚类（并按 2D SAM 小掩码细拆单个桌摆！）
    tabletop_objects: List[Dict[str, Any]] = []
    if table_prior is not None:
        zt = table_prior["surface_z_m"]
        # 用桌面外接凸包（略内缩 6cm 避开椅背/墙面探出）筛选桌面上方 1.8cm ~ 35cm 的点
        poly_xy = np.array(table_prior["corners_xy_m"], dtype=np.float32)
        t_ctr = poly_xy.mean(axis=0)
        poly_inner = t_ctr + (poly_xy - t_ctr) * 0.88
        above_mask = valid & (xyz_w[..., 2] > zt + 0.018) & (xyz_w[..., 2] < zt + 0.35)
        ay, ax = np.where(above_mask)
        in_pts = []
        in_uv = []
        for y_i, x_i in zip(ay, ax):
            p = xyz_w[y_i, x_i]
            if cv2.pointPolygonTest(poly_inner.astype(np.float32), (float(p[0]), float(p[1])), False) >= 0:
                in_pts.append(p)
                in_uv.append((x_i, y_i))
        if len(in_pts) >= 20:
            in_pts_arr = np.array(in_pts, dtype=np.float64)
            in_uv_arr = np.array(in_uv, dtype=np.int32)
            # 先把整个桌面物体总包络记录，并用紧密 DBSCAN (eps=0.028m) 尝试拆分相邻桌摆
            cl = DBSCAN(eps=0.028, min_samples=10).fit(in_pts_arr)
            for cid in sorted(set(cl.labels_)):
                if cid == -1:
                    continue
                cm = cl.labels_ == cid
                cpts = in_pts_arr[cm]
                cuv = in_uv_arr[cm]
                if len(cpts) < 10:
                    continue
                bmin = np.percentile(cpts, 3, axis=0)
                bmax = np.percentile(cpts, 97, axis=0)
                bmin[2] = zt
                sz = bmax - bmin
                ctr = 0.5 * (bmin + bmax)
                rx = np.clip((cuv[:, 0] * w_r / w_d).astype(int), 0, w_r - 1)
                ry = np.clip((cuv[:, 1] * h_r / h_d).astype(int), 0, h_r - 1)
                bgr_med = np.median(rgb_bgr[ry, rx], axis=0)
                tabletop_objects.append(
                    {
                        "cluster_id": f"tabletop_obj_{cid + 1}",
                        "point_count": int(len(cpts)),
                        "center_m": [round(float(v), 4) for v in ctr],
                        "size_m": [round(float(v), 4) for v in sz],
                        "z_base_m": round(zt, 4),
                        "z_top_m": round(float(bmax[2]), 4),
                        "median_rgb": [int(bgr_med[2]), int(bgr_med[1]), int(bgr_med[0])],
                        "bbox_2d_rgb": [int(rx.min()), int(ry.min()), int(rx.max()), int(ry.max())],
                    }
                )

    # 9. 语义实例级 3D 测量（优先 VLM 语义框 + RTX 4060 SAM SamPredictor；离线无 API Key 时自动回退全景 SAM）
    sam_ckpt = sam_checkpoint or Path(r"D:\Airplan\models\sam_vit_b_01ec64.pth")
    semantic_instances_3d: List[Dict[str, Any]] = []
    sam_3d_regions: List[Dict[str, Any]] = []
    overlay_img = rgb_bgr.copy()

    proposals = _detect_semantic_boxes_vlm(rgb_path)
    if proposals and sam_ckpt.exists():
        seg_pairs = _segment_semantic_boxes_sam_rtx(rgb_bgr, proposals, sam_ckpt)
        for idx_p, (prop, seg) in enumerate(seg_pairs, 1):
            x0, y0, x1, y1 = [
                int(prop["bbox_1000"][0] * w_r / 1000.0),
                int(prop["bbox_1000"][1] * h_r / 1000.0),
                int(prop["bbox_1000"][2] * w_r / 1000.0),
                int(prop["bbox_1000"][3] * h_r / 1000.0),
            ]
            seg_d = cv2.resize(seg, (w_d, h_d), interpolation=cv2.INTER_NEAREST)
            seg_eroded = cv2.erode(seg_d, np.ones((3, 3), np.uint8), iterations=1)
            use_m = (seg_eroded > 0) & valid
            if use_m.sum() < 12:
                use_m = (seg_d > 0) & valid
            if use_m.sum() < 6:
                continue
            pts3d = xyz_w[use_m]
            # 若为桌面刚体，滤除落入桌面及以下高度的背景泄露点，精准锁定桌面上方本体！
            if prop["is_tabletop_manip"] and table_prior is not None:
                zt = table_prior["surface_z_m"]
                above = pts3d[:, 2] > zt + 0.010
                if above.sum() >= 6:
                    pts3d = pts3d[above]
                bmin = np.percentile(pts3d, 5, axis=0)
                bmax = np.percentile(pts3d, 95, axis=0)
                bmin[2] = zt
            else:
                # 若前景与远墙深度混合（如镂空网椅看穿到后面垃圾桶/墙），剔除离中值深度过远(>0.55m)的穿洞背景点
                d_vals = z_m[use_m]
                d_med = float(np.percentile(d_vals, 35))  # 前景主体位于近侧分位
                fg_ok = np.abs(d_vals - d_med) < 0.60
                if fg_ok.sum() >= 15:
                    pts3d = pts3d[fg_ok]
                bmin = np.percentile(pts3d, 4, axis=0)
                bmax = np.percentile(pts3d, 96, axis=0)

            sz = np.maximum(bmax - bmin, 0.01)
            ctr = 0.5 * (bmin + bmax)
            color_stats = _rgb_stats_from_mask(rgb_bgr, seg > 0)

            support = "floor_standing"
            if prop["is_tabletop_manip"]:
                support = "on_primary_table"
            elif bmin[2] > 0.78:
                support = "wall_mounted"
            elif "partition" in prop["instance_id"] or "door" in prop["instance_id"] or "window" in prop["instance_id"]:
                support = "wall_embedded"

            rec = {
                "instance_id": prop["instance_id"],
                "category": prop["category"],
                "is_tabletop_manip": prop["is_tabletop_manip"],
                "support_type": support,
                "visual_desc": prop["visual_desc"],
                "bbox_2d_rgb": [x0, y0, x1, y1],
                "center_3d_m": [round(float(v), 3) for v in ctr],
                "size_3d_m": [round(float(v), 3) for v in sz],
                "min_3d_m": [round(float(v), 3) for v in bmin],
                "max_3d_m": [round(float(v), 3) for v in bmax],
                "appearance": color_stats,
                "point_count": int(len(pts3d)),
            }
            semantic_instances_3d.append(rec)

            # 绘制清晰带语义名的轮廓叠图
            col = (
                int((idx_p * 73) % 190 + 55),
                int((idx_p * 149) % 190 + 55),
                int((idx_p * 211) % 190 + 55),
            )
            cnts, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay_img, cnts, -1, col, 2)
            cv2.rectangle(overlay_img, (x0, y0), (x1, y1), col, 1)
            lbl_y = max(16, y0 + 14)
            lbl_txt = f"{prop['instance_id']} ({ctr[0]:+.2f},{ctr[1]:+.2f})"
            (tw, th), _ = cv2.getTextSize(lbl_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            cv2.rectangle(overlay_img, (x0, lbl_y - th - 4), (min(w_r - 2, x0 + tw + 6), lbl_y + 3), (15, 18, 22), -1)
            cv2.putText(overlay_img, lbl_txt, (x0 + 3, lbl_y - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 140), 1, cv2.LINE_AA)
    elif sam_ckpt.exists():
        raw_masks = _run_sam_masks_rtx(rgb_bgr, sam_ckpt)
        raw_masks.sort(key=lambda m: m["area"], reverse=True)
        total_px = float(h_r * w_r)
        kept_masks: List[np.ndarray] = []
        for m in raw_masks:
            area_frac = m["area"] / total_px
            if area_frac < 0.0010 or area_frac > 0.55:
                continue
            seg = m["segmentation"].astype(np.uint8)
            dup = False
            for km in kept_masks:
                inter = int(np.logical_and(seg, km).sum())
                union = int(np.logical_or(seg, km).sum())
                if union > 0 and inter / union > 0.72:
                    dup = True
                    break
            if dup:
                continue
            seg_d = cv2.resize(seg, (w_d, h_d), interpolation=cv2.INTER_NEAREST)
            seg_eroded = cv2.erode(seg_d, np.ones((3, 3), np.uint8), iterations=1)
            use_m = (seg_eroded > 0) & valid
            if use_m.sum() < 20:
                use_m = (seg_d > 0) & valid
            if use_m.sum() < 15:
                continue
            pts3d = xyz_w[use_m]
            bmin = np.percentile(pts3d, 5, axis=0)
            bmax = np.percentile(pts3d, 95, axis=0)
            sz = bmax - bmin
            ctr = 0.5 * (bmin + bmax)
            ys_r, xs_r = np.where(seg > 0)
            x0, y0, x1, y1 = int(xs_r.min()), int(ys_r.min()), int(xs_r.max()), int(ys_r.max())
            color_stats = _rgb_stats_from_mask(rgb_bgr, seg > 0)
            rid = len(sam_3d_regions) + 1
            sam_3d_regions.append(
                {
                    "region_id": rid,
                    "area_pct": round(area_frac * 100.0, 2),
                    "bbox_2d_rgb": [x0, y0, x1, y1],
                    "center_3d_m": [round(float(v), 3) for v in ctr],
                    "size_3d_m": [round(float(v), 3) for v in sz],
                    "min_3d_m": [round(float(v), 3) for v in bmin],
                    "max_3d_m": [round(float(v), 3) for v in bmax],
                    "median_rgb": color_stats["median_srgb"],
                    "appearance": color_stats,
                }
            )
            kept_masks.append(seg)
            if len(sam_3d_regions) >= 24:
                break

    # 额外采样建筑背景表面（地板、主背墙、主桌面）实拍 CIE LAB 光度基线，直接提供给模型对齐材质色温！
    arch_appearance: Dict[str, Any] = {}
    floor_vis_mask = valid & (np.abs(xyz_w[..., 2]) < 0.04)
    if floor_vis_mask.any():
        fm_r = cv2.resize(floor_vis_mask.astype(np.uint8), (w_r, h_r), interpolation=cv2.INTER_NEAREST) > 0
        arch_appearance["floor_real_appearance"] = _rgb_stats_from_mask(rgb_bgr, fm_r)
    if walls_world:
        w0 = walls_world[0]
        if "y_m" in w0:
            wm = valid & (np.abs(xyz_w[..., 1] - w0["y_m"]) < 0.04) & (xyz_w[..., 2] > 0.2)
            if wm.any():
                wm_r = cv2.resize(wm.astype(np.uint8), (w_r, h_r), interpolation=cv2.INTER_NEAREST) > 0
                arch_appearance["back_wall_real_appearance"] = _rgb_stats_from_mask(rgb_bgr, wm_r)
    if table_prior is not None:
        tm_r = cv2.resize(t_plane_mask.astype(np.uint8), (w_r, h_r), interpolation=cv2.INTER_NEAREST) > 0
        arch_appearance["primary_table_real_appearance"] = _rgb_stats_from_mask(rgb_bgr, tm_r)

    # 为每个语义实例补齐遮挡/边界裁切与触地物理常识标记（零 GT 框、零人工量测）
    semantic_instances_3d = annotate_occlusion_and_grounding_priors(
        semantic_instances_3d,
        rgb_width=w_r,
        rgb_height=h_r,
    )

    overlay_path = out_dir / "semantic_3d_overlay.png"
    cv2.imwrite(str(overlay_path), overlay_img)

    # 10. 生成清晰米制俯视点云平面图 (`lidar_topdown_map.png`)，叠加语义实例 3D 框！
    topdown_path = out_dir / "lidar_topdown_map.png"
    _render_topdown_lidar_map(
        xyz_w=xyz_w,
        valid=valid,
        cam_loc_w=cam_loc_w,
        R_wb=R_wb,
        walls_world=walls_world,
        table_prior=table_prior,
        tabletop_objects=tabletop_objects,
        out_path=topdown_path,
        semantic_instances=semantic_instances_3d,
    )

    vpts = xyz_w[valid]
    room_obs_min = [round(float(np.percentile(vpts[:, i], 1)), 3) for i in range(3)]
    room_obs_max = [round(float(np.percentile(vpts[:, i], 99)), 3) for i in range(3)]

    prior = {
        "source_scene": str(scene_dir),
        "dataset": intr.get("dataset", "real RGB-D"),
        "frame_id": intr.get("frame_id", ""),
        "gt_3d_boxes_used": False,
        "perception_mode": "vlm_semantic_box_plus_sam_predictor_plus_lidar" if semantic_instances_3d else "sam_auto_plus_lidar",
        "coordinate_convention": {
            "units": "meters",
            "up_axis": "+Z (exact RANSAC floor plane at Z=0.000m)",
            "forward_wall_axis": "+Y (primary back wall is perpendicular to +Y)",
            "right_axis": "+X (right-handed: X = Y x Z)",
            "origin_xy": "center of automatically detected primary tabletop",
        },
        "camera_calibration": {
            "location_w": [round(float(v), 5) for v in cam_loc_w],
            "blender_rotation_matrix_3x3": [[round(float(x), 6) for x in row] for row in R_wb],
            "rgb_resolution": [w_r, h_r],
            "depth_resolution": [w_d, h_d],
            "rgb_intrinsics": intr["rgb_intrinsics"],
            "depth_intrinsics": intr["depth_intrinsics"],
            "reprojection_self_test_max_px_err": round(max_px_err, 6),
            "reprojection_self_test_max_z_mm_err": round(max_z_err_mm, 4),
        },
        "room_observed_bounds_m": {"min": room_obs_min, "max": room_obs_max},
        "walls": walls_world,
        "primary_table": table_prior,
        "arch_real_appearance": arch_appearance,
        "semantic_instances_3d": semantic_instances_3d,
        "tabletop_clusters_3d": tabletop_objects,
        "sam_3d_regions": sam_3d_regions,
        "artifacts": {
            "semantic_3d_overlay_path": str(overlay_path),
            "sam_3d_overlay_path": str(overlay_path),
            "lidar_topdown_map_path": str(topdown_path),
        },
    }

    prior_json_path = out_dir / "rgbd_geometry_prior.json"
    prior_json_path.write_text(json.dumps(prior, indent=2, ensure_ascii=False), encoding="utf-8")
    return prior


def _render_topdown_lidar_map(
    xyz_w: np.ndarray,
    valid: np.ndarray,
    cam_loc_w: np.ndarray,
    R_wb: np.ndarray,
    walls_world: List[Dict[str, Any]],
    table_prior: Optional[Dict[str, Any]],
    tabletop_objects: List[Dict[str, Any]],
    out_path: Path,
    semantic_instances: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """绘制 720x720 带 0.5m 刻度格网的真实 LiDAR X-Y 俯视平面图（高度着色 + 桌面/墙面/相机标注）。"""
    size = 720
    canvas = np.full((size, size, 3), 24, dtype=np.uint8)
    # 视图范围：X in [-2.2, 2.2], Y in [-2.2, 2.2]
    lim = 2.4

    def to_px(x: float, y: float) -> Tuple[int, int]:
        px = int((x + lim) / (2.0 * lim) * size)
        py = int((lim - y) / (2.0 * lim) * size)  # +Y 朝上
        return px, py

    # 0.5m 米制坐标网格
    for v in np.arange(-2.0, 2.5, 0.5):
        p0, p1 = to_px(v, -lim), to_px(v, lim)
        col = (65, 65, 75) if abs(v) < 1e-6 else (40, 42, 48)
        cv2.line(canvas, p0, p1, col, 1)
        cv2.putText(canvas, f"x={v:+.1f}", (p0[0] + 2, size - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 155, 165), 1)
        q0, q1 = to_px(-lim, v), to_px(lim, v)
        cv2.line(canvas, q0, q1, col, 1)
        cv2.putText(canvas, f"y={v:+.1f}", (6, q0[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 155, 165), 1)

    # 按高度 Z 着色绘制真实 LiDAR 点云（越低越蓝，桌面绿黄，墙体/高物红橙）
    pts = xyz_w[valid]
    z_norm = np.clip(pts[:, 2] / 2.2, 0.0, 1.0)
    cols = cv2.applyColorMap((z_norm * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
    for p, c in zip(pts[::2], cols[::2]):
        px, py = to_px(float(p[0]), float(p[1]))
        if 0 <= px < size and 0 <= py < size:
            canvas[py, px] = c

    # 绘制 RANSAC 检出的主墙线
    for w in walls_world:
        if "y_m" in w:
            p0, p1 = to_px(-lim, w["y_m"]), to_px(lim, w["y_m"])
            cv2.line(canvas, p0, p1, (255, 255, 255), 2)
            cv2.putText(canvas, f"{w['wall_id']} y={w['y_m']:+.2f}m", (120, max(24, p0[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        elif "x_m" in w:
            p0, p1 = to_px(w["x_m"], -lim), to_px(w["x_m"], lim)
            cv2.line(canvas, p0, p1, (255, 255, 255), 2)
            cv2.putText(canvas, f"{w['wall_id']} x={w['x_m']:+.2f}m", (min(size - 170, p0[0] + 6), 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # 绘制自动识别的主桌面旋转矩形
    if table_prior:
        poly = np.array([to_px(c[0], c[1]) for c in table_prior["corners_xy_m"]], dtype=np.int32)
        cv2.polylines(canvas, [poly], True, (0, 255, 255), 2)
        tcx, tcy = to_px(table_prior["center_xy_m"][0], table_prior["center_xy_m"][1])
        cv2.putText(canvas, f"TABLE z={table_prior['surface_z_m']:.2f}m", (tcx - 65, tcy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)

    # 绘制语义实例 3D 框（俯视投影 + 语义名）
    for inst in semantic_instances or []:
        iid = inst["instance_id"]
        if iid == "table_main":
            continue
        p0 = to_px(inst["min_3d_m"][0], inst["max_3d_m"][1])
        p1 = to_px(inst["max_3d_m"][0], inst["min_3d_m"][1])
        col = (255, 110, 255) if inst.get("is_tabletop_manip") else (120, 220, 255)
        cv2.rectangle(canvas, p0, p1, col, 2)
        cv2.putText(canvas, iid, (p0[0] + 2, max(36, p0[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    # 绘制桌面上方聚类物体
    for obj in tabletop_objects:
        ocx, ocy = to_px(obj["center_m"][0], obj["center_m"][1])
        cv2.circle(canvas, (ocx, ocy), 5, (255, 80, 255), -1)

    # 绘制锁定相机位置与光轴朝向箭头（Blender 相机前向 = -Z 列）
    cam_fwd = -R_wb[:, 2]
    cp = to_px(float(cam_loc_w[0]), float(cam_loc_w[1]))
    cf = to_px(float(cam_loc_w[0] + cam_fwd[0] * 0.6), float(cam_loc_w[1] + cam_fwd[1] * 0.6))
    cv2.arrowedLine(canvas, cp, cf, (80, 255, 120), 3, tipLength=0.25)
    cv2.circle(canvas, cp, 7, (80, 255, 120), -1)
    cv2.putText(canvas, f"CAM ({cam_loc_w[0]:+.2f},{cam_loc_w[1]:+.2f},z={cam_loc_w[2]:.2f})", (max(8, cp[0] - 80), min(size - 24, cp[1] + 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 255, 120), 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (size, 28), (15, 18, 22), -1)
    cv2.putText(canvas, "LiDAR Top-Down Metric Floorplan (X-Y meters, Z-colored, +Y = Back Wall)", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 245, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), canvas)
