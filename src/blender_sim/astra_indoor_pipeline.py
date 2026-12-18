"""
GPT-6.3-Astra × Blender 4.2 LTS Real-Photo Indoor Scene Reconstruction Pipeline.

True closed-loop Visual Self-Critique Real2Sim:
  1. Perception Prior: Runs Meta SAM ViT-B (RTX 4060 CUDA) AutomaticMaskGenerator on a real indoor
     photograph to extract major object regions, normalized spatial boxes, and dominant colors.
  2. Iter 1 (Initial Reconstruction): Feeds Real Photo + SAM Mask Visualization + Spatial Prior JSON
     to live `gpt-6.3-astra`, which writes a modular Blender 4.2 `bpy` Python script.
  3. Safety & 3D Audit: Static AST whitelist audit -> headless Blender 4.2 Cycles RTX GPU render
     -> 3D geometry audit (floor contact, bounding boxes, camera visibility) -> OpenUSD (.usda) export.
  4. Iter 2 & Iter 3 (Visual Self-Critique Loop): Feeds [Real Photo + Side-by-Side Current Render +
     Objective Visual Alignment Metrics + 3D Geometry Audit + Previous bpy Script] back to `gpt-6.3-astra`.
     The agent critiques spatial/proportion/material/lighting discrepancies and iteratively refines the
     3D Blender scene until converging on a faithful photorealistic twin.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..harness.llm_client import _normalize_base_url
from .blender_runner import BlenderRunResult, run_blender_scene_script


DEFAULT_SAM_CKPT = Path(r"D:\Airplan\models\sam_vit_b_01ec64.pth")


BLENDER_SYSTEM_PROMPT = """You are an elite 3D Environment Artist & Robotics Real2Sim Engineer operating Blender 4.2 LTS purely via Python (`bpy` and `bmesh`).
Your goal is to reconstruct the given REAL indoor photograph as a faithful, physically grounded, photorealistic 3D Blender scene suitable for embodied AI simulation and OpenUSD export.

STRICT BLENDER 4.2 TECHNICAL RULES (MUST FOLLOW TO PREVENT ERRORS):
1. Allowed imports ONLY: `bpy`, `bmesh`, `math`, `mathutils`, `random`, `colorsys`. NEVER import `os`, `sys`, `subprocess`, `pathlib`, or call `open()`/`eval()`/`exec()`.
2. NEVER call `bpy.ops.wm.read_factory_settings()`, `bpy.ops.render.render()`, `bpy.ops.wm.save_as_mainfile()`, or `bpy.ops.wm.usd_export()` — the Harness handles scene reset, RTX Cycles rendering, 3D auditing, and OpenUSD export automatically after your script runs!
3. Blender 4.2 Principled BSDF socket names:
   - Use `'Base Color'`, `'Metallic'`, `'Roughness'`, `'IOR'`, `'Specular IOR Level'`, `'Coat Weight'`, `'Transmission Weight'`, `'Emission Color'`, `'Emission Strength'`.
   - NEVER use deprecated Blender 3.x socket names like `'Specular'`, `'Subsurface'`, `'Emission'`, `'Clearcoat'`, `'Transmission'`, or `bsdf.inputs['Specular']`!
   - NEVER use `use_auto_smooth` on meshes (removed in Blender 4.2!). Use `bpy.ops.object.shade_smooth()` or bevel modifiers instead.
4. Coordinate system & Physical Grounding (CRITICAL FOR REAL2SIM):
   - Floor top surface MUST lie exactly at `z = 0.0` (so a floor slab of thickness 0.1m has center `z = -0.05`).
   - EVERY floor-standing furniture piece (desk legs, chair legs, sofa base, cabinet, coffee table, rug, floor lamp, planter) MUST rest cleanly at `z = 0.0` with ZERO floating gaps and ZERO sinking into the floor!
   - EVERY tabletop item (laptop, monitor, lamp, mug, books, vase) MUST rest cleanly on top of its supporting surface (`z_min = surface_top_z`).
5. High-Craft 3D Modeling Quality (NOT crude single boxes!):
   - Build composite multi-part furniture: desk with distinct tabletop + chamfered bevels + legs/drawer pedestal; chair with backrest, seat cushion, frame/legs; sofa with seat cushions, backrests, armrests, throw pillows; window with recessed frame, mullions, glass, and bright outdoor light portal; framed wall art; potted plants with pot + soil + curved stems/leaves; rug with subtle thickness.
   - Use rich procedural PBR materials with `ShaderNodeTexNoise` / `ShaderNodeTexWave` -> `ShaderNodeBump` for realistic wood grain, plaster walls, woven fabric, brushed metal, ceramic, and matte plastics.
   - Match the REAL PHOTO's exact camera perspective, field of view (`cam.data.lens` typically 26–38 mm), left-to-right object layout, relative scales, wall colors, floor tone, and key light direction!
   - Keep the wall behind the camera open (or positioned well behind `cam.location`) so the camera view is NEVER blocked by a back wall!
   - Set `bpy.context.scene.camera = cam_obj` at the end.
6. Output a single valid JSON object with keys:
   - `"critique"`: (string) For Iter 1, your spatial & visual layout plan; for Iter 2+, a sharp list of 4–6 concrete visual discrepancies you observed between the real photo and your previous render, and exactly how you are fixing each one.
   - `"bpy_code"`: (string) Complete, self-contained, executable Blender 4.2 Python script.
"""


def _encode_image_b64(img_path: Path, max_side: int = 960) -> Tuple[str, str]:
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        s = max_side / float(max(w, h))
        img = img.resize((int(w * s), int(h * s)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"


def compute_visual_alignment_metrics(real_img_path: Path, render_img_path: Path) -> Dict[str, float]:
    """
    Compute objective, model-free visual similarity metrics between real photograph and Blender render:
      - edge_ssim: Structural similarity on luminance/edges (layout & geometry alignment)
      - color_hist_corr: Perceptual CIE-Lab histogram correlation (material & lighting palette match)
      - spatial_grid_corr: 4x4 spatial grid Lab patch cosine similarity (left/right/top/bottom placement match)
      - overall_score: Weighted composite score in [0, 100]
    """
    im_r = cv2.imread(str(real_img_path))
    im_s = cv2.imread(str(render_img_path))
    if im_r is None or im_s is None:
        return {"ssim": 0.0, "color_corr": 0.0, "spatial_grid": 0.0, "overall_score": 0.0}

    W, H = 640, 360
    im_r = cv2.resize(im_r, (W, H), interpolation=cv2.INTER_AREA)
    im_s = cv2.resize(im_s, (W, H), interpolation=cv2.INTER_AREA)

    # 1. Standard Windowed Luminance SSIM
    gr = cv2.cvtColor(im_r, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gs = cv2.cvtColor(im_s, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_r = cv2.GaussianBlur(gr, (11, 11), 1.5)
    mu_s = cv2.GaussianBlur(gs, (11, 11), 1.5)
    sig_r2 = cv2.GaussianBlur(gr * gr, (11, 11), 1.5) - mu_r * mu_r
    sig_s2 = cv2.GaussianBlur(gs * gs, (11, 11), 1.5) - mu_s * mu_s
    sig_rs = cv2.GaussianBlur(gr * gs, (11, 11), 1.5) - mu_r * mu_s
    ssim_map = ((2 * mu_r * mu_s + c1) * (2 * sig_rs + c2)) / (
        (mu_r * mu_r + mu_s * mu_s + c1) * (sig_r2 + sig_s2 + c2) + 1e-8
    )
    ssim_val = float(np.clip(np.mean(ssim_map), 0.0, 1.0))

    # 2. Perceptual CIE-Lab Color Palette Similarity
    lab_r = cv2.cvtColor(im_r, cv2.COLOR_BGR2LAB)
    lab_s = cv2.cvtColor(im_s, cv2.COLOR_BGR2LAB)
    hist_corrs = []
    for ch in range(3):
        hr = cv2.calcHist([lab_r], [ch], None, [32], [0, 256])
        hs = cv2.calcHist([lab_s], [ch], None, [32], [0, 256])
        cv2.normalize(hr, hr)
        cv2.normalize(hs, hs)
        hist_corrs.append(max(0.0, float(cv2.compareHist(hr, hs, cv2.HISTCMP_CORREL))))
    color_corr = float(np.mean(hist_corrs))

    # 3. 4x4 Spatial Patch Layout Consistency (measures whether furniture & walls sit in the same image regions)
    grid_r = cv2.resize(lab_r.astype(np.float32), (8, 5), interpolation=cv2.INTER_AREA).flatten()
    grid_s = cv2.resize(lab_s.astype(np.float32), (8, 5), interpolation=cv2.INTER_AREA).flatten()
    # Subtract mean per image so brightness shift doesn't dominate spatial correlation
    gr_n = grid_r - grid_r.mean()
    gs_n = grid_s - grid_s.mean()
    spatial_corr = float(
        np.clip(
            np.dot(gr_n, gs_n) / (np.linalg.norm(gr_n) * np.linalg.norm(gs_n) + 1e-8),
            0.0,
            1.0,
        )
    )

    overall = (0.35 * ssim_val + 0.30 * color_corr + 0.35 * spatial_corr) * 100.0
    return {
        "ssim": round(ssim_val, 4),
        "color_corr": round(color_corr, 4),
        "spatial_grid": round(spatial_corr, 4),
        "overall_score": round(overall, 1),
    }


def make_side_by_side_comparison(
    real_img_path: Path, render_img_path: Path, out_path: Path, iter_idx: int, score: float
) -> Path:
    im_r = Image.open(real_img_path).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)
    im_s = Image.open(render_img_path).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (1300, 404), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    draw.text((14, 10), "TARGET REAL PHOTOGRAPH", font=font, fill=(56, 189, 248))
    draw.text((666, 10), f"BLENDER RECONSTRUCTION (ITER {iter_idx}) | ALIGNMENT={score:.1f}/100", font=font, fill=(52, 211, 153))
    canvas.paste(im_r, (8, 38))
    canvas.paste(im_s, (652, 38))
    canvas.save(out_path)
    return out_path


class AstraBlenderIndoorPipeline:
    """End-to-end Real Photo -> Meta SAM ViT-B (CUDA) -> GPT-6.3-Astra -> Blender 4.2 Visual Critique Loop."""

    def __init__(
        self,
        sam_checkpoint: Path = DEFAULT_SAM_CKPT,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        self.sam_checkpoint = sam_checkpoint
        self.model = model or os.getenv("LLM_MODEL", "gpt-6.3-astra")
        self.base_url = _normalize_base_url(base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"))
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.reasoning_effort = os.getenv("LLM_REASONING_EFFORT", "").strip()
        if not self.api_key or self.api_key in ("your_api_key_here", "请在这里替换成你的真实密钥"):
            raise ValueError("LLM_API_KEY is missing in .env; live Astra API is required for Blender reconstruction.")

        from openai import OpenAI

        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=600.0, max_retries=0)

    def extract_sam_indoor_prior(self, real_photo_path: Path, out_dir: Path) -> Dict[str, Any]:
        """Run genuine Meta SAM ViT-B AutomaticMaskGenerator on RTX 4060 CUDA over the real indoor photo."""
        out_dir.mkdir(parents=True, exist_ok=True)
        bgr = cv2.imread(str(real_photo_path))
        if bgr is None:
            raise FileNotFoundError(f"Cannot read indoor photo: {real_photo_path}")
        # Standardize aspect ratio to crisp 1280x720 (16:9) for exact camera matching with Blender
        bgr_169 = self._center_crop_16x9(bgr, 1280, 720)
        std_photo = out_dir / "real_indoor_16x9.jpg"
        cv2.imwrite(str(std_photo), bgr_169, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        rgb_sam = cv2.cvtColor(cv2.resize(bgr_169, (960, 540)), cv2.COLOR_BGR2RGB)
        H, W, _ = rgb_sam.shape

        import torch
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

        device = "cuda" if torch.cuda.is_available() else "cpu"
        t0 = time.perf_counter()
        sam = sam_model_registry["vit_b"](checkpoint=str(self.sam_checkpoint)).to(device)
        sam.eval()
        mask_gen = SamAutomaticMaskGenerator(
            sam,
            points_per_side=20,
            pred_iou_thresh=0.86,
            stability_score_thresh=0.90,
            min_mask_region_area=900,
        )
        raw_masks = mask_gen.generate(rgb_sam)
        elapsed = time.perf_counter() - t0

        # Free GPU VRAM cleanly before Cycles GPU rendering!
        del mask_gen
        del sam
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Select top non-redundant semantic regions (area between 0.6% and 55% of image)
        total_px = float(H * W)
        filtered = []
        for m in sorted(raw_masks, key=lambda x: x["area"], reverse=True):
            frac = m["area"] / total_px
            if 0.006 <= frac <= 0.55:
                filtered.append(m)
            if len(filtered) >= 16:
                break

        vis = rgb_sam.astype(np.float32).copy()
        rng = np.random.default_rng(42)
        regions_meta = []
        region_colors = []
        for idx, m in enumerate(filtered, start=1):
            seg = m["segmentation"].astype(bool)
            col = rng.integers(55, 245, size=3).astype(np.float32)
            region_colors.append(col)
            vis[seg] = vis[seg] * 0.56 + col * 0.44

        vis_u8 = np.clip(vis, 0, 255).astype(np.uint8)
        for idx, (m, col) in enumerate(zip(filtered, region_colors), start=1):
            seg = m["segmentation"].astype(bool)
            x, y, bw, bh = m["bbox"]
            cnts, _ = cv2.findContours(seg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis_u8, cnts, -1, [int(c) for c in col], 2)

            mean_rgb = rgb_sam[seg].mean(axis=0).astype(int).tolist()
            cx_n = round((x + bw * 0.5) / W, 3)
            cy_n = round((y + bh * 0.5) / H, 3)
            regions_meta.append(
                {
                    "region_id": idx,
                    "center_norm_xy": [cx_n, cy_n],
                    "bbox_norm_xywh": [round(x / W, 3), round(y / H, 3), round(bw / W, 3), round(bh / H, 3)],
                    "area_pct": round(100.0 * m["area"] / total_px, 2),
                    "mean_rgb": mean_rgb,
                    "sam_iou": round(float(m["predicted_iou"]), 3),
                }
            )
            cv2.putText(
                vis_u8,
                f"R{idx}",
                (int(x + bw * 0.45), int(y + bh * 0.52)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        sam_vis_path = out_dir / "sam_indoor_prior.png"
        Image.fromarray(vis_u8).save(sam_vis_path)
        prior_data = {
            "device": device,
            "sam_elapsed_sec": round(elapsed, 2),
            "total_raw_masks": len(raw_masks),
            "selected_regions": len(regions_meta),
            "mean_sam_iou": round(float(np.mean([r["sam_iou"] for r in regions_meta])), 3) if regions_meta else 0.0,
            "std_photo_path": str(std_photo),
            "sam_vis_path": str(sam_vis_path),
            "regions": regions_meta,
        }
        (out_dir / "sam_prior.json").write_text(json.dumps(prior_data, indent=2), encoding="utf-8")
        return prior_data

    @staticmethod
    def _center_crop_16x9(bgr: np.ndarray, out_w: int = 1280, out_h: int = 720) -> np.ndarray:
        h, w = bgr.shape[:2]
        target_ar = out_w / float(out_h)
        cur_ar = w / float(h)
        if cur_ar > target_ar:
            new_w = int(round(h * target_ar))
            x0 = (w - new_w) // 2
            crop = bgr[:, x0 : x0 + new_w]
        else:
            new_h = int(round(w / target_ar))
            y0 = (h - new_h) // 2
            crop = bgr[y0 : y0 + new_h, :]
        return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)

    def _call_astra(self, user_text: str, image_paths: List[Path]) -> Tuple[str, str, float]:
        content: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
        for p in image_paths:
            if p and p.exists():
                b64, mime = _encode_image_b64(p, max_side=720)
                content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

        messages = [
            {"role": "system", "content": BLENDER_SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "max_completion_tokens": 14000,
        }
        temp_str = os.getenv("LLM_TEMPERATURE", "0.25").strip()
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        elif temp_str:
            kwargs["temperature"] = float(temp_str)

        t0 = time.perf_counter()

        def _consume_stream(call_kwargs: Dict[str, Any]) -> str:
            stream = self._client.chat.completions.create(**call_kwargs)
            chunks: List[str] = []
            n_ev = 0
            first_content = False
            for ev in stream:
                n_ev += 1
                if n_ev == 1:
                    print(f"    [stream] connected ({time.perf_counter()-t0:.1f}s), thinking...", flush=True)
                if not ev.choices:
                    continue
                delta = ev.choices[0].delta
                piece = getattr(delta, "content", None)
                if isinstance(piece, str) and piece:
                    if not first_content:
                        first_content = True
                        print(f"    [stream] first code token at {time.perf_counter()-t0:.1f}s", flush=True)
                    chunks.append(piece)
                    if len(chunks) % 180 == 0:
                        print(f"    [stream] {sum(len(c) for c in chunks)} chars ({time.perf_counter()-t0:.1f}s)", flush=True)
                elif isinstance(piece, list):
                    for part in piece:
                        if isinstance(part, dict) and part.get("text"):
                            chunks.append(str(part["text"]))
            return "".join(chunks)

        try:
            raw = _consume_stream(kwargs)
        except Exception as exc:
            err_l = str(exc).lower()
            if "reasoning_effort" in kwargs and ("reasoning" in err_l or "400" in err_l):
                kwargs.pop("reasoning_effort", None)
                if temp_str:
                    kwargs["temperature"] = float(temp_str)
                raw = _consume_stream(kwargs)
            elif "stream" in err_l:
                kwargs.pop("stream", None)
                resp = self._client.chat.completions.create(**kwargs)
                raw = resp.choices[0].message.content or ""
            else:
                raise
        dt = time.perf_counter() - t0

        critique, code = self._parse_json_code(raw)
        return critique, code, round(dt, 2)

    @staticmethod
    def _parse_json_code(raw: str) -> Tuple[str, str]:
        text = raw.strip()
        # Try JSON extraction
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                if "bpy_code" in obj:
                    return str(obj.get("critique", "")), str(obj["bpy_code"])
            except Exception:
                pass
        # Fallback to fenced python block
        cm = re.search(r"```python\s*(.*?)```", text, re.S)
        if cm:
            pre = text[: cm.start()].strip()
            return pre[:800] or "Visual reconstruction plan generated.", cm.group(1).strip()
        return "Raw Astra Blender script.", text

    def run_closed_loop_reconstruction(
        self,
        real_photo_path: Path,
        out_dir: Path,
        num_iters: int = 3,
        samples_per_iter: int = 44,
    ) -> Dict[str, Any]:
        """Run full SAM -> GPT-6.3-Astra -> Blender 4.2 3-iteration Visual Self-Critique Real2Sim."""
        out_dir.mkdir(parents=True, exist_ok=True)
        print("[Indoor-Real2Sim] Step 1: Running Meta SAM ViT-B (RTX 4060 CUDA) on real indoor photo...")
        sam_prior = self.extract_sam_indoor_prior(real_photo_path, out_dir)
        std_photo = Path(sam_prior["std_photo_path"])
        sam_vis = Path(sam_prior["sam_vis_path"])
        print(
            f"[Indoor-Real2Sim] SAM done in {sam_prior['sam_elapsed_sec']}s on {sam_prior['device']} "
            f"({sam_prior['selected_regions']} regions, mean_iou={sam_prior['mean_sam_iou']})"
        )

        iterations: List[Dict[str, Any]] = []
        prev_code = ""
        prev_render: Optional[Path] = None
        prev_sbs: Optional[Path] = None
        prev_audit: Optional[Dict[str, Any]] = None
        prev_metrics: Optional[Dict[str, float]] = None

        for it in range(1, num_iters + 1):
            iter_dir = out_dir / f"iter_{it}"
            iter_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n[Indoor-Real2Sim] === Iteration {it}/{num_iters} (Live {self.model}) ===")

            if it == 1:
                prompt = (
                    "Reconstruct the FIRST image (real indoor photograph) in Blender 4.2 LTS with high visual fidelity.\n"
                    "The SECOND image is a Meta SAM ViT-B segmentation decomposition showing major structural regions (R1..Rn).\n"
                    f"SAM Spatial Prior JSON:\n{json.dumps(sam_prior['regions'], indent=2)}\n\n"
                    "Carefully study:\n"
                    "1. Room shell geometry (floor material/color, back/side walls, window recess & bright daylight, baseboards, ceiling).\n"
                    "2. Every major furniture piece and its exact position, orientation, and proportions relative to the room.\n"
                    "3. Small realistic props (pillows, lamps, frames, books, plants, rugs, monitors, mugs) that make the room feel authentic.\n"
                    "4. Camera location, eye-level height, orientation, and focal length so the framing closely matches the photograph.\n"
                    "5. Warm/cool lighting balance matching the shadows in the real photo.\n"
                    "Return JSON with keys `critique` (your concise reconstruction plan) and `bpy_code` (complete Blender 4.2 script)."
                )
                imgs = [std_photo, sam_vis]
            else:
                prompt = (
                    f"VISUAL SELF-CRITIQUE ITERATION {it}/{num_iters}.\n"
                    "Image 1 is the TARGET REAL PHOTOGRAPH.\n"
                    f"Image 2 is your PREVIOUS Blender reconstruction (Iter {it - 1}).\n"
                    "Image 3 is the side-by-side comparison.\n\n"
                    f"Objective Visual Alignment Metrics (Iter {it - 1}): {json.dumps(prev_metrics)}\n"
                    f"3D Geometry Audit (Iter {it - 1}): {json.dumps({k: v for k, v in (prev_audit or {}).items() if k != 'top_objects'})}\n\n"
                    "Your PREVIOUS `bpy_code`:\n```python\n"
                    f"{prev_code}\n```\n\n"
                    "TASK: Perform a strict visual self-critique comparing Image 1 (Real Photo) vs Image 2 (Your Render):\n"
                    "1. Fix ANY spatial/positional offsets, camera angle/FOV mismatches, or wrong furniture proportions.\n"
                    "2. Fix ANY floating/sinking objects flagged by the 3D audit.\n"
                    "3. Upgrade materials, colors, procedural textures (wood grain, fabric weave, wall plaster), and lighting/shadow contrast to match the real photo much more closely.\n"
                    "4. Add missing foreground/background details and refine silhouette curves (use bevels, smooth shading, multi-part geometry).\n"
                    "Return JSON with keys `critique` (4-6 concrete bullet points of flaws fixed) and `bpy_code` (full upgraded Blender 4.2 script)."
                )
                imgs = [std_photo, prev_render, prev_sbs] if prev_render and prev_sbs else [std_photo]

            # Up to 2 automatic error-repair attempts if Blender throws a Python exception or AST error
            run_res: Optional[BlenderRunResult] = None
            critique = ""
            code = ""
            llm_sec = 0.0
            repair_attempts = 0
            cur_prompt = prompt

            for sub in range(1, 4):
                critique, code, dt_llm = self._call_astra(cur_prompt, imgs)
                llm_sec += dt_llm
                print(f"  [Astra] Generated {len(code.splitlines())} lines of bpy code in {dt_llm}s (try {sub})")
                run_res = run_blender_scene_script(
                    code,
                    iter_dir,
                    render_width=1280,
                    render_height=720,
                    samples=samples_per_iter,
                    use_cycles=True,
                )
                if run_res.success:
                    break
                repair_attempts += 1
                err_txt = run_res.stderr_tail or "\n".join(run_res.ast_errors)
                print(f"  [Harness Intercepted] Blender/AST error -> feeding traceback back to Astra:\n{err_txt[-350:]}")
                cur_prompt = (
                    f"{prompt}\n\n[HARNESS RUNTIME/AST ERROR ON PREVIOUS CODE — FIX IMMEDIATELY]\n"
                    f"{err_txt[-1200:]}\n"
                    "Remember Blender 4.2 API rules: no `use_auto_smooth`, use `'Specular IOR Level'`, `'Emission Color'`, `'Emission Strength'`, `'Transmission Weight'`, `'Coat Weight'`. "
                    "Return fixed JSON with `critique` and complete `bpy_code`."
                )

            assert run_res is not None
            if not run_res.success:
                raise RuntimeError(f"Iteration {it} failed after retries:\n{run_res.stderr_tail}")

            render_p = Path(run_res.render_main_path)
            metrics = compute_visual_alignment_metrics(std_photo, render_p)
            sbs_p = make_side_by_side_comparison(
                std_photo, render_p, iter_dir / f"sbs_iter_{it}.png", it, metrics["overall_score"]
            )
            (iter_dir / "critique.txt").write_text(critique, encoding="utf-8")

            iter_rec = {
                "iteration": it,
                "model": self.model,
                "llm_sec": round(llm_sec, 2),
                "blender_sec": run_res.duration_sec,
                "repair_attempts": repair_attempts,
                "code_lines": len(code.splitlines()),
                "critique": critique,
                "render_main": str(render_p),
                "render_overview": run_res.render_overview_path,
                "side_by_side": str(sbs_p),
                "blend_path": run_res.blend_path,
                "usd_path": run_res.usd_path,
                "audit": run_res.audit_metrics,
                "visual_metrics": metrics,
            }
            iterations.append(iter_rec)
            print(
                f"  [Iter {it} PASS] Blender={run_res.duration_sec}s ({(run_res.audit_metrics or {}).get('renderer_backend')}) | "
                f"Meshes={(run_res.audit_metrics or {}).get('num_meshes')} | "
                f"Visual Score={metrics['overall_score']}/100 (SSIM={metrics['ssim']}, Color={metrics['color_corr']}, Layout={metrics['spatial_grid']})"
            )

            prev_code = code
            prev_render = render_p
            prev_sbs = sbs_p
            prev_audit = run_res.audit_metrics
            prev_metrics = metrics

        # Select best iteration by visual score (typically final iteration, but always keep record honest)
        best_iter = max(iterations, key=lambda x: x["visual_metrics"]["overall_score"])
        summary = {
            "real_photo_source": str(real_photo_path),
            "std_photo": str(std_photo),
            "sam_prior": sam_prior,
            "model": self.model,
            "num_iterations": len(iterations),
            "iterations": iterations,
            "best_iteration": best_iter["iteration"],
            "best_blend_path": best_iter["blend_path"],
            "best_usd_path": best_iter["usd_path"],
            "score_progression": [x["visual_metrics"]["overall_score"] for x in iterations],
        }
        (out_dir / "indoor_pipeline_report.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary
