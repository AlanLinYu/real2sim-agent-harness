"""
Zero-Handholding Autonomous Real2Sim Reconstruction Pipeline (`gpt-6.3-astra xhigh` × Blender 4.2 LTS).

Design Philosophy (100% Autonomous, Zero Manual Coordinates or Hand-Edits):
  - Input: ONLY a single real indoor photograph + automatic RTX 4060 Meta SAM ViT-B segmentation prior.
  - ZERO hardcoded wall coordinates, ZERO hardcoded furniture positions, ZERO hardcoded camera extrinsics/lens,
    ZERO manually clicked texture corners, and ZERO post-hoc human edits to generated Blender scripts!
  - Stage 1 (Monocular Spatial & Camera Inversion):
      `gpt-6.3-astra (xhigh)` via `/v1/responses` streaming infers the metric 3D room layout, camera pose/FOV,
      openings/doorways, and object bounding boxes purely from the photograph + SAM prior JSON.
  - Stage 2 (Modular Procedural bpy Synthesis — Iter 1):
      Decomposes construction into 3 photo-agnostic modules (`build_architecture_and_lighting`,
      `build_primary_furniture`, `build_tables_decor_and_manip_targets`) using pure Blender 4.2 procedural shaders
      (no external pre-baked textures), passes through Static AST Audit + Headless Cycles RTX OPTIX + OpenUSD (.usda) export.
  - Stage 3 (Closed-Loop Autonomous Visual Self-Critique — Iter 2):
      Feeds the side-by-side comparison (Real Photo | Iter 1 Render) + 3D audit diagnostics back to an autonomous
      VLM Critic (`gpt-6.3-astra xhigh`), which diagnoses its own visual/geometric discrepancies and rewrites the
      3 modules without human intervention, logging exact before/after SSIM, CIE-Lab histogram correlation, and spatial grid metrics.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from ..harness.llm_client import _normalize_base_url
from .astra_indoor_pipeline import (
    DEFAULT_SAM_CKPT,
    AstraBlenderIndoorPipeline,
    _encode_image_b64,
    compute_visual_alignment_metrics,
    make_side_by_side_comparison,
)
from .blender_runner import BlenderRunResult, run_blender_scene_script


BLUEPRINT_SYSTEM_PROMPT = """You are a robotics Real2Sim spatial perception and inverse-graphics engineer.
Given ONLY a single real indoor photograph and an automatic SAM segmentation region map (with normalized 2D image coordinates and mean RGB colors), infer a self-consistent metric 3D scene blueprint in a Z-up right-handed coordinate frame (meters, floor top at z = 0.0).

Principles:
- Use standard real-world architectural priors to anchor metric scale (e.g., standard doorway height ~2.05-2.15m, ceiling height ~2.55-2.80m, sofa seat height ~0.40-0.45m, coffee table height ~0.38-0.46m).
- Carefully infer the camera viewpoint and perspective from the visible vanishing lines (notice whether the camera views a wall straight-on or looks obliquely into a corner with a wide-angle interior lens!).
- Verify geometrically that every visible foreground, midground, and background element lies inside the inferred camera frustum and appears in the correct left-to-right visual order from `camera.location` looking toward `camera.target`.
- Identify any recessed doorways, hallways, alcoves, or overhanging soffits visible in the room shell.
- Output ONLY a single valid JSON object (no markdown prose outside the JSON)."""


MODULE_SYSTEM_PROMPT = """You are an expert Blender 4.2 LTS procedural 3D modeling engineer inside a Creation-Audit Real2Sim Harness.

STRICT TECHNICAL CONSTRAINTS:
1. Allowed Python imports ONLY: `bpy`, `bmesh`, `math`, `mathutils`, `random`, `colorsys`.
   NEVER import `os`, `sys`, `subprocess`, `pathlib`, or call `open()`/`eval()`/`exec()`.
2. NEVER call `bpy.ops.wm.read_factory_settings()`, `bpy.ops.render.render()`, `bpy.ops.wm.save_as_mainfile()`, or `bpy.ops.wm.usd_export()`.
3. Blender 4.2 LTS API ONLY:
   - NEVER use `use_auto_smooth` (removed in Blender 4.2). Use `mesh.polygons.foreach_set("use_smooth", ...)` or `bpy.ops.object.shade_smooth()`.
   - Principled BSDF exact input names: `'Base Color'`, `'Metallic'`, `'Roughness'`, `'IOR'`, `'Specular IOR Level'`, `'Coat Weight'`, `'Transmission Weight'`, `'Emission Color'`, `'Emission Strength'`.
4. Pure procedural PBR shaders ONLY (do NOT load external image files): build wood planks, woven fabrics, geometric rug patterns, frosted glass, brushed metal, and wall plaster using Blender Shader Nodes (`ShaderNodeTexCoord`, `ShaderNodeMapping`, `ShaderNodeTexNoise`, `ShaderNodeTexWave`, `ShaderNodeTexBrick`, `ShaderNodeTexVoronoi`, `ShaderNodeValToRGB`, `ShaderNodeBump`).
5. Physical grounding: floor top lies strictly at `z = 0.0`; all floor-standing furniture touches `z = 0.0` cleanly; all tabletop items rest flush on their supporting surface with zero floating or interpenetration.
6. Output ONLY a single clean ```python ... ``` block containing the requested function definition (do not call it at module top level)."""


CRITIC_SYSTEM_PROMPT = """You are a strict Real2Sim Visual-Geometric Auditor comparing a real indoor photograph (LEFT) against a Blender 4.2 reconstruction render (RIGHT).
Be brutally honest and specific — do NOT flatter or overlook defects.
Analyze:
1. Camera viewpoint, perspective vanishing lines, and focal length / FOV framing (is anything cropped out or viewed from the wrong angle?).
2. Room shell, wall angles, doorways/alcoves, ceiling fixtures, and lighting exposure/contrast.
3. Major furniture geometry, proportions, orientation (left-to-right ordering from the camera!), placement, and interpenetration/clipping artifacts.
4. Surface materials, procedural patterns (floor plank direction, rug pattern, fabrics, glass clarity, wall artworks).
5. Physical grounding and automated 3D audit findings.

Output ONLY a concise JSON object with keys:
- `"summary"`: brief honest overall verdict
- `"architecture_fixes"`: list of concrete fixes for Module 1 (architecture, floor, rug, ceiling fixture, lighting, camera)
- `"primary_furniture_fixes"`: list of concrete fixes for Module 2 (main seating, wall decor, floor lamps)
- `"secondary_and_props_fixes"`: list of concrete fixes for Module 3 (tables, accent seating, consoles, plants, tabletop props)"""


def _new_openai_client():
    from openai import OpenAI

    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key or api_key in ("your_api_key_here", "请在这里替换成你的真实密钥"):
        raise ValueError("LLM_API_KEY is not configured in environment / .env")
    base_url = _normalize_base_url(os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"))
    return OpenAI(api_key=api_key, base_url=base_url, timeout=420.0, max_retries=1)


def call_responses_xhigh(
    stage: str,
    instructions: str,
    user_text: str,
    image_paths: List[Path],
    model: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    max_output_tokens: int = 24000,
    max_image_side: int = 768,
) -> Dict[str, Any]:
    """
    OpenAI Codex-style `/v1/responses` streaming client with automatic fallback to Chat Completions.
    Returns dict: {text, elapsed_sec, status, reasoning_tokens, output_tokens, endpoint}.
    """
    mdl = model or os.getenv("LLM_MODEL", "gpt-6.3-astra")
    effort = (reasoning_effort if reasoning_effort is not None else os.getenv("LLM_REASONING_EFFORT", "xhigh")).strip()
    cli = _new_openai_client()
    print(f"[{stage}] Calling {mdl} via /v1/responses stream (effort={effort or 'default'}, max_out={max_output_tokens})...", flush=True)

    content: List[Dict[str, Any]] = [{"type": "input_text", "text": user_text}]
    for p in image_paths:
        b64, mime = _encode_image_b64(p, max_side=max_image_side)
        content.append({"type": "input_image", "image_url": f"data:{mime};base64,{b64}"})

    t0 = time.perf_counter()
    first_tok = False
    try:
        kwargs: Dict[str, Any] = {
            "model": mdl,
            "instructions": instructions,
            "max_output_tokens": max_output_tokens,
            "input": [{"role": "user", "content": content}],
        }
        if effort:
            kwargs["reasoning"] = {"effort": effort, "summary": "auto"}
        with cli.responses.stream(**kwargs) as st:
            for ev in st:
                et = getattr(ev, "type", "")
                if et == "response.in_progress":
                    print(f"  [{stage}] reasoning active @ {time.perf_counter() - t0:.1f}s", flush=True)
                elif et == "response.output_text.delta" and not first_tok:
                    first_tok = True
                    print(f"  [{stage}] first output token @ {time.perf_counter() - t0:.1f}s", flush=True)
            fin = st.get_final_response()

        raw = fin.output_text or ""
        status = str(getattr(fin, "status", "completed"))
        rtok = 0
        otok = 0
        if getattr(fin, "usage", None):
            otok = int(getattr(fin.usage, "output_tokens", 0) or 0)
            det = getattr(fin.usage, "output_tokens_details", None)
            if det:
                rtok = int(getattr(det, "reasoning_tokens", 0) or 0)
        dt = round(time.perf_counter() - t0, 2)
        print(
            f"  [{stage}] DONE in {dt}s ({len(raw)} chars, status={status}, reasoning_tok={rtok}, out_tok={otok})",
            flush=True,
        )
        return {
            "text": raw,
            "elapsed_sec": dt,
            "status": status,
            "reasoning_tokens": rtok,
            "output_tokens": otok,
            "endpoint": "/v1/responses",
        }
    except Exception as exc:
        # Fallback to Chat Completions streaming for gateways without /v1/responses
        print(f"  [{stage}] /v1/responses fallback ({type(exc).__name__}): trying /v1/chat/completions...", flush=True)
        chat_content: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
        for p in image_paths:
            b64, mime = _encode_image_b64(p, max_side=max_image_side)
            chat_content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        c_kwargs: Dict[str, Any] = {
            "model": mdl,
            "stream": True,
            "max_completion_tokens": min(12000, max_output_tokens),
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": chat_content},
            ],
        }
        if effort:
            c_kwargs["reasoning_effort"] = effort
        st = cli.chat.completions.create(**c_kwargs)
        chunks: List[str] = []
        for ev in st:
            if ev.choices:
                d = getattr(ev.choices[0].delta, "content", None)
                if isinstance(d, str) and d:
                    chunks.append(d)
        raw = "".join(chunks)
        dt = round(time.perf_counter() - t0, 2)
        return {
            "text": raw,
            "elapsed_sec": dt,
            "status": "completed",
            "reasoning_tokens": 0,
            "output_tokens": len(raw) // 4,
            "endpoint": "/v1/chat/completions",
        }


def _extract_python_code(raw: str) -> str:
    m = re.search(r"```python\s*(.*?)```", raw, re.S)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", raw, re.S)
    return m2.group(1).strip() if m2 else raw.strip()


def _extract_json_text(raw: str) -> str:
    m = re.search(r"\{.*\}", raw, re.S)
    return m.group(0).strip() if m else raw.strip()


def _ensure_valid_syntax(stage: str, code: str) -> Tuple[str, int, float]:
    """Ensure a single module passes Python ast.parse via autonomous agent self-repair if needed."""
    rtok_extra = 0
    dt_extra = 0.0
    for attempt in range(2):
        try:
            ast.parse(code)
            return code, rtok_extra, dt_extra
        except SyntaxError as exc:
            print(f"  [{stage}] SyntaxError L{exc.lineno}: {exc.msg} -> autonomous agent repair...", flush=True)
            res = call_responses_xhigh(
                f"{stage}-SyntaxFix-{attempt+1}",
                MODULE_SYSTEM_PROMPT,
                f"Fix the SyntaxError at line {exc.lineno} ({exc.msg}) and return the COMPLETE valid Python module:\n```python\n{code}\n```",
                [],
                max_output_tokens=20000,
            )
            rtok_extra += res["reasoning_tokens"]
            dt_extra += res["elapsed_sec"]
            code = _extract_python_code(res["text"])
    return code, rtok_extra, dt_extra


def _assemble_modules(c1: str, c2: str, c3: str) -> str:
    return (
        "import bpy, bmesh, math, random, colorsys\n"
        "from mathutils import Vector, Euler, Matrix\n\n"
        "# === MODULE 1: ARCHITECTURE, FLOOR, RUG, LIGHTING & CAMERA ===\n"
        + c1
        + "\n\n# === MODULE 2: PRIMARY FURNITURE, WALL DECOR & FLOOR LAMPS ===\n"
        + c2
        + "\n\n# === MODULE 3: TABLES, SECONDARY FURNITURE, DECOR & MANIPULATION TARGETS ===\n"
        + c3
        + "\n\nbuild_architecture_and_lighting()\n"
        + "build_primary_furniture()\n"
        + "build_tables_decor_and_manip_targets()\n"
    )


def run_autonomous_indoor_real2sim(
    photo_path: Path,
    out_dir: Path,
    sam_ckpt: Path = DEFAULT_SAM_CKPT,
    num_critique_rounds: int = 1,
    samples: int = 56,
) -> Dict[str, Any]:
    """
    Execute the complete zero-handholding autonomous Real2Sim pipeline:
      1. Automatic Meta SAM ViT-B segmentation prior (zero human labels/boxes).
      2. Autonomous monocular 3D layout & camera inversion JSON (zero coordinates in prompt!).
      3. Iter 1: 3-module pure procedural bpy synthesis + AST audit + Blender 4.2 OPTIX + OpenUSD.
      4. Iter 2..(1+num_critique_rounds): Autonomous VLM self-critique & module rewrite (zero human edits!).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Center-crop input photo cleanly to 16:9 1280x720 + Automatic Meta SAM ViT-B prior
    std_photo = out_dir / "real_indoor_16x9.jpg"
    sam_prior_json = out_dir / "sam_prior.json"
    sam_vis_png = out_dir / "sam_indoor_prior.png"
    if sam_prior_json.exists() and sam_vis_png.exists() and std_photo.exists():
        sam_prior = json.loads(sam_prior_json.read_text(encoding="utf-8"))
        print(f"[Stage 0] Reusing cached Meta SAM prior ({sam_prior['selected_regions']} regions).", flush=True)
    else:
        print("[Stage 0] Running Meta SAM ViT-B (RTX 4060 CUDA) automatic spatial prior...", flush=True)
        sam_prior = AstraBlenderIndoorPipeline(sam_checkpoint=sam_ckpt).extract_sam_indoor_prior(photo_path, out_dir)
        sam_prior_json.write_text(json.dumps(sam_prior, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Stage 1: Zero-Handholding Autonomous Spatial & Camera Inversion (NO coordinates in prompt!)
    bp_path = out_dir / "autonomous_blueprint.json"
    total_reasoning_tokens = 0
    total_llm_sec = 0.0
    total_runtime_repairs = 0

    if bp_path.exists() and len(bp_path.read_text(encoding="utf-8")) > 200:
        blueprint_str = bp_path.read_text(encoding="utf-8")
        print(f"[Stage 1] Reusing cached autonomous blueprint ({len(blueprint_str)} chars).", flush=True)
    else:
        bp_prompt = (
            "Study Image 1 (the real indoor photograph) and Image 2 (its automatic SAM segmentation map) "
            "together with the structured SAM region table below.\n\n"
            f"SAM Region Summary JSON:\n{json.dumps(sam_prior['regions'], indent=2)}\n\n"
            "Infer a complete, metrically consistent 3D architectural & furniture blueprint (Z-up, meters, floor top at z=0.0) containing:\n"
            "1. `camera`: `{location: [x,y,z], target: [x,y,z], lens_mm: float, sensor_width_mm: 36.0, rationale: str}`\n"
            "2. `room_shell`: `{floor_z: 0.0, ceiling_z: float, room_bounds_xy: [[x_min,x_max],[y_min,y_max]], "
            "walls: [{name, start_xy, end_xy, height, color_rgb}], openings_and_alcoves: [{name, wall, span_desc, depth_m, interior_color_rgb}], lighting_notes: str}`\n"
            "3. `objects`: list of EVERY visible furniture piece, rug, ceiling light, floor lamp, wall frame/art collage, plant, and tabletop decor item with "
            "`{name, module: 'architecture'|'primary_furniture'|'secondary_props', location_xyz: [x,y,z], size_xyz: [dx,dy,dz], yaw_deg: float, color_rgb: [r,g,b], details: str}`.\n"
            "4. `primary_table`: exact `{name, center_xyz, size_xyz, z_top}` of the main coffee/center table suitable for placing 3 small robot-graspable tabletop items.\n\n"
            "Double-check left-to-right visual ordering from `camera.location` -> `camera.target` so nothing is mirrored or occluded by a wall behind the camera. "
            "Output ONLY valid JSON."
        )
        bp_res = call_responses_xhigh(
            "Stage1-AutonomousBlueprint",
            BLUEPRINT_SYSTEM_PROMPT,
            bp_prompt,
            [std_photo, sam_vis_png],
            max_output_tokens=16000,
        )
        total_reasoning_tokens += bp_res["reasoning_tokens"]
        total_llm_sec += bp_res["elapsed_sec"]
        blueprint_str = _extract_json_text(bp_res["text"])
        bp_path.write_text(blueprint_str, encoding="utf-8")

    # Helper to execute assembled modules with autonomous runtime + Harness manipulation-gate repair (ZERO human edits)
    def execute_with_autonomous_repair(
        iter_tag: str, mod_dir: Path, run_dir: Path, codes: List[str], imgs_for_repair: List[Path]
    ) -> Tuple[BlenderRunResult, List[str], int, int, float]:
        nonlocal total_runtime_repairs
        full_code = _assemble_modules(codes[0], codes[1], codes[2])
        res = run_blender_scene_script(full_code, run_dir, render_width=1280, render_height=720, samples=samples, use_cycles=True)
        repairs = 0
        rtok_r = 0
        dt_r = 0.0
        fn_names = [
            "build_architecture_and_lighting",
            "build_primary_furniture",
            "build_tables_decor_and_manip_targets",
        ]
        fnames = ["mod1_architecture.py", "mod2_primary_furniture.py", "mod3_tables_props.py"]

        def _check_ownership_and_grasp_gate(cur_codes: List[str]) -> Optional[Tuple[int, str]]:
            # Detect duplicate coffee_table_large_top or manip_* creation outside Module 3
            for midx in (0, 1):
                if any(tok in cur_codes[midx] for tok in ('"manip_green_vase"', "'manip_green_vase'", '"coffee_table_large_top"', "'coffee_table_large_top'")):
                    # Allow read-only lookup `.get("coffee_table_large_top")`, block creation!
                    if any(k in cur_codes[midx] for k in ('"manip_green_vase"', "'manip_green_vase'")) and ".get(" not in cur_codes[midx]:
                        return midx, (
                            f"Harness Ownership Violation: `{fn_names[midx]}` MUST NOT create `coffee_table_large_top` or `manip_*` objects "
                            f"(those belong exclusively to Module 3 `{fn_names[2]}`). Remove duplicate table/prop creation from `{fn_names[midx]}`."
                        )
            return None

        while repairs < 2:
            gate_err = _check_ownership_and_grasp_gate(codes) if res.success else None
            if res.success and gate_err is None:
                break
            repairs += 1
            total_runtime_repairs += 1
            if not res.success:
                err = res.stderr_tail or "\n".join(res.ast_errors)
                print(f"  [{iter_tag}] Harness caught Blender/AST error (repair {repairs}):\n{err[-600:]}", flush=True)
                t_idx = 0
                if fn_names[1] in err:
                    t_idx = 1
                elif fn_names[2] in err:
                    t_idx = 2
            else:
                t_idx, err = gate_err
                print(f"  [{iter_tag}] Harness caught Ownership Gate violation (repair {repairs}): {err}", flush=True)
            fix_res = call_responses_xhigh(
                f"{iter_tag}-AutoRepair-Mod{t_idx+1}-{repairs}",
                MODULE_SYSTEM_PROMPT,
                f"Your module `{fn_names[t_idx]}` failed Harness validation:\n"
                f"{err[-1200:]}\n\n"
                f"Fix the issue cleanly without removing your own module's scene geometry and return the COMPLETE repaired Python module:\n"
                f"```python\n{codes[t_idx]}\n```",
                imgs_for_repair,
                max_output_tokens=24000,
            )
            rtok_r += fix_res["reasoning_tokens"]
            dt_r += fix_res["elapsed_sec"]
            fixed_code, r_syn, dt_syn = _ensure_valid_syntax(f"{iter_tag}-RepairMod{t_idx+1}", _extract_python_code(fix_res["text"]))
            rtok_r += r_syn
            dt_r += dt_syn
            codes[t_idx] = fixed_code
            (mod_dir / fnames[t_idx]).write_text(fixed_code, encoding="utf-8")
            full_code = _assemble_modules(codes[0], codes[1], codes[2])
            res = run_blender_scene_script(full_code, run_dir, render_width=1280, render_height=720, samples=samples, use_cycles=True)
        return res, codes, repairs, rtok_r, dt_r

    # 3. Stage 2 (Iter 1): Pure Autonomous 3-Module Procedural bpy Generation
    iter1_mods = out_dir / "iter_1_modules"
    iter1_mods.mkdir(parents=True, exist_ok=True)
    iter1_dir = out_dir / "iter_1"

    m1_prompt = (
        "Implement `def build_architecture_and_lighting():` in Blender 4.2 LTS strictly from your inferred "
        "3D Blueprint JSON below and Image 1 (real photograph).\n\n"
        f"Your Inferred Blueprint JSON:\n{blueprint_str}\n\n"
        "Scope for Module 1:\n"
        "1. Complete room shell (floor slab with top strictly at z=0.0, plaster walls with baseboards/skirting, "
        "any visible doorways/recessed hallways/alcoves/overhanging soffits, ceiling, and name any wall behind the camera `'Rear_Wall_Cutaway'`).\n"
        "2. Pure procedural PBR wood-plank floor shader matching the plank orientation & tone visible in Image 1, "
        "plus any floor rug resting flat at z=0.0..0.01 with its visible procedural geometric pattern.\n"
        "3. Ceiling light fixture(s) matching Image 1.\n"
        "4. Realistic soft interior daylight + practical fixture lighting + set `bpy.context.scene.camera` strictly from `blueprint['camera']`.\n"
        "Define `build_architecture_and_lighting()` cleanly (do NOT call it at top level)."
    )

    m2_prompt = (
        "Implement `def build_primary_furniture():` in Blender 4.2 LTS strictly from your inferred "
        "3D Blueprint JSON below and Image 1 (real photograph).\n\n"
        f"Your Inferred Blueprint JSON:\n{blueprint_str}\n\n"
        "Scope for Module 2:\n"
        "1. Primary seating (e.g., sofa with base frame, legs touching z=0.0, tailored cushions/armrests/backrest, and throw pillows with procedural woven/patterned shaders).\n"
        "2. Wall art / framed gallery collage mounted cleanly on the wall in the exact visual left-to-right arrangement seen in Image 1 (build distinct frames + recessed procedural artwork shaders).\n"
        "3. Standing floor lamp(s) and visible wall outlets/cords resting cleanly at z=0.0 with accurate shade geometry and subtle warm internal lighting.\n"
        "Define `build_primary_furniture()` cleanly (do NOT call it at top level)."
    )

    m3_prompt = (
        "Implement `def build_tables_decor_and_manip_targets():` in Blender 4.2 LTS strictly from your inferred "
        "3D Blueprint JSON below and Image 1 (real photograph).\n\n"
        f"Your Inferred Blueprint JSON:\n{blueprint_str}\n\n"
        "Scope for Module 3:\n"
        "1. Center / coffee table(s) matching Image 1: name the main glass/wood tabletop object EXACTLY `'coffee_table_large_top'` "
        "and record its exact top height `z_top`.\n"
        "2. Secondary furniture, accent chairs, consoles/cabinets, potted plants (curved multi-segment foliage), and decorative items visible in Image 1 — all grounded at z=0.0 or flush on supporting surfaces.\n"
        "3. On top of `'coffee_table_large_top'`, build 3 single-mesh robot-graspable tabletop props resting strictly flush at `z_min = z_top`, "
        "spaced >= 0.16m apart and well inside the tabletop edges (diameter <= 0.048m for the two movable items so an 8cm parallel jaw gripper can physically grasp them):\n"
        "   - `'manip_green_vase'` (small emerald glass bud vase, diameter ~0.044m, height ~0.084m)\n"
        "   - `'manip_brass_candle'` (small brushed brass tealight/candle holder, diameter ~0.044m, height ~0.056m)\n"
        "   - `'manip_coaster_tray'` (flat walnut square coaster/tray, size ~0.14x0.14x0.008m, placement target)\n"
        "Define `build_tables_decor_and_manip_targets()` cleanly (do NOT call it at top level)."
    )

    iter1_specs = [
        ("Iter1-Mod1-Arch", iter1_mods / "mod1_architecture.py", m1_prompt),
        ("Iter1-Mod2-Furn", iter1_mods / "mod2_primary_furniture.py", m2_prompt),
        ("Iter1-Mod3-Props", iter1_mods / "mod3_tables_props.py", m3_prompt),
    ]
    codes: List[str] = []
    iter1_rtok = 0
    iter1_llm_s = 0.0
    for sname, spath, sprompt in iter1_specs:
        if spath.exists():
            cached = spath.read_text(encoding="utf-8")
            try:
                ast.parse(cached)
                if len(cached) > 400:
                    print(f"[{sname}] Reusing cached module ({len(cached)} chars).", flush=True)
                    codes.append(cached)
                    continue
            except SyntaxError:
                pass
        r = call_responses_xhigh(sname, MODULE_SYSTEM_PROMPT, sprompt, [std_photo], max_output_tokens=24000)
        iter1_rtok += r["reasoning_tokens"]
        iter1_llm_s += r["elapsed_sec"]
        c_clean, r_syn, dt_syn = _ensure_valid_syntax(sname, _extract_python_code(r["text"]))
        iter1_rtok += r_syn
        iter1_llm_s += dt_syn
        spath.write_text(c_clean, encoding="utf-8")
        codes.append(c_clean)

    res1, codes, rep1, r_rep1, dt_rep1 = execute_with_autonomous_repair("Iter1", iter1_mods, iter1_dir, codes, [std_photo])
    iter1_rtok += r_rep1
    iter1_llm_s += dt_rep1
    total_reasoning_tokens += iter1_rtok
    total_llm_sec += iter1_llm_s
    assert res1.success, f"Autonomous Iter 1 failed after repairs:\n{res1.stderr_tail}"

    m1_metrics = compute_visual_alignment_metrics(std_photo, Path(res1.render_main_path))
    sbs1 = iter1_dir / "sbs_iter_1.png"
    make_side_by_side_comparison(std_photo, Path(res1.render_main_path), sbs1, 1, m1_metrics["overall_score"])

    iterations_log: List[Dict[str, Any]] = [
        {
            "iteration": 1,
            "mode": "autonomous_zero_handholding_initial",
            "reasoning_tokens": iter1_rtok,
            "llm_sec": round(iter1_llm_s, 2),
            "blender_sec": res1.duration_sec,
            "auto_repairs": rep1,
            "metrics": m1_metrics,
            "audit": res1.audit_metrics,
            "render_main": res1.render_main_path,
            "render_overview": res1.render_overview_path,
            "sbs_path": str(sbs1),
            "blend_path": res1.blend_path,
            "usd_path": res1.usd_path,
        }
    ]
    print(
        f"\n[Autonomous Iter 1 COMPLETE] SSIM={m1_metrics['ssim']:.4f} Color={m1_metrics['color_corr']:.4f} "
        f"Grid={m1_metrics['spatial_grid']:.4f} Meshes={(res1.audit_metrics or {}).get('num_meshes')} Repairs={rep1}",
        flush=True,
    )

    # 4. Stage 3: Autonomous Closed-Loop Visual Self-Critique Rounds (ZERO human hints or manual edits!)
    prev_sbs = sbs1
    prev_audit = res1.audit_metrics or {}
    prev_metrics = m1_metrics

    for rnd in range(1, num_critique_rounds + 1):
        it_num = rnd + 1
        mod_dir = out_dir / f"iter_{it_num}_modules"
        mod_dir.mkdir(parents=True, exist_ok=True)
        run_dir = out_dir / f"iter_{it_num}"

        # Step A: Autonomous VLM Critic inspects [Real Photo | Current Render] + 3D Audit JSON
        critique_path = out_dir / f"critique_iter_{it_num}.json"
        if critique_path.exists() and len(critique_path.read_text(encoding="utf-8")) > 100:
            critique_str = critique_path.read_text(encoding="utf-8")
            c_rtok, c_dt = 0, 0.0
            print(f"[Iter{it_num}-Critic] Reusing cached autonomous critique.", flush=True)
        else:
            audit_brief = {
                k: prev_audit.get(k)
                for k in (
                    "num_meshes",
                    "total_polygons",
                    "visibility_ratio",
                    "below_floor_objects",
                    "floating_candidates",
                    "camera_location",
                    "camera_lens_mm",
                )
            }
            c_prompt = (
                f"Inspect Image 1: LEFT is the real target photograph, RIGHT is your autonomous Blender 4.2 Iter {it_num-1} render.\n"
                f"Objective visual alignment metrics: SSIM={prev_metrics['ssim']:.4f}, "
                f"CIE-Lab Color Correlation={prev_metrics['color_corr']:.4f}, Spatial Grid={prev_metrics['spatial_grid']:.4f}.\n"
                f"Automated 3D Geometry Audit JSON:\n{json.dumps(audit_brief, indent=2)}\n\n"
                "Identify EVERY concrete visual, perspective, lighting, proportion, orientation, material, and grounding discrepancy "
                "between LEFT (real photo) and RIGHT (your render), and output actionable engineering fixes grouped by the 3 modules in JSON."
            )
            c_res = call_responses_xhigh(
                f"Iter{it_num}-AutonomousCritic",
                CRITIC_SYSTEM_PROMPT,
                c_prompt,
                [prev_sbs],
                max_output_tokens=12000,
                max_image_side=960,
            )
            c_rtok = c_res["reasoning_tokens"]
            c_dt = c_res["elapsed_sec"]
            critique_str = _extract_json_text(c_res["text"])
            critique_path.write_text(critique_str, encoding="utf-8")

        # Step B: Autonomous Per-Module Rewrite with STRICT Scoped Critique & Disjoint Ownership Contract
        # (Prevents multi-module duplication where Mod2/Mod3 recreate each other's rugs, tables, chairs, or lamps!)
        try:
            critique_obj = json.loads(critique_str)
        except Exception:
            critique_obj = {"summary": critique_str}
        summary_line = str(critique_obj.get("summary", ""))

        it_rtok = c_rtok
        it_llm_s = c_dt
        mod_specs = [
            (
                f"Iter{it_num}-Mod1-Arch",
                mod_dir / "mod1_architecture.py",
                "build_architecture_and_lighting",
                "architecture_fixes",
                "OWNERSHIP: Room shell, walls, doorways/recesses, baseboards, floor, area rug, ceiling chandelier, daylight/world lighting, and active camera ONLY. "
                "FORBIDDEN: Do NOT create sofa, chairs, coffee tables, console, gallery art, floor lamp, plants, or any `manip_*` props.",
                codes[0],
            ),
            (
                f"Iter{it_num}-Mod2-Furn",
                mod_dir / "mod2_primary_furniture.py",
                "build_primary_furniture",
                "primary_furniture_fixes",
                "OWNERSHIP: Main sofa + pillows, accent chair, framed wall gallery art, standing floor lamp + wall outlet/cord ONLY. "
                "FORBIDDEN: Do NOT create room walls/floor/rug/chandelier, coffee tables, console, plants, or any `manip_*` props!",
                codes[1],
            ),
            (
                f"Iter{it_num}-Mod3-Props",
                mod_dir / "mod3_tables_props.py",
                "build_tables_decor_and_manip_targets",
                "secondary_and_props_fixes",
                "OWNERSHIP: Center/coffee tables (main tabletop named `'coffee_table_large_top'`), left console + console decor, floor plants, "
                "AND the 3 single-mesh robot-graspable tabletop props (`'manip_green_vase'` diameter STRICTLY <= 0.048m, `'manip_brass_candle'` diameter <= 0.048m, `'manip_coaster_tray'` ~0.14x0.14x0.008m, all flush on `'coffee_table_large_top'`) ONLY. "
                "FORBIDDEN: Do NOT create any area rug, sofa, accent chair, wall art/gallery frames, floor lamp, or room shell!",
                codes[2],
            ),
        ]
        next_codes: List[str] = []
        for sname, spath, fn_name, fix_key, ownership_rule, old_code in mod_specs:
            if spath.exists():
                cached = spath.read_text(encoding="utf-8")
                try:
                    ast.parse(cached)
                    if len(cached) > 400:
                        print(f"[{sname}] Reusing cached refined module ({len(cached)} chars).", flush=True)
                        next_codes.append(cached)
                        continue
                except SyntaxError:
                    pass
            scoped_fixes = critique_obj.get(fix_key, [])
            u_prompt = (
                f"Inspect Image 1 (LEFT = Real Photo, RIGHT = Your Iter {it_num-1} Blender Render).\n"
                f"Overall Critic Summary: {summary_line}\n\n"
                f"STRICT DISJOINT MODULE CONTRACT:\n{ownership_rule}\n\n"
                f"Scoped Fixes Assigned EXCLUSIVELY to `{fn_name}`:\n{json.dumps(scoped_fixes, indent=2, ensure_ascii=False)}\n\n"
                f"Rewrite `{fn_name}()` cleanly to apply ONLY its assigned fixes while strictly respecting the Disjoint Ownership Contract "
                "(remove any object that belongs to another module if present in your previous code!).\n\n"
                f"Current `{fn_name}` code:\n```python\n{old_code}\n```"
            )
            r = call_responses_xhigh(
                sname, MODULE_SYSTEM_PROMPT, u_prompt, [prev_sbs], max_output_tokens=24000, max_image_side=880
            )
            it_rtok += r["reasoning_tokens"]
            it_llm_s += r["elapsed_sec"]
            c_clean, r_syn, dt_syn = _ensure_valid_syntax(sname, _extract_python_code(r["text"]))
            it_rtok += r_syn
            it_llm_s += dt_syn
            spath.write_text(c_clean, encoding="utf-8")
            next_codes.append(c_clean)

        res_i, next_codes, rep_i, r_rep_i, dt_rep_i = execute_with_autonomous_repair(
            f"Iter{it_num}", mod_dir, run_dir, next_codes, [prev_sbs]
        )
        codes = next_codes
        it_rtok += r_rep_i
        it_llm_s += dt_rep_i
        total_reasoning_tokens += it_rtok
        total_llm_sec += it_llm_s
        assert res_i.success, f"Autonomous Iter {it_num} failed after repairs:\n{res_i.stderr_tail}"

        mi = compute_visual_alignment_metrics(std_photo, Path(res_i.render_main_path))
        sbs_i = run_dir / f"sbs_iter_{it_num}.png"
        make_side_by_side_comparison(std_photo, Path(res_i.render_main_path), sbs_i, it_num, mi["overall_score"])

        iterations_log.append(
            {
                "iteration": it_num,
                "mode": "autonomous_visual_self_critique",
                "critique_path": str(critique_path),
                "reasoning_tokens": it_rtok,
                "llm_sec": round(it_llm_s, 2),
                "blender_sec": res_i.duration_sec,
                "auto_repairs": rep_i,
                "metrics": mi,
                "audit": res_i.audit_metrics,
                "render_main": res_i.render_main_path,
                "render_overview": res_i.render_overview_path,
                "sbs_path": str(sbs_i),
                "blend_path": res_i.blend_path,
                "usd_path": res_i.usd_path,
            }
        )
        print(
            f"\n[Autonomous Iter {it_num} COMPLETE] SSIM={mi['ssim']:.4f} Color={mi['color_corr']:.4f} "
            f"Grid={mi['spatial_grid']:.4f} Meshes={(res_i.audit_metrics or {}).get('num_meshes')} Repairs={rep_i}",
            flush=True,
        )
        prev_sbs = sbs_i
        prev_audit = res_i.audit_metrics or {}
        prev_metrics = mi

    final_report = {
        "pipeline": "autonomous_zero_handholding_real2sim",
        "human_coordinates_in_prompt": False,
        "human_post_edits": False,
        "external_handcrafted_textures": False,
        "model": os.getenv("LLM_MODEL", "gpt-6.3-astra"),
        "reasoning_effort": os.getenv("LLM_REASONING_EFFORT", "xhigh"),
        "std_photo": str(std_photo),
        "sam_prior": sam_prior,
        "blueprint_path": str(bp_path),
        "total_reasoning_tokens": total_reasoning_tokens,
        "total_llm_sec": round(total_llm_sec, 2),
        "total_auto_repairs": total_runtime_repairs,
        "iterations": iterations_log,
    }
    (out_dir / "autonomous_real2sim_report.json").write_text(
        json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return final_report
