"""
Real2Sim Agent Harness V2：
GPT-6.3-Astra × 官方 ahujasid/blender-mcp 状态机引擎（Gym-Anything + Real2SimLab 工程对齐版）。

核心工程机制（严格零人工写坐标、零 GT 3D 框、零人工改脚本）：
1. 语义实例级 3D 先验：VLM 2D 语义框 + RTX 4060 SAM Box-Prompt + 真实 LiDAR 点云 -> 完整单实例 3D 包围盒与 CIE LAB 实拍基准。
2. 双通道闭环诊断：
   - 精确 BVHTree 三角网格跨组 3D 穿模/穿地/悬空/相机锁门禁；
   - Raycast 针孔 Z-Depth 残差 3D 反投影 (`MISSING_OBJECT_3D` / `PHANTOM_OBJECT_3D`) + 逐物体组 CIE LAB 光度/色温偏差。
3. 完整 Harness 状态机治理：
   - 自动 `.blend` Checkpoint 快照、指标退化预警与 `rollback_checkpoint` 无损回滚；
   - 滚动上下文压缩（Rolling Context Compaction）：保留最近 3 轮完整交互，更早代码自动折叠为简洁操作账本；
   - 独立无状态 VLM Auditor 审查员（零 Creator 历史上下文隔离，只看实拍/渲染/3D 残差/光度与碰撞 JSON）；
   - 轮次由 Agent 调用 `finish_reconstruction` 自主决策终止（40 轮宽松安全熔断 + 四道硬门禁守护）。
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import re
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image

from ..harness.llm_client import _normalize_base_url
from ..web.provider_registry import resolve_reasoning_request
from .blender_mcp_bridge import BlenderMCPClient, BlenderMCPSession
from .rgbd_geometry_prior import extract_rgbd_geometry_prior


def _img_to_data_url(path: Path, max_side: int = 960, quality: int = 88) -> str:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        sc = max_side / float(max(w, h))
        img = img.resize((int(w * sc), int(h * sc)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass(frozen=True)
class HarnessConfig:
    """
    Real2Sim Agent Harness V2 单一真源配置（所有阈值、采样数与静默熔断上限集中收敛于此）。
    注意：`max_turns_circuit_breaker` 仅作为宿主后台静默安全熔断，绝不写入 LLM Prompt。
    """

    max_turns_circuit_breaker: int = 30
    target_plane_bias_cm: float = 6.0
    target_coverage_pct: float = 99.5
    min_manip_objects: int = 2
    keep_recent_turns: int = 5
    read_only_guard_streak: int = 2
    compact_code_char_limit: int = 2400
    preview_samples: int = 20
    gate_check_samples: int = 32
    final_samples: int = 64
    enable_polyhaven: bool = True
    reasoning_effort: str = "xhigh"
    auditor_reasoning_effort: str = "xhigh"
    max_output_tokens: int = 20000


def compact_turn_call_items(call_items: List[Dict[str, Any]], char_limit: int = 2400) -> List[Dict[str, Any]]:
    """滚动瘦身超长 execute_blender_code 参数，防止历史代码撑爆工作记忆。"""
    slim: List[Dict[str, Any]] = []
    for ci in call_items:
        if ci.get("name") == "execute_blender_code" and len(str(ci.get("arguments") or "")) > char_limit:
            try:
                parsed_a = json.loads(ci["arguments"])
                slim.append(
                    {
                        **ci,
                        "arguments": json.dumps(
                            {
                                "step_label": parsed_a.get("step_label"),
                                "code": f"<compacted {len(str(parsed_a.get('code', '')))} chars>",
                            }
                        ),
                    }
                )
            except Exception:
                slim.append(ci)
        else:
            slim.append(ci)
    return slim


def evaluate_exit_gates(
    geom_audit: Dict[str, Any],
    depth_audit: Dict[str, Any],
    config: HarnessConfig,
) -> Tuple[List[str], List[str]]:
    """
    纯逻辑评测退出门禁 A / B / C（供生产主循环与 L0 单元测试共同调用，零重复实现）。
    返回: (gate_failures, manip_groups)
    """
    gate_failures: List[str] = []

    if not geom_audit.get("passed"):
        gate_failures.append(
            f"GATE_A_GEOMETRY_FAILED: collisions={geom_audit.get('collision_count')} "
            f"below_floor={geom_audit.get('below_floor_count')} floating={geom_audit.get('floating_count')} "
            f"disconnected_groups={geom_audit.get('disconnected_group_count', 0)} "
            f"cam_ok={geom_audit.get('camera_locked_ok')} "
            f"col_detail={geom_audit.get('collisions')} disc_detail={geom_audit.get('disconnected_groups')}"
        )

    cov_v = float(depth_audit.get("depth_coverage_pct", 0.0))
    plane_bias_map = depth_audit.get("primary_planes_bias_cm") or {}
    plane_max_v = float(depth_audit.get("primary_planes_max_abs_bias_cm", 999.0))
    if cov_v < config.target_coverage_pct:
        gate_failures.append(
            f"GATE_B_COVERAGE_FAILED: depth_coverage={cov_v:.2f}% < {config.target_coverage_pct}% (seal wall corner cracks!)"
        )
    if not plane_bias_map or plane_max_v > config.target_plane_bias_cm:
        gate_failures.append(
            f"GATE_B_PRIMARY_PLANES_FAILED: primary_planes_bias_cm={plane_bias_map} "
            f"(max |bias|={plane_max_v:.2f}cm > {config.target_plane_bias_cm:.1f}cm — align walls/floor/table planes!)"
        )

    manip_grps = [g for g in (geom_audit.get("groups") or {}) if g.lower().startswith("manip_")]
    if len(manip_grps) < config.min_manip_objects:
        gate_failures.append(
            f"GATE_C_MANIP_FAILED: Found only {manip_grps}; need >={config.min_manip_objects} joined `manip_*` tabletop rigid objects."
        )

    return gate_failures, manip_grps


CREATOR_SYSTEM_INSTRUCTIONS = """You are a senior Embodied AI Real2Sim & Simulation Engineer driving a LIVE Blender 4.2 session through the official `blender-mcp` interface inside **Real2Sim Agent Harness V2 (Sim-Ready Route A)**.

Your goal: reconstruct the real-world indoor RGB-D scene into a **clean, physically grounded, collision-free, metric-consistent, Sim-Ready 3D Blender scene** suitable for MuJoCo physics validation and 7-DOF Franka Panda robotic manipulation — using ONLY the sensor-derived semantic 3D prior (`rgbd_geometry_prior.json`, `semantic_3d_overlay.png`, `lidar_topdown_map.png`) and live closed-loop diagnostic tools.

### Core Principle: Sim-Ready Realism First, Zero Metric Gaming
- Do **NOT** chase tiny pixel-edge depth errors on slatted/mesh chair backs or over-saturate materials into neon orange to force LAB numbers to zero!
- Prioritize **physical common sense, accurate macro layout, full realistic furniture proportions, clean natural materials, and zero collisions**.

### Hard Engineering Contracts (Enforced by Automated Harness Gates)
1. **LOCKED SENSOR CAMERA & WORLD FRAME**:
   - `RenderCam` is pre-calibrated to the real RGB-D sensor intrinsics and RANSAC world axes (`Z = 0.000m` floor, `+Y` perpendicular to back wall, `+X` right).
   - **NEVER move, rotate, delete, or alter `RenderCam` or call `bpy.ops.wm.read_factory_settings()`!**
   - To update a group cleanly, remove ONLY objects matching that group prefix (`o.name.startswith("chair_left__")` or `o.name == "manip_cup"`).
2. **NAMING & GROUPING CONTRACT (FOR BVHTree AUDIT & MUJOCO RIGID-BODY BRIDGE)**:
   - Every multi-part architectural/furniture assembly MUST use `<group_name>__<part_name>` (double underscore `__`), matching the semantic instance IDs (e.g., `floor__carpet`, `wall_back__main`, `wall_right__main`, `ceiling__slab`, `glass_partition__frame`, `table_main__top`, `table_main__leg_1`, `chair_left__seat`, `chair_front_right__back`, `chair_back_right__base`, `tv_monitor__screen`, `trash_bin__body`).
   - **EVERY graspable tabletop object** MUST be a **SINGLE joined multi-material mesh object** whose exact name starts with `manip_` (e.g., `manip_cup` / `manip_canister`, `manip_desk_phone`, `manip_sanitizer_bottle`). Join all sub-parts into ONE mesh, apply transforms, rest `z_min` flush on `primary_table.surface_z_m`, size them realistically as clearly visible graspable tabletop items (cylinder/bottle diameters `0.065~0.092 m` for clean Franka parallel-jaw grasping, matching photo proportions), and keep `>= 2.0 cm` clearance between neighboring `manip_*` meshes!
3. **OCCLUSION, FLOOR-GROUNDING & ARCHITECTURAL COMPLETION IRON RULES**:
   - **READ `physical_prior_warning`, `must_touch_floor`, `likely_occluded_bottom`, and `clipped_by_image_edge` on EVERY semantic instance!**
   - **Floor-standing furniture (`chair`, `table`, `trash_bin`, etc.) MUST touch `Z = 0.000m` directly!** NEVER place a chair on top of a trash bin, and NEVER shrink an occluded chair down to its partial visible LiDAR box (`0.37m` mini chair)! Build all matching office chairs in the room at a **consistent full adult scale** (seat top `~0.46m`, total height `~0.94-1.00m`, 5-star caster base cleanly at `Z = 0.000m`, tucked near the table with zero BVHTree collision!).
   - **Edge-clipped architectural openings** (`clipped_by_image_edge` on doors/glass partitions): extend them to normal full architectural width (`~0.85-1.05m` wide, `~2.05-2.15m` tall) flush against the wall — NEVER leave a narrow 20cm blue sliver!
   - **Seal wall-to-wall corners** cleanly by overlapping walls slightly behind the corner (`+0.15m` past intersection) so `depth_coverage_pct >= 99.5%` with zero black seam cracks. Extend the ceiling slab over the full room (`x in [-2.5, +2.5], y in [-2.5, +1.5]`, `z >= 2.45m`).
   - **PHYSICAL COMMONSENSE & HARD INTRA-GROUP STRUCTURAL CONNECTIVITY GATE (`disconnected_group_count == 0`)**:
     * `audit_scene_geometry` runs a deterministic **3D BVHTree Connected-Components Graph** on EVERY multi-part furniture/object group (`chair_*`, `table_*`, `trash_bin`, `tv_monitor`, etc.) and **HARD-FAILS** if ANY sub-part is separated from the main body by `> 1.2 cm`!
     * **IMPORTANT — INTRA-GROUP JOINERY IS ALLOWED & REQUIRED**: Sub-parts inside the SAME `<group>__*` NEVER trigger inter-object collision checks! Deliberately overlap/embed mating joints by **5–15 mm** (mortise-and-tenon joinery) so every assembly forms ONE solid, physically connected structure (`num_components == 1`).
     * **Continuous load-bearing supports**: Every table leg/pedestal MUST be symmetric and embed cleanly into the underside of `table_main__top` all the way down to `Z = 0.000m` — NEVER leave random extra asymmetric sticks or floating short stubs beneath a table!
     * **Cables & wall fixtures**: Hanging TV/power cords MUST embed into the bottom/back of `tv_monitor__screen` and run continuously down to the floor/baseboard or a wall outlet box pinned flush to the wall — NEVER leave rigid floating rods ending abruptly in mid-air!
     * **Ergonomic office chair anatomy (ZERO FLOATING SLATS OR DETACHED ARMRESTS!)**:
       1. Build every chair in a clean local coordinate helper (then transform/rotate as ONE unified parented assembly!) so every joint math is exact:
          - **5-star base (`Z=0`)**: 5 dual-wheel casters touching `Z=0`, 5 angled star arms embedded into a central hub, vertical gas-lift cylinder embedded from hub up into an under-seat tilt mechanism box;
          - **Seat cushion**: contoured beveled seat pad embedded cleanly on top of the under-seat tilt mechanism;
          - **Joined L-bracket armrests**: vertical/angled armrest support posts MUST start **embedded inside the underside/side edge of the seat cushion or under-seat mechanism** (ZERO air gap!) and rise continuously into ergonomic horizontal armrest pads;
          - **Solid rear lumbar spine + closed backrest frame + continuous mesh panel**: build a **thick curved J-bar / Y-bracket rear spine** embedded from the under-seat tilt mechanism up into a **closed continuous curved perimeter backrest frame** (smooth beveled frame, NO ugly protruding horns!), with a **single continuous contoured dark mesh/ribbed fabric panel embedded INSIDE the perimeter frame**!
       2. **FORBIDDEN**: NEVER construct a chair backrest out of dozens of tiny floating horizontal ladder sticks/slats (`mesh_slat_0_0`, etc.)! Always use a solid continuous curved perimeter frame + continuous contoured dark mesh panel (with fine procedural ribbed/mesh normal/roughness shader) so the chair looks like a real Herman Miller / Steelcase office chair from EVERY camera angle!
     * **Gravity-stable tabletop rigid bodies**: Every `manip_*` item MUST have a flat stable base flush on `table_main__top` (`z_min == surface_z_m`) with realistic aspect ratio so it stays rock-steady (`<2mm` drift) under MuJoCo 9.81 m/s² gravity!
   - **True structural details from Real RGB Photo**: match leg count/style carefully from the photo, build sleek black ergonomic mesh rolling office chairs with fully joined L-armrests and continuous rear lumbar spine + curved mesh backrest panel, slim dark TV with continuous cords pinned cleanly to the back wall, and tall light-gray rectangular trash bin tucked in the back-right corner resting directly on `Z = 0.000m` behind the back-right chair!
4. **NATURAL PBR MATERIALS & BALANCED LIGHTING (NO NEON ORANGE!)**:
   - Use `search_polyhaven_assets` -> `download_polyhaven_asset` -> `set_polyhaven_texture` for natural wood veneer on `table_main__top` (e.g., warm light oak/maple wood grain — NEVER flat neon carrot-orange or blown-out white!), subtle matte dark charcoal carpet on `floor__*`, and smooth soft warm-white painted drywall on `wall_*` (disable/lower heavy bump `<= 0.04`).
   - Keep Cycles AgX lighting balanced (`80~160 W` soft overhead area lights, warm-neutral `(1.0, 0.96, 0.90)`) so wood grain stays crisp and natural without specular whiteout.
   - Use `primary_planes_bias_cm` to verify wall/floor/table planes align within `<= 6.0 cm`. Treat global `depth_mae_cm` and `residual_3d_hotspots` as **advisory only**!
5. **SELF-MANAGED ITERATION, ROLLBACK & AUTONOMOUS TERMINATION**:
   - Plan and pace your workflow efficiently — stop as soon as the scene cleanly satisfies all checks rather than iterating endlessly.
   - Call `audit_scene_geometry()` + `render_preview_and_depth_audit(tag=..., samples=20, render_overview=True)` after each meaningful build/edit batch. Use `rollback_checkpoint` if a change makes geometry or visuals worse.
   - Once `audit_scene_geometry().passed == True`, `depth_coverage_pct >= 99.5%`, `primary_planes_depth_ok == True` (all wall/floor/table planes within `<= 6.0 cm`), `manip_*` rigid bodies are cleanly built on the tabletop, AND the rendered room looks cleanly Sim-Ready and faithful to the photo, call **`finish_reconstruction(summary)`**!
   - This triggers an **Independent Stateless VLM Auditor** calibrated to Sim-Ready standards. If rejected, fix the concrete items and re-verify.
6. **BLENDER 4.2 API RULES**:
   - Principled BSDF inputs: `'Base Color'`, `'Metallic'`, `'Roughness'`, `'Specular IOR Level'`, `'Transmission Weight'`, `'Coat Weight'`, `'Alpha'`.
   - Allowed imports in `execute_blender_code`: `bpy`, `bmesh`, `math`, `mathutils`, `random`, `colorsys`, `itertools`, `functools`.
   - Always call `bpy.context.view_layer.update()` after modifying geometry/transforms.
"""


AUDITOR_SYSTEM_INSTRUCTIONS = """You are an **Independent Sim-Ready Real2Sim Quality Auditor** (isolated from the Creator Agent — you do NOT see any Creator excuses or reasoning).

Evaluate the scene for **Embodied AI physics simulation & manipulation readiness** — NOT Hollywood VFX photorealism! Clean CAD-style procedural office chairs with realistic full proportions are completely acceptable and expected; tiny pixel-edge depth errors on slatted/mesh chair backs or imperfect wall reflections are NOT reasons to reject!

However, BE STRICT on real **structural, physical, and glaring visual errors**. Reject (`"approved": false`) if ANY of these exist:
1. **Physics, Commonsense, Structural Connectivity & Grounding Bugs**: `collision_count > 0`, `below_floor_count > 0`, `floating_count > 0`, `disconnected_group_count > 0`, `camera_locked_ok == False`, ANY chair shrunk into a mini stool or resting on top of another object instead of the floor (`Z=0`), ANY chair armrest post floating above the seat with an air gap, ANY chair backrest floating unattached behind the seat or built from ugly disconnected floating ladder sticks instead of a joined curved frame + continuous mesh panel + lumbar spine, asymmetric floating table-leg stubs, rigid TV cords ending abruptly in mid-air, or missing/floating `manip_*` tabletop items.
2. **Macro Layout & Completeness**: `depth_coverage_pct < 99.5%`, major wall/floor/table plane depth bias `> 6.0 cm`, a door/glass partition reduced to a bizarre narrow 20cm blue strip instead of a full door width, trash bin in the wrong corner, or a missing chair/TV.
3. **Glaring Material Failures**: Blown-out pure white tabletop, neon carrot-orange / plastic-yellow tabletop instead of natural light oak wood, heavily rough exterior-stucco bump on interior drywall, or huge black diagonal ceiling shadow across walls.

Approve (`"approved": true`) cleanly when ALL major structures are in the right place at full realistic proportions, physically grounded on the floor/table with 0 collisions, natural Sim-Ready materials (light oak table, dark carpet, warm-white smooth walls, dark TV, dark office chairs, gray bin), and crisp graspable `manip_*` tabletop items!

Output ONLY a strict JSON object (no markdown fences needed):
{
  "approved": true/false,
  "sim_ready_score_10": 0.0-10.0,
  "critical_issues": ["concise factual flaw 1", ...],
  "required_fixes": ["exact actionable fix 1", ...]
}
"""


MCP_V2_TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "name": "execute_blender_code",
        "description": "Execute AST-audited Blender Python (`bpy`/`bmesh`/`mathutils`) code in the live official blender-mcp session. Never alter RenderCam.",
        "parameters": {
            "type": "object",
            "properties": {
                "step_label": {"type": "string", "description": "Short tag like 'stage1_shell' or 'fix_chairs_and_oak_color'"},
                "code": {"type": "string", "description": "Valid Blender 4.2 Python code using only allowed safe imports."},
            },
            "required": ["step_label", "code"],
        },
    },
    {
        "type": "function",
        "name": "get_scene_info",
        "description": "Query current scene object counts and names from blender-mcp.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "type": "function",
        "name": "get_object_info",
        "description": "Query exact world transform and bounding box of one named Blender object.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    },
    {
        "type": "function",
        "name": "search_polyhaven_assets",
        "description": "Search free CC0 Poly Haven asset library via blender-mcp (asset_type: 'textures', 'hdris', or 'models').",
        "parameters": {
            "type": "object",
            "properties": {
                "asset_type": {"type": "string", "enum": ["textures", "hdris", "models"]},
                "query": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["asset_type", "query"],
        },
    },
    {
        "type": "function",
        "name": "download_polyhaven_asset",
        "description": "Download a free CC0 Poly Haven asset into Blender (resolution='1k' recommended).",
        "parameters": {
            "type": "object",
            "properties": {
                "asset_id": {"type": "string"},
                "asset_type": {"type": "string", "enum": ["textures", "hdris", "models"]},
                "resolution": {"type": "string", "enum": ["1k", "2k"]},
            },
            "required": ["asset_id", "asset_type"],
        },
    },
    {
        "type": "function",
        "name": "set_polyhaven_texture",
        "description": "Auto-generate physical-scale box UVs and apply a downloaded Poly Haven PBR texture to a mesh object.",
        "parameters": {
            "type": "object",
            "properties": {
                "object_name": {"type": "string"},
                "texture_id": {"type": "string"},
                "uv_scale": {"type": "number"},
            },
            "required": ["object_name", "texture_id"],
        },
    },
    {
        "type": "function",
        "name": "import_and_fit_polyhaven_model",
        "description": "Download a Poly Haven CC0 3D model, flatten hierarchy, ground z_min, scale cleanly to target LiDAR 3D bounds, rotate by yaw_deg, and rename into `<target_group_name>__part_i` (or single joined mesh if `manip_*`).",
        "parameters": {
            "type": "object",
            "properties": {
                "asset_id": {"type": "string"},
                "target_group_name": {"type": "string"},
                "target_center_m": {"type": "array", "items": {"type": "number"}},
                "target_size_m": {"type": "array", "items": {"type": "number"}},
                "yaw_deg": {"type": "number"},
            },
            "required": ["asset_id", "target_group_name", "target_center_m", "target_size_m"],
        },
    },
    {
        "type": "function",
        "name": "audit_scene_geometry",
        "description": "Run BVHTree 3D triangle-mesh inter-object collision, below-floor, floating-support, and locked-camera audit.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "type": "function",
        "name": "render_preview_and_depth_audit",
        "description": "Render locked camera RGB + Raycast Z-Depth, compute Depth MAE/RMSE/<10cm%/SSIM, back-project MISSING/PHANTOM 3D world boxes, compute per-group CIE LAB luminance/warmth delta, auto-save checkpoint if collision-free, and show you the updated 2x2 diagnostic + optional 3D overview.",
        "parameters": {
            "type": "object",
            "properties": {
                "tag": {"type": "string"},
                "samples": {"type": "integer"},
                "render_overview": {"type": "boolean"},
            },
            "required": ["tag"],
        },
    },
    {
        "type": "function",
        "name": "rollback_checkpoint",
        "description": "Restore a previous verified `.blend` checkpoint by ckpt_id (e.g., 'ckpt_02') if a recent edit degraded Depth MAE, SSIM, or introduced bad geometry.",
        "parameters": {
            "type": "object",
            "properties": {"ckpt_id": {"type": "string"}},
            "required": ["ckpt_id"],
        },
    },
    {
        "type": "function",
        "name": "finish_reconstruction",
        "description": "Request final acceptance when YOU verify the scene is Sim-Ready (0 collisions, floor-standing furniture at Z=0, coverage >= 99.5%, primary structural planes within <= 6cm, full realistic proportions, natural materials, and crisp tabletop `manip_*` objects). Triggers the 4 exit gates including the Independent Sim-Ready VLM Auditor.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Concise factual summary of the reconstructed scene and key verifications."},
            },
            "required": ["summary"],
        },
    },
]


def _compact_prior_for_v2_prompt(prior: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "dataset": prior["dataset"],
        "frame_id": prior["frame_id"],
        "perception_mode": prior.get("perception_mode"),
        "coordinate_convention": prior["coordinate_convention"],
        "camera_calibration_locked": {
            "location_w": prior["camera_calibration"]["location_w"],
            "rgb_resolution": prior["camera_calibration"]["rgb_resolution"],
            "note": "RenderCam is already locked in Blender. NEVER modify it.",
        },
        "room_observed_bounds_m": prior["room_observed_bounds_m"],
        "walls": prior["walls"],
        "primary_table": prior["primary_table"],
        "arch_real_appearance": prior.get("arch_real_appearance", {}),
        "semantic_instances_3d": prior.get("semantic_instances_3d", []),
        "tabletop_clusters_3d": prior.get("tabletop_clusters_3d", []),
    }


def _run_independent_vlm_auditor(
    cli: Any,
    model: str,
    real_rgb_path: Path,
    latest_depth_audit: Dict[str, Any],
    latest_geom_audit: Dict[str, Any],
    reasoning_effort: Optional[str] = "xhigh",
) -> Dict[str, Any]:
    """
    独立无状态 VLM Auditor（Gym-Anything Creator/Auditor 隔离）：
    不传入任何 Creator 历史对话/借口，仅凭实拍图、渲染图、2x2 深度残差图、3D 俯视图与客观 JSON 做冷酷验收。
    """
    content: List[Dict[str, Any]] = [
        {
            "type": "input_text",
            "text": (
                "Audit this reconstructed indoor Real2Sim Blender scene with strict zero-tolerance criteria.\n"
                "Objective Geometry Audit:\n"
                + json.dumps(
                    {
                        k: latest_geom_audit.get(k)
                        for k in (
                            "passed",
                            "mesh_count",
                            "group_count",
                            "collision_count",
                            "below_floor_count",
                            "floating_count",
                            "disconnected_group_count",
                            "disconnected_groups",
                            "camera_locked_ok",
                        )
                    },
                    indent=2,
                )
                + "\nObjective RGB-D Macro Plane & Advisory Metrics:\n"
                + json.dumps(
                    {
                        "primary_planes_bias_cm": latest_depth_audit.get("primary_planes_bias_cm"),
                        "primary_planes_max_abs_bias_cm": latest_depth_audit.get("primary_planes_max_abs_bias_cm"),
                        "primary_planes_depth_ok": latest_depth_audit.get("primary_planes_depth_ok"),
                        "depth_coverage_pct": latest_depth_audit.get("depth_coverage_pct"),
                        "advisory_global_depth_mae_cm": latest_depth_audit.get("depth_mae_cm"),
                        "advisory_within_10cm_pct": latest_depth_audit.get("depth_within_10cm_pct"),
                        "rgb_ssim": latest_depth_audit.get("rgb_ssim"),
                        "advisory_major_hotspots": latest_depth_audit.get("residual_3d_hotspots"),
                        "per_group_photometric_diag": latest_depth_audit.get("per_group_photometric_diag"),
                    },
                    indent=2,
                )
            ),
        },
        {"type": "input_text", "text": "Image 1: Ground-Truth Real RGB-D Sensor Photo:"},
        {"type": "input_image", "image_url": _img_to_data_url(real_rgb_path, max_side=640)},
    ]
    sim_p = Path(latest_depth_audit.get("sim_rgb_path") or "")
    diag_p = Path(latest_depth_audit.get("diagnostic_2x2_path") or "")
    ov_p = Path(latest_depth_audit.get("overview_path") or "")
    if sim_p.is_file():
        content.append({"type": "input_text", "text": "Image 2: Creator's Rendered Blender Cycles Scene:"})
        content.append({"type": "input_image", "image_url": _img_to_data_url(sim_p, max_side=640)})
    if diag_p.is_file():
        content.append({"type": "input_text", "text": "Image 3: 2x2 Visual + Z-Depth Residual Diagnostic (cyan=MISSING_3D, magenta=PHANTOM_3D):"})
        content.append({"type": "input_image", "image_url": _img_to_data_url(diag_p, max_side=1024)})
    if ov_p.is_file():
        content.append({"type": "input_text", "text": "Image 4: Elevated 3D Overview:"})
        content.append({"type": "input_image", "image_url": _img_to_data_url(ov_p, max_side=640)})

    aud_reason = resolve_reasoning_request(model, reasoning_effort, wire_api="responses", is_routine_turn=False)
    aud_kwargs: Dict[str, Any] = {
        "model": model,
        "instructions": AUDITOR_SYSTEM_INSTRUCTIONS,
        "max_output_tokens": 6000,
        "input": [{"role": "user", "content": content}],
    }
    if aud_reason["responses_reasoning"] is not None:
        aud_kwargs["reasoning"] = aud_reason["responses_reasoning"]

    resp = None
    try:
        with cli.responses.stream(**aud_kwargs) as st:
            for _ in st:
                pass
            resp = st.get_final_response()
    except RuntimeError as exc:
        if "response.created" not in str(exc):
            raise
        raw_st = cli.responses.create(stream=True, **aud_kwargs)
        for ev in raw_st:
            if getattr(ev, "type", "") == "response.completed" and getattr(ev, "response", None) is not None:
                resp = ev.response
        if resp is None:
            raise RuntimeError("Raw SSE fallback completed without response.completed event")
    raw = (getattr(resp, "output_text", "") or "").strip()
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return {"approved": False, "visual_score_10": 0.0, "critical_issues": ["Auditor output unparseable"], "required_fixes": [raw[:400]]}
    try:
        verdict = json.loads(m.group(0))
        return {
            "approved": bool(verdict.get("approved", False)),
            "visual_score_10": float(verdict.get("sim_ready_score_10", verdict.get("visual_score_10", 0.0))),
            "critical_issues": list(verdict.get("critical_issues") or []),
            "required_fixes": list(verdict.get("required_fixes") or []),
        }
    except Exception as exc:
        return {"approved": False, "visual_score_10": 0.0, "critical_issues": [f"JSON parse error: {exc}"], "required_fixes": [raw[:400]]}


def _composite_score(depth_audit: Dict[str, Any]) -> float:
    """越低越优的客观综合进展标尺（主看 Depth MAE cm，辅看 SSIM 与覆盖率）。"""
    mae = float(depth_audit.get("depth_mae_cm", 999.0))
    ssim = float(depth_audit.get("rgb_ssim", 0.0))
    cov = float(depth_audit.get("depth_coverage_pct", 0.0))
    cov_pen = max(0.0, 99.5 - cov) * 4.0
    return round(mae - 20.0 * ssim + cov_pen, 3)


def _introspect_live_scene(mcp: BlenderMCPClient) -> Dict[str, Any]:
    """只读内省当前场景全部物体组 AABB、材质与灯光，固定钉在工作记忆里杜绝重复查询死循环。"""
    resp = mcp.execute_code(
        '''
import bpy, json
from mathutils import Vector

scene = bpy.context.scene
bpy.context.view_layer.update()
groups = {}
for o in scene.objects:
    if o.type != 'MESH' or o.hide_render or not o.data:
        continue
    cur = o
    while cur.parent is not None:
        cur = cur.parent
    grp = cur.name.split("__", 1)[0] if "__" in cur.name else cur.name
    pts = [o.matrix_world @ Vector(b) for b in o.bound_box]
    bmin = [min(p[i] for p in pts) for i in range(3)]
    bmax = [max(p[i] for p in pts) for i in range(3)]
    if grp not in groups:
        groups[grp] = {"bmin": bmin, "bmax": bmax, "objs": [o.name]}
    else:
        g = groups[grp]
        g["bmin"] = [min(g["bmin"][i], bmin[i]) for i in range(3)]
        g["bmax"] = [max(g["bmax"][i], bmax[i]) for i in range(3)]
        g["objs"].append(o.name)

group_summary = {}
for grp, g in sorted(groups.items()):
    ctr = [round(0.5 * (g["bmin"][i] + g["bmax"][i]), 3) for i in range(3)]
    sz = [round(g["bmax"][i] - g["bmin"][i], 3) for i in range(3)]
    group_summary[grp] = {"objs": g["objs"][:6], "n_objs": len(g["objs"]), "center_m": ctr, "size_m": sz, "z_min": round(g["bmin"][2], 3), "z_max": round(g["bmax"][2], 3)}

mats = []
for m in bpy.data.materials:
    if m.users == 0:
        continue
    mi = {"name": m.name}
    if m.use_nodes and m.node_tree:
        bsdf = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf:
            bc = bsdf.inputs['Base Color']
            mi["base_color"] = [round(float(v), 3) for v in bc.default_value[:3]]
            mi["bc_linked"] = bc.is_linked
            mi["roughness"] = round(float(bsdf.inputs['Roughness'].default_value), 3)
            mi["metallic"] = round(float(bsdf.inputs['Metallic'].default_value), 3)
    mats.append(mi)

lights = [
    {"name": o.name, "type": o.data.type, "loc": [round(float(v), 3) for v in o.location], "energy": round(float(o.data.energy), 1)}
    for o in scene.objects if o.type == 'LIGHT'
]
print("__PINNED_STATE__" + json.dumps({"groups": group_summary, "materials": mats[:28], "lights": lights}))
''',
        step_label="harness_pinned_introspect",
        trusted_harness=True,
    )
    return mcp._extract_tagged_json(resp, "__PINNED_STATE__") or {}


def run_rgbd_mcp_real2sim(
    scene_dir: Path,
    out_dir: Path,
    max_turns: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    enable_polyhaven: Optional[bool] = None,
    target_plane_bias_cm: Optional[float] = None,
    target_coverage_pct: Optional[float] = None,
    resume_checkpoint: Optional[Path] = None,
    config: Optional[HarnessConfig] = None,
    llm_turn_fn: Optional[Callable[[int, str, List[Any]], Dict[str, Any]]] = None,
    auditor_fn: Optional[Callable[[Path, Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    运行 Real2Sim Agent Harness V2 端到端闭环：
    - 配置单一真源：`HarnessConfig`（`max_turns_circuit_breaker` 仅作宿主后台静默熔断，绝不向模型泄露）
    - 支持 `llm_turn_fn` / `auditor_fn` 依赖注入，供 L2 Mock-LLM 全链路彩排零 API 成本跑通真实状态机与 Blender-MCP。
    """
    cfg = config or HarnessConfig()
    eff_max_turns = int(max_turns if max_turns is not None else cfg.max_turns_circuit_breaker)
    eff_plane_bias = float(target_plane_bias_cm if target_plane_bias_cm is not None else cfg.target_plane_bias_cm)
    eff_cov = float(target_coverage_pct if target_coverage_pct is not None else cfg.target_coverage_pct)
    eff_polyhaven = bool(enable_polyhaven if enable_polyhaven is not None else cfg.enable_polyhaven)
    effort_cfg = (reasoning_effort or os.getenv("LLM_REASONING_EFFORT", cfg.reasoning_effort)).strip() or cfg.reasoning_effort
    cfg = HarnessConfig(
        max_turns_circuit_breaker=eff_max_turns,
        target_plane_bias_cm=eff_plane_bias,
        target_coverage_pct=eff_cov,
        min_manip_objects=cfg.min_manip_objects,
        keep_recent_turns=cfg.keep_recent_turns,
        read_only_guard_streak=cfg.read_only_guard_streak,
        compact_code_char_limit=cfg.compact_code_char_limit,
        preview_samples=cfg.preview_samples,
        gate_check_samples=cfg.gate_check_samples,
        final_samples=cfg.final_samples,
        enable_polyhaven=eff_polyhaven,
        reasoning_effort=effort_cfg,
        auditor_reasoning_effort=cfg.auditor_reasoning_effort,
        max_output_tokens=cfg.max_output_tokens,
    )

    scene_dir = Path(scene_dir)
    out_dir = Path(out_dir)
    prior_dir = out_dir / "prior"
    renders_dir = out_dir / "renders"
    ckpt_dir = out_dir / "checkpoints"
    frozen_dir = out_dir / "frozen_delivery"
    for d in (prior_dir, renders_dir, ckpt_dir, frozen_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. 加载或生成语义实例级 3D 先验
    prior_json = prior_dir / "rgbd_geometry_prior.json"
    if prior_json.exists():
        prior = json.loads(prior_json.read_text(encoding="utf-8"))
        if not prior.get("semantic_instances_3d") and llm_turn_fn is None:
            prior = extract_rgbd_geometry_prior(scene_dir=scene_dir, out_dir=prior_dir)
        else:
            print(f"[PRIOR-V2] Reused semantic 3D prior ({len(prior.get('semantic_instances_3d', []))} instances): {prior_json}", flush=True)
    else:
        print("[PRIOR-V2] Extracting semantic 3D prior...", flush=True)
        prior = extract_rgbd_geometry_prior(scene_dir=scene_dir, out_dir=prior_dir)

    cli = None
    model = (model_name or os.getenv("LLM_MODEL", "gpt-6.3-astra")).strip() if llm_turn_fn is None else "mock-llm"
    if llm_turn_fn is None:
        import httpx
        from openai import OpenAI

        api_key = os.getenv("LLM_API_KEY", "").strip()
        base_url = _normalize_base_url(os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"))
        if not api_key:
            raise ValueError("LLM_API_KEY missing in environment/.env")
        cli = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=httpx.Timeout(connect=30.0, read=180.0, write=60.0, pool=30.0),
        )

    t_start = time.perf_counter()
    with BlenderMCPSession(enable_polyhaven=cfg.enable_polyhaven) as mcp:
        addon_info = mcp.get_addon_info()
        print(
            f"[MCP-V2] Official addon live: {addon_info.get('result', {}).get('name')} "
            f"v{addon_info.get('result', {}).get('addon_version')} (protocol {addon_info.get('result', {}).get('protocol_version')})",
            flush=True,
        )

        cam_cal = prior["camera_calibration"]
        if resume_checkpoint and Path(resume_checkpoint).is_file():
            rb_res = mcp.rollback_checkpoint(Path(resume_checkpoint))
            print(f"[MCP-V2] Resumed from verified checkpoint {resume_checkpoint.name}: {rb_res}", flush=True)

        cam_setup = mcp.setup_locked_sensor_camera(
            cam_location=cam_cal["location_w"],
            cam_rotation_matrix_3x3=cam_cal["blender_rotation_matrix_3x3"],
            rgb_intrinsics=cam_cal["rgb_intrinsics"],
            render_width=cam_cal["rgb_resolution"][0],
            render_height=cam_cal["rgb_resolution"][1],
        )
        print(f"[MCP-V2] Locked sensor camera ready: {(cam_setup.get('result') or {}).get('result', '').strip()}", flush=True)

        overlay_p = Path(prior["artifacts"].get("semantic_3d_overlay_path") or prior["artifacts"]["sam_3d_overlay_path"])
        # 实测验证的 Prompt Cache 前缀布局：
        #   - 静态契约放在 input[0] (role='developer')，而非仅放 instructions=，命中真实 KV 缓存!
        #   - 固定参考图+先验 JSON 放在 input[1]
        #   - prompt_cache_key=每会话固定 UUID + store=False (不传 prompt_cache_retention="24h")
        #   - 动态 pinned_text 与最新诊断图追加到 TAIL，确保历史轮次字节级不变、全量命中缓存!
        session_cache_key = f"r2s-v2-{uuid.uuid4()}"
        static_developer_msg = {
            "role": "developer",
            "content": [{"type": "input_text", "text": CREATOR_SYSTEM_INSTRUCTIONS}],
        }
        base_user_msg = {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": (
                        "Reconstruct this real indoor RGB-D scene inside the live Blender-MCP V2 session (Sim-Ready Route A).\n"
                        f"Exit acceptance gates before calling `finish_reconstruction`: 0 BVHTree collisions, 0 below_floor, 0 floating "
                        f"(ALL floor-standing furniture MUST touch Z=0 directly!), locked camera intact, depth_coverage >= {cfg.target_coverage_pct}%, "
                        f"major structural planes (wall/floor/table) median |signed_bias_cm| <= {cfg.target_plane_bias_cm}cm, "
                        f"clean joined `manip_*` tabletop rigid objects, AND approval by the Independent Sim-Ready VLM Auditor.\n"
                        "Global Depth MAE & hotspots are ADVISORY ONLY — NEVER shrink occluded chairs or narrow edge-clipped doors or paint wood neon orange!\n"
                        "EFFICIENCY RULE: A live Pinned Working-Memory Snapshot (all current object groups, AABBs, materials, lights, "
                        "primary plane biases, and LAB color deltas) is ALWAYS provided automatically every turn — "
                        "do NOT waste turns calling get_scene_info/get_object_info/inspect scripts repeatedly! Act decisively with `execute_blender_code` / Poly Haven, then verify.\n"
                        "Sensor-derived semantic 3D prior JSON (0 human coords, 0 GT 3D boxes):\n"
                        + json.dumps(_compact_prior_for_v2_prompt(prior), indent=2)
                    ),
                },
                {"type": "input_text", "text": "Image 1: Real RGB-D Sensor Photo (Ground-Truth Visual Target):"},
                {"type": "input_image", "image_url": _img_to_data_url(scene_dir / "rgb.png", max_side=640)},
                {"type": "input_text", "text": "Image 2: Semantic Instance 3D Overlay (VLM Box + SAM Predictor + LiDAR):"},
                {"type": "input_image", "image_url": _img_to_data_url(overlay_p, max_side=640)},
                {"type": "input_text", "text": "Image 3: Real LiDAR Top-Down Metric Floorplan (X-Y meters, +Y = Back Wall):"},
                {"type": "input_image", "image_url": _img_to_data_url(Path(prior["artifacts"]["lidar_topdown_map_path"]), max_side=720)},
            ],
        }

        # Harness V2 状态机变量（含钉住的工作记忆与反空转滞留守卫）
        recent_turn_blocks: List[List[Dict[str, Any]]] = []
        compacted_ledger: List[str] = []
        latest_visual_items: List[Dict[str, Any]] = []
        turn_logs: List[Dict[str, Any]] = []
        checkpoints: Dict[str, Dict[str, Any]] = {}
        best_ckpt_id: Optional[str] = None
        best_score: float = 1e9
        latest_depth_audit: Optional[Dict[str, Any]] = None
        latest_geom_audit: Optional[Dict[str, Any]] = None
        dirty_since_last_render: bool = True
        pinned_scene_state: Dict[str, Any] = _introspect_live_scene(mcp)
        auditor_verdicts: List[Dict[str, Any]] = []
        read_only_streak: int = 0
        blind_edit_streak: int = 0
        total_itok = 0
        total_cached_tok = 0
        total_rtok = 0
        total_otok = 0
        audit_rejections = 0
        ast_rejections = 0
        rollbacks_performed = 0
        circuit_breaker_triggered = False
        final_agent_summary = ""
        KEEP_RECENT_TURNS = cfg.keep_recent_turns

        # 若从已有 Checkpoint 恢复，先立即渲染一张带最新 V2 俯视图与 3D 残差框的基线诊断图，作为 Turn 1 起点！
        if resume_checkpoint and Path(resume_checkpoint).is_file():
            latest_geom_audit = mcp.audit_scene_geometry()
            latest_depth_audit = mcp.render_camera_and_depth_audit(
                real_rgb_path=scene_dir / "rgb.png",
                real_depth_mm_path=scene_dir / "depth_mm.png",
                depth_intrinsics=prior["camera_calibration"]["depth_intrinsics"],
                out_dir=renders_dir,
                tag="resume_baseline",
                samples=20,
                render_overview=True,
            )
            dirty_since_last_render = False
            sc0 = _composite_score(latest_depth_audit)
            if latest_geom_audit.get("passed"):
                checkpoints["ckpt_01"] = {
                    "path": str(Path(resume_checkpoint).resolve()),
                    "tag": "resume_baseline",
                    "mae_cm": latest_depth_audit["depth_mae_cm"],
                    "within_10cm_pct": latest_depth_audit["depth_within_10cm_pct"],
                    "cov_pct": latest_depth_audit["depth_coverage_pct"],
                    "ssim": latest_depth_audit["rgb_ssim"],
                    "score": sc0,
                }
                best_ckpt_id = "ckpt_01"
                best_score = sc0
            print(
                f"[MCP-V2] Resume baseline render: geom_pass={latest_geom_audit.get('passed')} "
                f"disc={latest_geom_audit.get('disconnected_group_count', 0)} "
                f"MAE={latest_depth_audit['depth_mae_cm']}cm "
                f"(<10cm={latest_depth_audit['depth_within_10cm_pct']}%, cov={latest_depth_audit['depth_coverage_pct']}%) "
                f"SSIM={latest_depth_audit['rgb_ssim']} hotspots={len(latest_depth_audit.get('residual_3d_hotspots', []))}",
                flush=True,
            )
            latest_visual_items = [
                {"type": "input_text", "text": "[resume_baseline] 2x2 Visual & 3D Depth Residual Diagnostic (cyan=MISSING, magenta=PHANTOM):"},
                {"type": "input_image", "image_url": _img_to_data_url(Path(latest_depth_audit["diagnostic_2x2_path"]), max_side=1024, quality=88)},
            ]
            if latest_depth_audit.get("overview_path"):
                latest_visual_items.append({"type": "input_text", "text": "[resume_baseline] Elevated 3D Overview (ceiling hidden for clear inspection):"})
                latest_visual_items.append({"type": "input_image", "image_url": _img_to_data_url(Path(latest_depth_audit["overview_path"]), max_side=640, quality=88)})

        for turn in range(1, cfg.max_turns_circuit_breaker + 1):
            # Codex 风格 append-only 前缀缓存布局：
            # [static developer] -> [static base_user_msg] -> [append-only recent_turn_blocks] -> [tail pinned state + latest images]
            inp_messages: List[Any] = [static_developer_msg, base_user_msg]
            for blk in recent_turn_blocks[-KEEP_RECENT_TURNS:]:
                inp_messages.extend(blk)

            pinned_payload: Dict[str, Any] = {
                "live_scene_state": pinned_scene_state,
                "checkpoints": {k: {fk: v[fk] for fk in ("tag", "mae_cm", "within_10cm_pct", "cov_pct", "ssim", "score")} for k, v in checkpoints.items()},
                "best_checkpoint": best_ckpt_id,
            }
            if latest_geom_audit is not None:
                pinned_payload["latest_geometry_audit"] = {
                    k: latest_geom_audit.get(k)
                    for k in (
                        "passed",
                        "collision_count",
                        "collisions",
                        "below_floor",
                        "floating",
                        "disconnected_group_count",
                        "disconnected_groups",
                        "camera_locked_ok",
                    )
                }
            if latest_depth_audit is not None:
                pinned_payload["latest_depth_and_photometric_audit"] = {
                    k: latest_depth_audit.get(k)
                    for k in (
                        "tag",
                        "primary_planes_bias_cm",
                        "primary_planes_max_abs_bias_cm",
                        "primary_planes_depth_ok",
                        "depth_coverage_pct",
                        "rgb_ssim",
                        "depth_mae_cm",
                        "depth_within_10cm_pct",
                        "residual_3d_hotspots",
                        "per_group_depth_diag",
                        "per_group_photometric_diag",
                    )
                }
            if auditor_verdicts:
                pinned_payload["latest_independent_auditor_verdict"] = auditor_verdicts[-1]

            pinned_text = "[PINNED LIVE WORKING MEMORY — ALWAYS UP-TO-DATE, NEVER EVICTED]\n" + json.dumps(pinned_payload, indent=2)
            if compacted_ledger:
                pinned_text += "\n\n[COMPACTED EXECUTION LEDGER]\n" + "\n".join(compacted_ledger[-25:])
            if read_only_streak >= cfg.read_only_guard_streak:
                pinned_text += (
                    "\n\n[HARNESS ANTI-LOOP GUARD] You have spent "
                    f"{read_only_streak} consecutive turns ONLY inspecting without modifying geometry/materials! "
                    "ALL current object bounds, materials, lights, 3D MISSING/PHANTOM hotspots, and CIE LAB color deltas are ALREADY pinned above. "
                    "STOP inspecting — immediately call `execute_blender_code` (or `set_polyhaven_texture` / `rollback_checkpoint`) to fix the listed errors now!"
                )
            if blind_edit_streak >= 2:
                pinned_text += (
                    "\n\n[HARNESS BLIND-EDIT GUARD] You have modified geometry for "
                    f"{blind_edit_streak} consecutive turns WITHOUT rendering or requesting audit! "
                    "You CANNOT verify your edits blindly — in THIS turn, immediately call `render_preview_and_depth_audit` "
                    "(or `finish_reconstruction` if your latest render already satisfies all gates and Auditor items)!"
                )
            inp_messages.append({"role": "user", "content": [{"type": "input_text", "text": pinned_text}]})
            if latest_visual_items:
                inp_messages.append({"role": "user", "content": latest_visual_items})

            # 思考强度精确映射：遵循模型能力表与用户档位，绝不把 low/medium 反向拉高到 high；不支持时自动省略 reasoning
            is_routine_turn = not (turn == 1 or latest_depth_audit is not None or bool(auditor_verdicts))
            resolved_r = resolve_reasoning_request(model, effort_cfg, wire_api="responses", is_routine_turn=is_routine_turn)
            turn_effort = resolved_r["effective_effort"]

            print(
                f"\n[V2 TURN {turn:02d}] Calling {model} (effort={turn_effort}, ledger={len(compacted_ledger)}, recent_blks={len(recent_turn_blocks[-KEEP_RECENT_TURNS:])})...",
                flush=True,
            )
            t_call = time.perf_counter()
            if llm_turn_fn is not None:
                mock_out = llm_turn_fn(turn, turn_effort, inp_messages)
                itok = int(mock_out.get("input_tokens", 0))
                ctok = int(mock_out.get("cached_tokens", 0))
                rtok = int(mock_out.get("reasoning_tokens", 0))
                otok = int(mock_out.get("output_tokens", 0))
                fcalls = list(mock_out.get("function_calls") or [])
                out_text = str(mock_out.get("output_text") or "").strip()
            else:
                assert cli is not None
                resp = None
                stream_kwargs: Dict[str, Any] = {
                    "model": model,
                    "instructions": "Follow the developer system contract in the first message strictly.",
                    "prompt_cache_key": session_cache_key,
                    "store": False,
                    "max_output_tokens": cfg.max_output_tokens,
                    "tools": MCP_V2_TOOLS_SCHEMA,
                    "input": inp_messages,
                }
                if resolved_r["responses_reasoning"] is not None:
                    stream_kwargs["reasoning"] = resolved_r["responses_reasoning"]
                for retry in range(3):
                    try:
                        seen_created = False
                        seen_reason = False
                        seen_fc = False
                        delta_chars = 0
                        next_mark = 1200
                        try:
                            with cli.responses.stream(**stream_kwargs) as st:
                                for ev in st:
                                    ev_t = getattr(ev, "type", "")
                                    if ev_t == "response.created" and not seen_created:
                                        seen_created = True
                                        print(f"  [SSE] created (+{time.perf_counter() - t_call:.1f}s)", flush=True)
                                    elif "reasoning" in ev_t and not seen_reason:
                                        seen_reason = True
                                        print(f"  [SSE] reasoning (+{time.perf_counter() - t_call:.1f}s)", flush=True)
                                    elif ev_t == "response.function_call_arguments.delta":
                                        if not seen_fc:
                                            seen_fc = True
                                            print(f"  [SSE] streaming tool args (+{time.perf_counter() - t_call:.1f}s)", flush=True)
                                        delta_chars += len(getattr(ev, "delta", "") or "")
                                        if delta_chars >= next_mark:
                                            print(f"  [SSE] tool args {delta_chars} chars (+{time.perf_counter() - t_call:.1f}s)", flush=True)
                                            next_mark += 1500
                                    elif "error" in ev_t or "failed" in ev_t:
                                        print(f"  [STREAM EVENT] {ev_t}: {ev}", flush=True)
                                resp = st.get_final_response()
                        except RuntimeError as sse_exc:
                            if "response.created" not in str(sse_exc):
                                raise
                            print("  [SSE] custom pre-created event detected; switching to raw SSE stream...", flush=True)
                            raw_st = cli.responses.create(stream=True, **stream_kwargs)
                            for ev in raw_st:
                                ev_t = getattr(ev, "type", "")
                                if ev_t == "response.created" and not seen_created:
                                    seen_created = True
                                    print(f"  [SSE] created (+{time.perf_counter() - t_call:.1f}s)", flush=True)
                                elif "reasoning" in ev_t and not seen_reason:
                                    seen_reason = True
                                    print(f"  [SSE] reasoning (+{time.perf_counter() - t_call:.1f}s)", flush=True)
                                elif ev_t == "response.function_call_arguments.delta":
                                    if not seen_fc:
                                        seen_fc = True
                                        print(f"  [SSE] streaming tool args (+{time.perf_counter() - t_call:.1f}s)", flush=True)
                                    delta_chars += len(getattr(ev, "delta", "") or "")
                                    if delta_chars >= next_mark:
                                        print(f"  [SSE] tool args {delta_chars} chars (+{time.perf_counter() - t_call:.1f}s)", flush=True)
                                        next_mark += 1500
                                elif ev_t == "response.completed" and getattr(ev, "response", None) is not None:
                                    resp = ev.response
                            if resp is None:
                                raise RuntimeError("Raw SSE stream ended without response.completed")
                        break
                    except Exception as exc:
                        print(f"  [WARN] Stream retry {retry + 1}/3: {exc}", flush=True)
                        if retry == 2:
                            raise
                        time.sleep(3.0)

                assert resp is not None
                usage = getattr(resp, "usage", None)
                itok = int(getattr(usage, "input_tokens", 0) or 0)
                ctok = int(getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", 0) or 0)
                rtok = int(getattr(getattr(usage, "output_tokens_details", None), "reasoning_tokens", 0) or 0)
                otok = int(getattr(usage, "output_tokens", 0) or 0)
                fcalls = [it for it in (getattr(resp, "output", None) or []) if getattr(it, "type", None) == "function_call"]
                out_text = (getattr(resp, "output_text", "") or "").strip()
            dt_call = time.perf_counter() - t_call
            total_itok += itok
            total_cached_tok += ctok
            total_rtok += rtok
            total_otok += otok
            hit_pct = (ctok / itok * 100.0) if itok > 0 else 0.0
            print(
                f"  -> {dt_call:.1f}s | in={itok} cached={ctok} ({hit_pct:.1f}%) rtok={rtok} otok={otok} | calls={[fc.name for fc in fcalls]}",
                flush=True,
            )

            turn_entry: Dict[str, Any] = {
                "turn": turn,
                "effort": turn_effort,
                "duration_s": round(dt_call, 2),
                "input_tokens": itok,
                "cached_tokens": ctok,
                "cache_hit_pct": round(hit_pct, 1),
                "reasoning_tokens": rtok,
                "output_tokens": otok,
                "tool_calls": [],
                "assistant_text_preview": out_text[:300],
            }

            # 如果模型没调任何工具但发了纯文本，提醒其使用 finish_reconstruction 或继续工具调用
            if not fcalls:
                blk = [
                    {"role": "assistant", "content": [{"type": "output_text", "text": out_text or "Thinking."}]},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": "If you are finished, call `finish_reconstruction(summary=...)` to trigger the 4 exit gates and Independent Auditor. Otherwise continue invoking Blender-MCP tools.",
                            }
                        ],
                    },
                ]
                recent_turn_blocks.append(blk)
                turn_logs.append(turn_entry)
                continue

            turn_call_items: List[Dict[str, Any]] = []
            turn_output_items: List[Dict[str, Any]] = []
            turn_new_images: List[Tuple[str, Path]] = []
            ledger_bits: List[str] = []
            approved_and_finished = False

            for fc in fcalls:
                turn_call_items.append({"type": "function_call", "call_id": fc.call_id, "name": fc.name, "arguments": fc.arguments or "{}"})
                try:
                    fargs = json.loads(fc.arguments or "{}")
                except Exception:
                    fargs = {}

                if fc.name == "execute_blender_code":
                    lbl = str(fargs.get("step_label") or f"turn_{turn}_code")
                    res = mcp.execute_code(str(fargs.get("code") or ""), step_label=lbl, trusted_harness=False)
                    if res.get("status") == "blocked_by_ast_audit":
                        ast_rejections += 1
                    if res.get("status") == "success":
                        dirty_since_last_render = True
                        out_s = str((res.get("result") or {}).get("result") or "")[:1000]
                        t_res = {"status": "success", "step_label": lbl, "stdout": out_s}
                    else:
                        t_res = res
                    print(f"    [execute_blender_code:{lbl}] status={t_res.get('status')}", flush=True)
                    ledger_bits.append(f"code({lbl})={t_res.get('status')}")

                elif fc.name == "get_scene_info":
                    t_res = mcp.get_scene_info()
                    ledger_bits.append("get_scene_info")

                elif fc.name == "get_object_info":
                    t_res = mcp.get_object_info(str(fargs.get("name", "")))
                    ledger_bits.append(f"get_object_info({fargs.get('name')})")

                elif fc.name == "search_polyhaven_assets":
                    resp_ph = mcp.search_polyhaven_assets(
                        asset_type=str(fargs.get("asset_type", "textures")),
                        query=str(fargs.get("query", "")),
                        limit=int(fargs.get("limit", 6)),
                    )
                    if resp_ph.get("status") == "success" and isinstance(resp_ph.get("result"), dict):
                        assets = resp_ph["result"].get("assets", [])
                        t_res = {
                            "status": "success",
                            "assets": [{"id": a.get("id"), "name": a.get("name"), "categories": (a.get("categories") or [])[:3]} for a in assets[:8]],
                        }
                    else:
                        t_res = resp_ph
                    print(f"    [search_polyhaven:{fargs.get('query')}] n={len(t_res.get('assets', []))}", flush=True)
                    ledger_bits.append(f"ph_search({fargs.get('query')})")

                elif fc.name == "download_polyhaven_asset":
                    t_res = mcp.download_polyhaven_asset(
                        asset_id=str(fargs.get("asset_id", "")),
                        asset_type=str(fargs.get("asset_type", "textures")),
                        resolution=str(fargs.get("resolution", "1k")),
                    )
                    print(f"    [download_polyhaven:{fargs.get('asset_id')}] status={t_res.get('status')}", flush=True)
                    ledger_bits.append(f"ph_dl({fargs.get('asset_id')})={t_res.get('status')}")

                elif fc.name == "set_polyhaven_texture":
                    t_res = mcp.set_texture(
                        object_name=str(fargs.get("object_name", "")),
                        texture_id=str(fargs.get("texture_id", "")),
                        uv_scale=float(fargs.get("uv_scale", 1.0)),
                    )
                    if t_res.get("status") == "success":
                        dirty_since_last_render = True
                    print(f"    [set_polyhaven_texture:{fargs.get('object_name')}<-{fargs.get('texture_id')}] status={t_res.get('status')}", flush=True)
                    ledger_bits.append(f"set_tex({fargs.get('object_name')}<-{fargs.get('texture_id')})")

                elif fc.name == "import_and_fit_polyhaven_model":
                    t_res = mcp.import_and_fit_polyhaven_model(
                        asset_id=str(fargs.get("asset_id", "")),
                        target_group_name=str(fargs.get("target_group_name", "asset")),
                        target_center_m=list(fargs.get("target_center_m") or [0.0, 0.0, 0.5]),
                        target_size_m=list(fargs.get("target_size_m") or [0.5, 0.5, 0.5]),
                        yaw_deg=float(fargs.get("yaw_deg", 0.0)),
                    )
                    if t_res.get("ok"):
                        dirty_since_last_render = True
                    print(f"    [import_fit_model:{fargs.get('asset_id')}->{fargs.get('target_group_name')}] ok={t_res.get('ok')}", flush=True)
                    ledger_bits.append(f"fit_model({fargs.get('asset_id')}->{fargs.get('target_group_name')})")

                elif fc.name == "audit_scene_geometry":
                    t_res = mcp.audit_scene_geometry()
                    latest_geom_audit = t_res
                    if not t_res.get("passed"):
                        audit_rejections += 1
                    print(
                        f"    [audit] passed={t_res.get('passed')} meshes={t_res.get('mesh_count')} groups={t_res.get('group_count')} "
                        f"col={t_res.get('collision_count')} below={t_res.get('below_floor_count')} "
                        f"float={t_res.get('floating_count')} disc={t_res.get('disconnected_group_count', 0)}",
                        flush=True,
                    )
                    ledger_bits.append(
                        f"audit(pass={t_res.get('passed')},col={t_res.get('collision_count')},disc={t_res.get('disconnected_group_count', 0)})"
                    )

                elif fc.name == "render_preview_and_depth_audit":
                    tag = str(fargs.get("tag") or f"t{turn:02d}")
                    samples = max(8, min(64, int(fargs.get("samples", 18))))
                    render_ov = bool(fargs.get("render_overview", True))
                    # 先跑一次快速几何审计确保掌握碰撞状态
                    g_now = mcp.audit_scene_geometry()
                    latest_geom_audit = g_now
                    res_d = mcp.render_camera_and_depth_audit(
                        real_rgb_path=scene_dir / "rgb.png",
                        real_depth_mm_path=scene_dir / "depth_mm.png",
                        depth_intrinsics=prior["camera_calibration"]["depth_intrinsics"],
                        out_dir=renders_dir,
                        tag=tag,
                        samples=samples,
                        render_overview=render_ov,
                    )
                    t_res = dict(res_d)
                    if res_d.get("ok"):
                        dirty_since_last_render = False
                        latest_depth_audit = res_d
                        score_now = _composite_score(res_d)
                        # 自动保存无穿模 Checkpoint 并检测是否发生指标退化
                        if g_now.get("passed"):
                            ck_id = f"ckpt_{len(checkpoints) + 1:02d}"
                            ck_path = ckpt_dir / f"{ck_id}_{tag}.blend"
                            mcp.save_checkpoint(ck_path)
                            checkpoints[ck_id] = {
                                "path": str(ck_path),
                                "tag": tag,
                                "mae_cm": res_d["depth_mae_cm"],
                                "within_10cm_pct": res_d["depth_within_10cm_pct"],
                                "cov_pct": res_d["depth_coverage_pct"],
                                "ssim": res_d["rgb_ssim"],
                                "score": score_now,
                            }
                            t_res["saved_checkpoint_id"] = ck_id
                            if score_now < best_score:
                                best_score = score_now
                                best_ckpt_id = ck_id
                                t_res["is_new_best_checkpoint"] = True
                            elif best_ckpt_id and res_d["depth_mae_cm"] > checkpoints[best_ckpt_id]["mae_cm"] + 5.0:
                                t_res["regression_warning"] = (
                                    f"ADVISORY REGRESSION: MAE jumped >5cm vs best checkpoint '{best_ckpt_id}' "
                                    f"(MAE={checkpoints[best_ckpt_id]['mae_cm']}cm, SSIM={checkpoints[best_ckpt_id]['ssim']}). "
                                    f"Consider rollback_checkpoint(ckpt_id='{best_ckpt_id}') only if the visual result got worse."
                                )
                        print(
                            f"    [render:{tag}] MAE={res_d['depth_mae_cm']}cm (<10cm={res_d['depth_within_10cm_pct']}%, cov={res_d['depth_coverage_pct']}%) "
                            f"SSIM={res_d['rgb_ssim']} hotspots={len(res_d.get('residual_3d_hotspots', []))} score={score_now} best={best_ckpt_id}",
                            flush=True,
                        )
                        ledger_bits.append(f"render({tag}:MAE={res_d['depth_mae_cm']}cm,<10={res_d['depth_within_10cm_pct']}%,SSIM={res_d['rgb_ssim']})")
                        if res_d.get("diagnostic_2x2_path"):
                            turn_new_images.append((f"[{tag}] 2x2 Visual & 3D Depth Residual Diagnostic (cyan=MISSING, magenta=PHANTOM)", Path(res_d["diagnostic_2x2_path"])))
                        if res_d.get("overview_path"):
                            turn_new_images.append((f"[{tag}] Elevated 3D Overview", Path(res_d["overview_path"])))
                    t_res.pop("sim_rgb_path", None)
                    t_res.pop("diagnostic_2x2_path", None)
                    t_res.pop("overview_path", None)

                elif fc.name == "rollback_checkpoint":
                    ck_id = str(fargs.get("ckpt_id", ""))
                    if ck_id not in checkpoints:
                        t_res = {"ok": False, "error": f"Unknown ckpt_id '{ck_id}'. Available: {list(checkpoints.keys())}"}
                    else:
                        t_res = mcp.rollback_checkpoint(Path(checkpoints[ck_id]["path"]))
                        if t_res.get("ok"):
                            rollbacks_performed += 1
                            dirty_since_last_render = True
                    print(f"    [rollback:{ck_id}] ok={t_res.get('ok')}", flush=True)
                    ledger_bits.append(f"rollback({ck_id})={t_res.get('ok')}")

                elif fc.name == "finish_reconstruction":
                    # 触发四道硬退出门禁 + 独立无状态 VLM Auditor！
                    summary_arg = str(fargs.get("summary") or "")
                    g_final = mcp.audit_scene_geometry()
                    latest_geom_audit = g_final

                    # 若最新修改后还未渲染，自动补跑一次渲染验收
                    if dirty_since_last_render or latest_depth_audit is None:
                        latest_depth_audit = mcp.render_camera_and_depth_audit(
                            real_rgb_path=scene_dir / "rgb.png",
                            real_depth_mm_path=scene_dir / "depth_mm.png",
                            depth_intrinsics=prior["camera_calibration"]["depth_intrinsics"],
                            out_dir=renders_dir,
                            tag=f"gate_check_t{turn:02d}",
                            samples=cfg.gate_check_samples,
                            render_overview=True,
                        )
                        dirty_since_last_render = False
                        if latest_depth_audit.get("diagnostic_2x2_path"):
                            turn_new_images.append((f"[gate_check_t{turn:02d}] Latest 2x2 Diagnostic", Path(latest_depth_audit["diagnostic_2x2_path"])))
                        if latest_depth_audit.get("overview_path"):
                            turn_new_images.append((f"[gate_check_t{turn:02d}] Latest Overview", Path(latest_depth_audit["overview_path"])))

                    gate_failures, _ = evaluate_exit_gates(g_final, latest_depth_audit, cfg)

                    # 门禁 D：仅当前三道硬门禁全通过时调用独立无状态 VLM Auditor！
                    auditor_res = None
                    if not gate_failures:
                        print("    [AUDITOR] Gates A/B/C PASSED! Invoking Independent Stateless VLM Auditor...", flush=True)
                        if auditor_fn is not None:
                            auditor_res = auditor_fn(scene_dir / "rgb.png", latest_depth_audit, g_final)
                        else:
                            auditor_res = _run_independent_vlm_auditor(
                                cli=cli,
                                model=model,
                                real_rgb_path=scene_dir / "rgb.png",
                                latest_depth_audit=latest_depth_audit,
                                latest_geom_audit=g_final,
                                reasoning_effort=cfg.auditor_reasoning_effort,
                            )
                        auditor_verdicts.append({"turn": turn, **auditor_res})
                        print(
                            f"    [AUDITOR VERDICT] approved={auditor_res['approved']} score={auditor_res['visual_score_10']}/10 "
                            f"issues={len(auditor_res['critical_issues'])}",
                            flush=True,
                        )
                        if not auditor_res["approved"]:
                            gate_failures.append("GATE_D_INDEPENDENT_AUDITOR_REJECTED")

                    if gate_failures:
                        audit_rejections += 1
                        print(f"    [FINISH REJECTED] {gate_failures}", flush=True)
                        t_res = {
                            "accepted": False,
                            "gate_failures": gate_failures,
                            "auditor_verdict": auditor_res,
                            "residual_3d_hotspots": latest_depth_audit.get("residual_3d_hotspots"),
                            "per_group_photometric_diag": latest_depth_audit.get("per_group_photometric_diag"),
                            "instruction": "Fix ALL listed gate failures / auditor rework items, re-audit & re-render, then call `finish_reconstruction` again.",
                        }
                        ledger_bits.append(f"finish_REJECTED({len(gate_failures)} gates)")
                    else:
                        approved_and_finished = True
                        final_agent_summary = summary_arg
                        t_res = {"accepted": True, "auditor_verdict": auditor_res}
                        ledger_bits.append(f"finish_APPROVED(score={auditor_res['visual_score_10']}/10)")

                else:
                    t_res = {"status": "error", "message": f"Unknown tool {fc.name}"}

                turn_output_items.append({"type": "function_call_output", "call_id": fc.call_id, "output": json.dumps(t_res, ensure_ascii=False)})
                turn_entry["tool_calls"].append(
                    {"name": fc.name, "label": fargs.get("step_label") or fargs.get("tag") or fargs.get("ckpt_id"), "status": t_res.get("status", t_res.get("accepted", t_res.get("ok", "ok")))}
                )

            # 追踪本轮是否实际推进了修改/渲染/验收，防止纯查询空转与连续盲改不渲染，并刷新钉住的场景状态
            did_mutating_or_eval = False
            did_eval_or_finish = False
            did_code_edit = False
            for fc_i, tc in enumerate(turn_entry["tool_calls"]):
                nm = tc["name"]
                lbl_s = str(tc.get("label") or "").lower()
                if nm in ("render_preview_and_depth_audit", "finish_reconstruction"):
                    did_mutating_or_eval = True
                    did_eval_or_finish = True
                elif nm in ("set_polyhaven_texture", "import_and_fit_polyhaven_model", "download_polyhaven_asset", "rollback_checkpoint"):
                    did_mutating_or_eval = True
                elif nm == "execute_blender_code" and not any(k in lbl_s for k in ("inspect", "list_", "print_")):
                    did_mutating_or_eval = True
                    did_code_edit = True
            if did_mutating_or_eval:
                read_only_streak = 0
                pinned_scene_state = _introspect_live_scene(mcp)
            else:
                read_only_streak += 1
            blind_edit_streak = 0 if did_eval_or_finish else (blind_edit_streak + 1 if did_code_edit else blind_edit_streak)

            slim_call_items = compact_turn_call_items(turn_call_items, char_limit=cfg.compact_code_char_limit)

            recent_turn_blocks.append(slim_call_items + turn_output_items)
            compacted_ledger.append(f"[Turn {turn:02d}] " + " | ".join(ledger_bits))
            if len(recent_turn_blocks) > KEEP_RECENT_TURNS:
                recent_turn_blocks = recent_turn_blocks[-KEEP_RECENT_TURNS:]

            if turn_new_images:
                latest_visual_items = []
                for lbl, ipath in turn_new_images:
                    if ipath.exists():
                        latest_visual_items.append({"type": "input_text", "text": f"{lbl}:"})
                        latest_visual_items.append({"type": "input_image", "image_url": _img_to_data_url(ipath, max_side=1024, quality=88)})

            turn_logs.append(turn_entry)
            if approved_and_finished:
                print(f"\n[HARNESS-V2] Reconstruction APPROVED by all 4 Exit Gates + Independent VLM Auditor at Turn {turn}!", flush=True)
                break
        else:
            circuit_breaker_triggered = True
            print(f"\n[CIRCUIT BREAKER] Silent host safety ceiling ({cfg.max_turns_circuit_breaker} turns) reached; freezing best verified state.", flush=True)

        # 4. 最终冻结交付：若因到达安全熔断退出且当前状态不如历史最优无穿模 Checkpoint，则自动恢复最优 Checkpoint！
        final_geom_audit = mcp.audit_scene_geometry()
        if best_ckpt_id and (
            not final_geom_audit.get("passed")
            or (latest_depth_audit and _composite_score(latest_depth_audit) > best_score + 1.5)
        ):
            print(f"[FREEZE-V2] Restoring verified best collision-free checkpoint '{best_ckpt_id}' before final 64 spp freeze...", flush=True)
            mcp.rollback_checkpoint(Path(checkpoints[best_ckpt_id]["path"]))
            final_geom_audit = mcp.audit_scene_geometry()

        print(f"\n[FREEZE-V2] Running final {cfg.final_samples} spp Cycles RTX render, OpenUSD export & Real2SimLab scorecard...", flush=True)
        final_depth_audit = mcp.render_camera_and_depth_audit(
            real_rgb_path=scene_dir / "rgb.png",
            real_depth_mm_path=scene_dir / "depth_mm.png",
            depth_intrinsics=prior["camera_calibration"]["depth_intrinsics"],
            out_dir=frozen_dir,
            tag=f"final_v2_{cfg.final_samples}spp",
            samples=cfg.final_samples,
            render_overview=True,
        )
        blend_path = frozen_dir / "scene_reconstructed.blend"
        usd_path = frozen_dir / "scene_reconstructed.usda"
        save_res = mcp.save_and_export(blend_path=blend_path, usd_path=usd_path)
        frozen_py = mcp.write_frozen_repro_script(
            out_path=frozen_dir / "frozen_scene_steps.py",
            header_comment=f"Real2Sim Agent Harness V2 | Scene: {prior['frame_id']} | Model: {model} | Official blender-mcp v2.9",
        )
        trace_path = frozen_dir / "mcp_tool_trace.json"
        trace_path.write_text(
            json.dumps(
                {
                    "addon_info": addon_info.get("result"),
                    "turns": turn_logs,
                    "checkpoints": checkpoints,
                    "best_checkpoint": best_ckpt_id,
                    "auditor_verdicts": auditor_verdicts,
                    "mcp_calls": mcp.tool_trace,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    scorecard = {
        "benchmark_style": "Real2SimLab-aligned Harness V2 Frozen Scorecard (Zero Human Coords, Zero GT 3D Boxes)",
        "harness_version": "V2 (Semantic SAM-3D + 3D Depth Residual Backprojection + CIE LAB Photometric + Checkpoint Rollback + Independent VLM Auditor)",
        "dataset": prior["dataset"],
        "frame_id": prior["frame_id"],
        "model": model,
        "reasoning_effort_config": effort_cfg,
        "blender_mcp_protocol": addon_info.get("result", {}).get("protocol_version"),
        "polyhaven_enabled": cfg.enable_polyhaven,
        "duration_s": round(time.perf_counter() - t_start, 2),
        "turns_used": len(turn_logs),
        "circuit_breaker_max_turns": cfg.max_turns_circuit_breaker,
        "circuit_breaker_triggered": circuit_breaker_triggered,
        "agent_self_terminated_approved": bool(auditor_verdicts and auditor_verdicts[-1].get("approved")),
        "prompt_cache_key": session_cache_key,
        "total_input_tokens": total_itok,
        "total_cached_tokens": total_cached_tok,
        "cache_hit_rate_pct": round((total_cached_tok / total_itok * 100.0), 1) if total_itok > 0 else 0.0,
        "total_reasoning_tokens": total_rtok,
        "total_output_tokens": total_otok,
        "harness_gate_rejections": audit_rejections,
        "ast_security_rejections": ast_rejections,
        "checkpoints_saved": len(checkpoints),
        "rollbacks_performed": rollbacks_performed,
        "independent_auditor_verdicts": auditor_verdicts,
        "geometry_audit": {
            "passed": bool(final_geom_audit.get("passed")),
            "mesh_count": final_geom_audit.get("mesh_count"),
            "group_count": final_geom_audit.get("group_count"),
            "collision_count": final_geom_audit.get("collision_count"),
            "below_floor_count": final_geom_audit.get("below_floor_count"),
            "floating_count": final_geom_audit.get("floating_count"),
            "camera_locked_ok": final_geom_audit.get("camera_locked_ok"),
            "collisions": final_geom_audit.get("collisions", []),
            "manip_objects": [g for g in (final_geom_audit.get("groups") or {}) if g.lower().startswith("manip_")],
        },
        "rgbd_alignment_metrics": {
            "primary_planes_bias_cm": final_depth_audit.get("primary_planes_bias_cm"),
            "primary_planes_max_abs_bias_cm": final_depth_audit.get("primary_planes_max_abs_bias_cm"),
            "primary_planes_depth_ok": final_depth_audit.get("primary_planes_depth_ok"),
            "depth_coverage_pct": final_depth_audit.get("depth_coverage_pct"),
            "depth_mae_cm": final_depth_audit.get("depth_mae_cm"),
            "depth_rmse_cm": final_depth_audit.get("depth_rmse_cm"),
            "depth_within_10cm_pct": final_depth_audit.get("depth_within_10cm_pct"),
            "depth_within_20cm_pct": final_depth_audit.get("depth_within_20cm_pct"),
            "rgb_ssim": final_depth_audit.get("rgb_ssim"),
            "residual_3d_hotspots": final_depth_audit.get("residual_3d_hotspots"),
            "per_group_depth_diag": final_depth_audit.get("per_group_depth_diag"),
            "per_group_photometric_diag": final_depth_audit.get("per_group_photometric_diag"),
        },
        "artifacts": {
            "blend_path": str(blend_path),
            "usd_path": str(usd_path) if save_res.get("usd_ok") else None,
            "frozen_script_path": str(frozen_py),
            "trace_path": str(trace_path),
            "final_sim_rgb": final_depth_audit.get("sim_rgb_path"),
            "final_diagnostic_2x2": final_depth_audit.get("diagnostic_2x2_path"),
            "final_overview": final_depth_audit.get("overview_path"),
        },
        "agent_final_summary": final_agent_summary,
    }
    scorecard_path = frozen_dir / "scorecard.json"
    scorecard_path.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SCORECARD-V2] Saved -> {scorecard_path}", flush=True)
    print(json.dumps(scorecard["geometry_audit"], indent=2, ensure_ascii=False), flush=True)
    print(
        json.dumps(
            {
                k: scorecard["rgbd_alignment_metrics"].get(k)
                for k in ("depth_mae_cm", "depth_within_10cm_pct", "depth_within_20cm_pct", "depth_coverage_pct", "rgb_ssim")
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    return scorecard
