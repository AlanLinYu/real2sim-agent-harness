"""
Real2Sim Agent Harness V2 — 4 层测试金字塔中的 L0 / L1 / L2 自动化验证套件（零 LLM API 成本）。

层级划分：
- L0 (纯逻辑单元测试, < 2s, $0):
    Prompt 卫生检查（零轮数锚定泄露、零硬编码坐标）、遮挡/裁切/触地先验、
    HarnessConfig 单一真源、滚动上下文压缩、退出门禁 A/B/C 逻辑。
- L1 (真实引擎契约测试, 真 Blender-MCP + 真 MuJoCo + 真 ARKitScenes RGB-D, $0):
    AST 拦截、BVHTree 穿模检测、落地家具触地铁律（椅子骑垃圾桶必拒）、
    主平面深度偏差锁死、3D 残差反投影、LAB 光度诊断、去吊顶俯拍非全黑、
    Checkpoint 回滚、MuJoCo 2s 静态重力沉降审计。
- L2 (Mock-LLM 全链路彩排, 真生产状态机 + 真 Blender-MCP -> MuJoCo 沉降, $0):
    验证 Gate A/C 拦截 -> 自我修复 -> Gate D 独立审查打回 -> 再次通过自主终止 -> 冻结交付 (.blend/.usda/scorecard.json)
    -> MuJoCo 导出与静态沉降通过；以及静默熔断器触发行为。
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from typing import Any, Dict, List

import cv2
import numpy as np
import pytest

from src.blender_sim.blender_mcp_bridge import BlenderMCPSession
from src.blender_sim.blender_runner import find_blender_executable
from src.blender_sim.blender_to_mujoco import (
    BlenderRoomFrankaAdapter,
    audit_mujoco_static_settling,
    export_blender_scene_for_mujoco,
)
from src.blender_sim.rgbd_geometry_prior import annotate_occlusion_and_grounding_priors
from src.blender_sim.rgbd_mcp_agent import (
    AUDITOR_SYSTEM_INSTRUCTIONS,
    CREATOR_SYSTEM_INSTRUCTIONS,
    HarnessConfig,
    MCP_V2_TOOLS_SCHEMA,
    compact_turn_call_items,
    evaluate_exit_gates,
    run_rgbd_mcp_real2sim,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENE_DIR = REPO_ROOT / "data" / "rgbd_scenes" / "arkit_40753679_desk"
VERIFIED_PRIOR_JSON = REPO_ROOT / "outputs" / "rgbd_mcp_route_a" / "prior" / "rgbd_geometry_prior.json"


# ==============================================================================
# L0: 纯逻辑单元测试 (< 2s, $0)
# ==============================================================================

def test_l0_prompt_hygiene_no_turn_cap_or_hardcoded_coords():
    """确保 Prompt 与工具 Schema 中零轮数锚定泄露、零特定场景坐标硬编码。"""
    combined = (
        CREATOR_SYSTEM_INSTRUCTIONS
        + "\n"
        + AUDITOR_SYSTEM_INSTRUCTIONS
        + "\n"
        + json.dumps(MCP_V2_TOOLS_SCHEMA)
    ).lower()
    for leaked_budget in ("30-turn", "40-turn", "circuit-breaker", "circuit breaker", "max_turns", "/30", "/40"):
        assert leaked_budget not in combined, f"Prompt leaked turn-cap token '{leaked_budget}'!"
    # 确保物理常识与组内 3D 结构连通性硬门禁契约写入 Creator 与 Auditor
    assert "PHYSICAL COMMONSENSE" in CREATOR_SYSTEM_INSTRUCTIONS
    assert "STRUCTURAL CONNECTIVITY" in CREATOR_SYSTEM_INSTRUCTIONS
    assert "disconnected_group_count == 0" in CREATOR_SYSTEM_INSTRUCTIONS
    assert "Continuous load-bearing supports" in CREATOR_SYSTEM_INSTRUCTIONS
    assert "Commonsense" in AUDITOR_SYSTEM_INSTRUCTIONS
    for hardcode in ("40753679", "1.824", "0.674", "0.7197", "nordic_living_room", "17.2mm", "1.85"):
        assert hardcode not in combined, f"Prompt contained hardcoded scene value '{hardcode}'!"


def test_l0_occlusion_edge_clip_and_floor_grounding_priors():
    """验证遮挡、边界裁切与落地家具触地先验标注准确性。"""
    raw = [
        {
            "instance_id": "chair_back_right",
            "category": "chair",
            "is_tabletop_manip": False,
            "bbox_2d_rgb": [380, 120, 560, 320],
            "min_3d_m": [0.8, 0.0, 0.63],
            "max_3d_m": [1.4, 0.4, 1.01],
        },
        {
            "instance_id": "glass_partition",
            "category": "door",
            "is_tabletop_manip": False,
            "bbox_2d_rgb": [595, 2, 639, 440],
            "min_3d_m": [1.82, -0.1, 0.25],
            "max_3d_m": [1.86, 0.1, 1.50],
        },
        {
            "instance_id": "manip_cup",
            "category": "cup",
            "is_tabletop_manip": True,
            "bbox_2d_rgb": [340, 210, 380, 260],
            "min_3d_m": [-0.1, -0.02, 0.72],
            "max_3d_m": [-0.01, 0.07, 0.88],
        },
    ]
    out = annotate_occlusion_and_grounding_priors(raw, rgb_width=640, rgb_height=480)
    by_id = {x["instance_id"]: x for x in out}

    assert by_id["chair_back_right"]["must_touch_floor"] is True
    assert by_id["chair_back_right"]["likely_occluded_bottom"] is True
    assert "PARTIAL_OCCLUSION" in by_id["chair_back_right"]["physical_prior_warning"]

    assert by_id["glass_partition"]["clipped_by_image_edge"] == ["top", "right"]
    assert "EDGE_CLIPPED" in by_id["glass_partition"]["physical_prior_warning"]

    assert by_id["manip_cup"]["must_touch_floor"] is False
    assert by_id["manip_cup"]["clipped_by_image_edge"] == []


def test_l0_harness_config_and_rolling_context_compaction():
    """验证 HarnessConfig 单一真源及超长代码参数滚动压缩逻辑。"""
    cfg = HarnessConfig()
    assert cfg.max_turns_circuit_breaker == 30
    assert cfg.target_plane_bias_cm == 6.0
    assert cfg.target_coverage_pct == 99.5
    assert cfg.min_manip_objects == 2

    long_code = "import bpy\n" + ("x = 1\n" * 600)
    items = [
        {"type": "function_call", "call_id": "c1", "name": "execute_blender_code", "arguments": json.dumps({"step_label": "big_build", "code": long_code})},
        {"type": "function_call", "call_id": "c2", "name": "audit_scene_geometry", "arguments": "{}"},
    ]
    slim = compact_turn_call_items(items, char_limit=1000)
    parsed = json.loads(slim[0]["arguments"])
    assert parsed["step_label"] == "big_build"
    assert parsed["code"].startswith("<compacted ")
    assert slim[1]["arguments"] == "{}"


def test_l0_exit_gate_logic_all_conditions():
    """验证共享退出门禁 A / B / C 精准拦截每一类异常并在全达标时放行。"""
    cfg = HarnessConfig(target_plane_bias_cm=6.0, target_coverage_pct=99.5, min_manip_objects=2)
    good_geom = {
        "passed": True,
        "collision_count": 0,
        "below_floor_count": 0,
        "floating_count": 0,
        "camera_locked_ok": True,
        "groups": {"floor": {}, "wall_back": {}, "table_main": {}, "manip_cup": {}, "manip_phone": {}},
    }
    good_depth = {
        "depth_coverage_pct": 100.0,
        "primary_planes_bias_cm": {"wall_back": 0.2, "floor": 0.8, "table_main": -0.5},
        "primary_planes_max_abs_bias_cm": 0.8,
    }
    fails, manips = evaluate_exit_gates(good_geom, good_depth, cfg)
    assert fails == [] and len(manips) == 2

    # Gate A failure (collision/floating/disconnected intra-group sub-parts)
    bad_a = dict(good_geom, passed=False, floating_count=1)
    assert any("GATE_A" in f for f in evaluate_exit_gates(bad_a, good_depth, cfg)[0])
    bad_disc = dict(good_geom, passed=False, disconnected_group_count=2)
    assert any("disconnected_groups=2" in f for f in evaluate_exit_gates(bad_disc, good_depth, cfg)[0])

    # Gate B failures (coverage crack & plane bias > 6cm)
    bad_b_cov = dict(good_depth, depth_coverage_pct=98.2)
    assert any("GATE_B_COVERAGE" in f for f in evaluate_exit_gates(good_geom, bad_b_cov, cfg)[0])
    bad_b_plane = dict(good_depth, primary_planes_bias_cm={"wall_back": 12.4}, primary_planes_max_abs_bias_cm=12.4)
    assert any("GATE_B_PRIMARY_PLANES" in f for f in evaluate_exit_gates(good_geom, bad_b_plane, cfg)[0])

    # Gate C failure (< 2 manip_* objects)
    bad_c = dict(good_geom, groups={"floor": {}, "manip_cup": {}})
    assert any("GATE_C" in f for f in evaluate_exit_gates(bad_c, good_depth, cfg)[0])


# ==============================================================================
# L1: 真实引擎契约测试 (真 Blender-MCP + 真 MuJoCo + 真 ARKitScenes RGB-D, $0)
# ==============================================================================

def _require_blender() -> None:
    try:
        find_blender_executable()
    except FileNotFoundError:
        pytest.skip("Blender 4.2+ not installed in headless CI runner")


def _require_blender_and_prior() -> None:
    _require_blender()
    if not (SCENE_DIR.is_dir() and VERIFIED_PRIOR_JSON.is_file()):
        pytest.skip("Verified local prior not present in clean CI checkout")


def test_l1_blender_mcp_ast_bvh_collision_and_floor_iron_rule():
    """实连官方 blender-mcp：验证 AST 拦截、BVHTree 穿模检测与落地家具触地铁律。"""
    _require_blender()
    with BlenderMCPSession(enable_polyhaven=False) as mcp:
        blocked = mcp.execute_code("import os\nos.system('whoami')", step_label="unsafe")
        assert blocked["status"] == "blocked_by_ast_audit"

        # 两个重叠桌子 + 骑在垃圾桶上的椅子
        r = mcp.execute_code(
            """
import bpy
bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0,0,0))
bpy.context.active_object.name = "floor__main"
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0,0.0,0.5))
bpy.context.active_object.name = "table_a__top"
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.4,0.0,0.5))
bpy.context.active_object.name = "table_b__top"
bpy.ops.mesh.primitive_cube_add(size=0.5, location=(2.0,0.0,0.25))
bpy.context.active_object.name = "trash_bin__body"
bpy.ops.mesh.primitive_cube_add(size=0.4, location=(2.0,0.0,0.70))
bpy.context.active_object.name = "chair_back__seat"
""",
            step_label="bad_layout",
        )
        assert r["status"] == "success"
        a1 = mcp.audit_scene_geometry()
        assert a1["passed"] is False
        assert a1["collision_count"] == 1
        assert a1["floating_count"] == 1
        assert "FLOOR_STANDING_FURNITURE_MUST_TOUCH_Z0" in a1["floating"][0]["reason"]

        # 修复：分离桌子 + 椅子落地 Z=0
        mcp.execute_code(
            """
import bpy
bpy.data.objects["table_b__top"].location.x = -1.6
bpy.data.objects["chair_back__seat"].location = (2.0, 0.9, 0.2)
""",
            step_label="fix_layout",
        )
        a2 = mcp.audit_scene_geometry()
        assert a2["passed"] is True and a2["collision_count"] == 0 and a2["floating_count"] == 0 and a2["disconnected_group_count"] == 0

        # 验证组内 3D 结构连通性硬门禁：故意添加一个悬空 4cm 的椅扶手柱，必须被检出拦截！
        mcp.execute_code(
            """
import bpy
bpy.ops.mesh.primitive_cube_add(size=0.1, location=(2.0, 0.9, 0.49))
bpy.context.active_object.name = "chair_back__arm_post"
""",
            step_label="detached_armrest",
        )
        a3 = mcp.audit_scene_geometry()
        assert a3["passed"] is False
        assert a3["disconnected_group_count"] == 1
        assert a3["disconnected_groups"][0]["group"] == "chair_back"
        assert a3["disconnected_groups"][0]["detached_components"][0]["nearest_gap_cm"] >= 3.5

        # 修复：将扶手柱向下嵌合入座垫 1cm（组内榫卯嵌合不算跨组穿模，连通性必须 PASS）
        mcp.execute_code(
            """
import bpy
bpy.data.objects["chair_back__arm_post"].location.z = 0.44
""",
            step_label="joined_armrest",
        )
        a4 = mcp.audit_scene_geometry()
        assert a4["passed"] is True and a4["collision_count"] == 0 and a4["disconnected_group_count"] == 0


def test_l1_blender_mcp_plane_depth_lab_overview_and_rollback(tmp_path: Path):
    """实测真实 ARKitScenes 标定下的主平面深度校验、残差热点、LAB 亮度、俯拍去吊顶及 Checkpoint 回滚。"""
    _require_blender_and_prior()
    assert SCENE_DIR.is_dir() and VERIFIED_PRIOR_JSON.is_file()
    prior = json.loads(VERIFIED_PRIOR_JSON.read_text(encoding="utf-8"))
    cam = prior["camera_calibration"]
    y_back = prior["walls"][0]["y_m"]
    x_right = prior["walls"][1]["x_m"]
    t_z = prior["primary_table"]["surface_z_m"]

    with BlenderMCPSession(enable_polyhaven=False) as mcp:
        mcp.setup_locked_sensor_camera(cam["location_w"], cam["blender_rotation_matrix_3x3"], cam["rgb_intrinsics"], 640, 480)
        # 搭建密封墙角 + 完整吊顶 + 主桌面 + 亮白测试材质 + 一块故意摆在相机前制造 PHANTOM_OBJECT_3D 的挡块
        mcp.execute_code(
            f"""
import bpy
mat_w = bpy.data.materials.new("BrightWhite")
mat_w.use_nodes = True
mat_w.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)

def add_box(name, loc, scale, mat=None):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, scale=scale)
    o = bpy.context.active_object
    o.name = name
    if mat:
        o.data.materials.append(mat)
    return o

add_box("floor__main", (0.0, -0.5, -0.02), (8.0, 8.0, 0.04))
add_box("wall_back__main", (0.3, {y_back}+0.05, 1.3), (6.0, 0.1, 2.7))
add_box("wall_right__main", ({x_right}+0.05, -0.5, 1.3), (0.1, 6.0, 2.7))
add_box("ceiling__slab", (0.0, -0.5, 2.55), (8.0, 8.0, 0.1))
add_box("table_main__top", (0.0, 0.0, {t_z}-0.02), (1.08, 1.08, 0.04), mat_w)
add_box("table_main__leg_1", (0.0, 0.0, ({t_z}-0.04)*0.5), (0.08, 0.08, {t_z}-0.04))
add_box("phantom_blob__main", (-0.6, -0.9, 0.5), (0.6, 0.3, 1.0))

bpy.ops.object.light_add(type='AREA', location=(0.0, -0.2, 2.35))
bpy.context.active_object.data.energy = 320.0
bpy.context.active_object.data.size = 1.6
""",
            step_label="l1_shell",
        )
        ck = tmp_path / "ckpt_clean.blend"
        assert mcp.save_checkpoint(ck).get("ok") is True

        d = mcp.render_camera_and_depth_audit(
            real_rgb_path=SCENE_DIR / "rgb.png",
            real_depth_mm_path=SCENE_DIR / "depth_mm.png",
            depth_intrinsics=cam["depth_intrinsics"],
            out_dir=tmp_path / "renders",
            tag="l1_check",
            samples=12,
            render_overview=True,
        )
        assert d["ok"] is True
        assert d["depth_coverage_pct"] >= 99.5
        assert d["primary_planes_depth_ok"] is True, d["primary_planes_bias_cm"]

        # 确认去吊顶俯拍不是全黑！
        ov = cv2.imread(d["overview_path"])
        assert ov is not None and float(ov.mean()) > 25.0, f"Overview render looks blank/black: mean={ov.mean()}"

        # 确认亮白过曝桌面被 LAB 光度诊断识别，且 phantom_blob 被残差反投影点名
        assert d["per_group_photometric_diag"]["table_main"]["delta_L"] > 8.0
        phantom_offenders = [h.get("offending_blender_group") for h in d["residual_3d_hotspots"] if h["kind"] == "PHANTOM_OBJECT_3D"]
        assert "phantom_blob" in phantom_offenders, f"Expected phantom_blob in {d['residual_3d_hotspots']}"

        # 验证 Checkpoint 无损回滚
        mcp.execute_code('import bpy; bpy.ops.mesh.primitive_cube_add(size=1.0); bpy.context.active_object.name = "junk__box"', step_label="junk")
        assert mcp.rollback_checkpoint(ck).get("ok") is True
        assert "junk" not in mcp.audit_scene_geometry()["groups"]


def test_l1_mujoco_static_settling_audit_pass_and_fail(tmp_path: Path):
    """验证 MuJoCo 2s 静态重力沉降门禁放行稳妥桌摆并精准拦截浮空跌落物体。"""
    cube_obj = (
        "v -0.025 -0.025 -0.045\nv 0.025 -0.025 -0.045\nv 0.025 0.025 -0.045\nv -0.025 0.025 -0.045\n"
        "v -0.025 -0.025 0.045\nv 0.025 -0.025 0.045\nv 0.025 0.025 0.045\nv -0.025 0.025 0.045\n"
        "f 1 2 3\nf 1 3 4\nf 5 7 6\nf 5 8 7\nf 1 5 6\nf 1 6 2\n"
        "f 2 6 7\nf 2 7 3\nf 3 7 8\nf 3 8 4\nf 4 8 5\nf 4 5 1\n"
    )
    (tmp_path / "env_floor.obj").write_text(cube_obj, encoding="utf-8")
    (tmp_path / "manip_can.obj").write_text(cube_obj, encoding="utf-8")

    def _make_adapter(z_center: float) -> BlenderRoomFrankaAdapter:
        manifest = {
            "source_blend": "settle_test.blend",
            "primary_table": {"name": "table_top", "center": [0.0, 0.0, 0.70], "size": [1.0, 1.0, 0.04], "z_top": 0.72, "area": 1.0},
            "all_tables": [{"name": "table_top", "center": [0.0, 0.0, 0.70], "size": [1.0, 1.0, 0.04], "z_top": 0.72, "area": 1.0}],
            "env_groups": [{"id": "floor", "mesh_file": "env_floor.obj", "rgba": [0.5, 0.5, 0.5, 1.0], "roughness": 0.6, "metallic": 0.0, "num_verts": 8, "num_tris": 12}],
            "manipulable_objects": [{"name": "manip_can", "mesh_file": "manip_can.obj", "position": [0.0, 0.0, z_center], "size": [0.05, 0.05, 0.09], "rgba": [0.9, 0.9, 0.9, 1.0], "movable": True}],
        }
        (tmp_path / "bridge_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return BlenderRoomFrankaAdapter(tmp_path, record_video=False)

    # 1) 贴合桌面 (0.72 + 0.045 = 0.765) -> 沉降位移 < 2mm 通过
    a_ok = _make_adapter(0.765)
    res_ok = audit_mujoco_static_settling(a_ok, settle_seconds=2.0, max_drift_mm=2.0)
    a_ok.close()
    assert res_ok["passed"] is True and res_ok["worst_drift_mm"] < 2.0, res_ok

    # 2) 故意在物理仿真中把物体抬高浮空 8cm -> 2s 重力跌落 > 20mm 必须失败！
    a_bad = _make_adapter(0.765)
    bid = a_bad._mj.mj_name2id(a_bad.model, a_bad._mj.mjtObj.mjOBJ_BODY, "manip_can")
    q_adr = a_bad.model.jnt_qposadr[a_bad.model.body_jntadr[bid]]
    a_bad.data.qpos[q_adr + 2] += 0.08
    a_bad._mj.mj_forward(a_bad.model, a_bad.data)
    res_bad = audit_mujoco_static_settling(a_bad, settle_seconds=2.0, max_drift_mm=2.0)
    a_bad.close()
    assert res_bad["passed"] is False and res_bad["worst_drift_mm"] > 20.0, res_bad


# ==============================================================================
# L2: Mock-LLM 全链路彩排 (真实生产状态机 + 真 Blender-MCP -> 冻结 -> MuJoCo 沉降, $0)
# ==============================================================================

def _fc(call_id: str, name: str, args: Dict[str, Any]):
    return SimpleNamespace(type="function_call", call_id=call_id, name=name, arguments=json.dumps(args))


def test_l2_mock_llm_full_state_machine_gates_freeze_and_mujoco_settling(tmp_path: Path):
    """用确定性 Mock Creator + Mock Auditor 跑通完整 V2 生产状态机与 MuJoCo 导出沉降。"""
    _require_blender_and_prior()
    out_dir = tmp_path / "l2_run"
    (out_dir / "prior").mkdir(parents=True, exist_ok=True)
    for fn in ("rgbd_geometry_prior.json", "semantic_3d_overlay.png", "lidar_topdown_map.png"):
        shutil.copy2(VERIFIED_PRIOR_JSON.parent / fn, out_dir / "prior" / fn)

    prior = json.loads((out_dir / "prior" / "rgbd_geometry_prior.json").read_text(encoding="utf-8"))
    y_back = prior["walls"][0]["y_m"]
    x_right = prior["walls"][1]["x_m"]
    t_z = prior["primary_table"]["surface_z_m"]

    auditor_calls = {"n": 0}

    def mock_auditor(real_rgb_path: Path, depth_audit: Dict[str, Any], geom_audit: Dict[str, Any]) -> Dict[str, Any]:
        auditor_calls["n"] += 1
        if auditor_calls["n"] == 1:
            return {"approved": False, "visual_score_10": 6.5, "critical_issues": ["Mock rework ticket"], "required_fixes": ["Adjust lighting slightly"]}
        return {"approved": True, "visual_score_10": 8.6, "critical_issues": [], "required_fixes": []}

    def mock_creator(turn: int, effort: str, inp_messages: List[Any]) -> Dict[str, Any]:
        # 确认运行时发给模型的文本绝不包含任何熔断轮数泄露
        txt_blob = json.dumps(inp_messages, ensure_ascii=False).lower()
        assert "circuit-breaker" not in txt_blob and "30-turn" not in txt_blob
        if turn == 1:
            # 故意制造违规：椅子骑垃圾桶 + 仅 1 个 manip_* 物体 + 直接喊 finish -> 必须被 Gate A & C 拦下！
            code = f"""
import bpy
def box(n, l, s):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=l, scale=s)
    bpy.context.active_object.name = n
box("floor__main", (0.0, -0.5, -0.02), (8.0, 8.0, 0.04))
box("wall_back__main", (0.3, {y_back}+0.05, 1.3), (6.0, 0.1, 2.7))
box("wall_right__main", ({x_right}+0.05, -0.5, 1.3), (0.1, 6.0, 2.7))
box("ceiling__slab", (0.0, -0.5, 2.55), (8.0, 8.0, 0.1))
box("table_main__top", (0.0, 0.0, {t_z}-0.02), (1.08, 1.08, 0.04))
box("table_main__leg_1", (0.0, 0.0, ({t_z}-0.04)*0.5), (0.08, 0.08, {t_z}-0.04))
box("trash_bin__body", (1.5, 0.35, 0.25), (0.3, 0.2, 0.5))
box("chair_back_right__seat", (1.5, 0.35, 0.65), (0.4, 0.4, 0.3))
box("manip_cup", (-0.05, 0.0, {t_z}+0.06), (0.07, 0.07, 0.12))
bpy.ops.object.light_add(type='AREA', location=(0.0, 0.0, 2.3))
bpy.context.active_object.data.energy = 140.0
"""
            return {"function_calls": [_fc("c1", "execute_blender_code", {"step_label": "bad_v1", "code": code}), _fc("c2", "finish_reconstruction", {"summary": "try finish"})]}
        if turn == 2:
            # 修复触地 (scale_z=0.30 -> z_center=0.15 -> z_min=0.000m!) 并补第 2 个 manip_* 物体 -> Gate A/B/C 全过，进入 Gate D 被 Mock Auditor 打回 1 次
            code = f"""
import bpy
bpy.data.objects["chair_back_right__seat"].location = (1.05, 0.20, 0.15)
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.20, 0.10, {t_z}+0.05), scale=(0.06, 0.06, 0.10))
bpy.context.active_object.name = "manip_sanitizer_bottle"
bpy.context.view_layer.update()
"""
            return {"function_calls": [_fc("c3", "execute_blender_code", {"step_label": "fix_v2", "code": code}), _fc("c4", "render_preview_and_depth_audit", {"tag": "t2", "samples": 12, "render_overview": True})]}
        if turn == 3:
            return {"function_calls": [_fc("c5", "finish_reconstruction", {"summary": "fixed grounding and items"})]}
        # Turn 4: 响应 Auditor 打回后微调灯光并再次提交 -> Auditor 批准自主退出！
        return {
            "function_calls": [
                _fc("c6", "execute_blender_code", {"step_label": "polish_light", "code": "import bpy; [setattr(o.data,'energy',125.0) for o in bpy.context.scene.objects if o.type=='LIGHT']"}),
                _fc("c7", "render_preview_and_depth_audit", {"tag": "t4", "samples": 12, "render_overview": True}),
                _fc("c8", "finish_reconstruction", {"summary": "polished lighting"}),
            ]
        }

    cfg = HarnessConfig(max_turns_circuit_breaker=10, preview_samples=12, gate_check_samples=12, final_samples=12, enable_polyhaven=False)
    sc = run_rgbd_mcp_real2sim(
        scene_dir=SCENE_DIR,
        out_dir=out_dir,
        config=cfg,
        llm_turn_fn=mock_creator,
        auditor_fn=mock_auditor,
    )

    assert sc["agent_self_terminated_approved"] is True
    assert sc["circuit_breaker_triggered"] is False
    assert sc["turns_used"] == 4
    assert sc["harness_gate_rejections"] >= 2  # Gate A/C + Gate D
    assert sc["geometry_audit"]["passed"] is True
    assert sc["geometry_audit"]["collision_count"] == 0
    assert sc["rgbd_alignment_metrics"]["primary_planes_depth_ok"] is True
    assert sc["rgbd_alignment_metrics"]["depth_coverage_pct"] >= 99.5
    for k in ("blend_path", "frozen_script_path", "trace_path", "final_diagnostic_2x2", "final_overview"):
        assert Path(sc["artifacts"][k]).is_file(), f"Missing frozen artifact {k}"

    # 校验冻结产出的 .blend 导出至 MuJoCo 后 2s 静态重力沉降 < 2mm！
    bridge_dir = tmp_path / "mujoco_bridge"
    export_blender_scene_for_mujoco(Path(sc["artifacts"]["blend_path"]), bridge_dir)
    adapter = BlenderRoomFrankaAdapter(bridge_dir, record_video=False)
    settle = audit_mujoco_static_settling(adapter, settle_seconds=2.0, max_drift_mm=2.0)
    adapter.close()
    assert settle["passed"] is True, f"Frozen blend failed MuJoCo static settling: {settle}"


def test_l2_silent_circuit_breaker_triggers_cleanly(tmp_path: Path):
    """验证静默安全熔断器：Mock Creator 永不收工时，宿主在第 2 轮干净熔断并冻结记录。"""
    _require_blender_and_prior()
    out_dir = tmp_path / "l2_cb"
    (out_dir / "prior").mkdir(parents=True, exist_ok=True)
    for fn in ("rgbd_geometry_prior.json", "semantic_3d_overlay.png", "lidar_topdown_map.png"):
        shutil.copy2(VERIFIED_PRIOR_JSON.parent / fn, out_dir / "prior" / fn)

    def stubborn_creator(turn: int, effort: str, inp_messages: List[Any]) -> Dict[str, Any]:
        return {"function_calls": [_fc(f"cb_{turn}", "get_scene_info", {})]}

    cfg = HarnessConfig(max_turns_circuit_breaker=2, preview_samples=8, gate_check_samples=8, final_samples=8, enable_polyhaven=False)
    sc = run_rgbd_mcp_real2sim(scene_dir=SCENE_DIR, out_dir=out_dir, config=cfg, llm_turn_fn=stubborn_creator)
    assert sc["turns_used"] == 2
    assert sc["circuit_breaker_triggered"] is True
    assert sc["agent_self_terminated_approved"] is False
