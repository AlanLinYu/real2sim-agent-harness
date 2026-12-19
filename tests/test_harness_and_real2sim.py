"""End-to-end automated pytest suite for SafetySandbox, Cross-Adapter Harness, and Real2Sim."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.adapters import (
    BUILTIN_TASKS,
    FRANKA_TASKS,
    FrankaPandaAdapter,
    KinematicMockAdapter,
    MuJoCoTabletopAdapter,
)
from src.harness import (
    MultimodalLLMClient,
    RobotAgentHarness,
    SafetySandbox,
    SceneAuditor,
    SceneCreationHarness,
    SkillLibrary,
    WorkspaceBounds,
)
from src.real2sim import (
    DigitalCousinGenerator,
    PhysicsCalibrator,
    Real2SimPerceptionPipeline,
    VideoObjectTracker,
    export_openusd_usda,
)
from scripts.eval_benchmark import bootstrap_ci
from src.blender_sim.blender_runner import audit_blender_code
from src.blender_sim.astra_indoor_pipeline import compute_visual_alignment_metrics
from src.blender_sim.autonomous_real2sim import BLUEPRINT_SYSTEM_PROMPT, CRITIC_SYSTEM_PROMPT, MODULE_SYSTEM_PROMPT
from src.blender_sim.blender_to_mujoco import BlenderRoomFrankaAdapter
from src.blender_sim.cycles_robot_renderer import FRANKA_BODY_NAMES, parse_panda_visual_spec


def test_static_ast_sandbox_blocks_dangerous_code():
    sandbox = SafetySandbox()
    for bad_code in [
        "import os\nos.system('whoami')",
        "import subprocess\nsubprocess.Popen(['echo'])",
        "eval('1+1')",
        "open('secret.txt', 'w')",
        "x = ().__class__.__bases__",
    ]:
        report = sandbox.audit_code_static(bad_code)
        assert not report.passed, f"Expected AST audit to reject: {bad_code}"


def test_runtime_workspace_boundary_interception():
    adapter = KinematicMockAdapter()
    sandbox = SafetySandbox(WorkspaceBounds(z_min=0.025))
    code = "robot.move_to_pose([0.0, 0.0, 0.005])"
    static_report, err, _ = sandbox.execute(code, adapter)
    assert static_report.passed
    assert err is not None and "WorkspaceBoundaryError" in err


@pytest.mark.parametrize("adapter_cls", [KinematicMockAdapter, MuJoCoTabletopAdapter])
def test_creation_audit_self_correction_and_skill_reuse(adapter_cls, tmp_path: Path):
    adapter = adapter_cls()
    skills = SkillLibrary(tmp_path / "skills.json")
    llm = MultimodalLLMClient(mock_mode=True, simulate_audit_recovery=True)
    harness = RobotAgentHarness(
        adapter=adapter,
        llm_client=llm,
        sandbox=SafetySandbox(),
        skill_library=skills,
        max_retries=3,
    )

    # Cold start: attempt 1 intercepted by workspace boundary, attempt 2 self-corrects & succeeds
    task = BUILTIN_TASKS["pick_and_place"]
    r1 = harness.run_task(task, seed=0)
    assert r1["success"] is True
    assert r1["attempts"] == 2
    assert r1["audit_interceptions"] == 1
    assert skills.get("manip_pick_and_place") is not None

    # Warm start: retrieves distilled skill & succeeds on attempt 1
    r2 = harness.run_task(task, seed=1)
    assert r2["success"] is True
    assert r2["attempts"] == 1
    assert r2["used_skill"] == "manip_pick_and_place"
    adapter.close()


def test_real2sim_perception_usd_and_calibration(tmp_path: Path):
    import mujoco

    adapter = MuJoCoTabletopAdapter(record_video=False)
    adapter.reset("pick_and_place", seed=0)
    rgb, depth = adapter.get_rgb_depth(640, 480)
    cam_id = mujoco.mj_name2id(adapter.model, mujoco.mjtObj.mjOBJ_CAMERA, "front_cam")
    cam_pos = adapter.data.cam_xpos[cam_id].copy()
    cam_rot = adapter.data.cam_xmat[cam_id].reshape(3, 3).copy()
    fovy = float(adapter.model.cam_fovy[cam_id])
    gt = adapter.get_scene_objects()
    adapter.close()

    perception = Real2SimPerceptionPipeline()
    objs, _ = perception.estimate_objects_6d(rgb, depth, cam_pos, cam_rot, fovy)
    names = {o.name for o in objs}
    assert {"red_cube", "blue_cube", "green_pad"}.issubset(names)

    for obj in objs:
        err = np.linalg.norm(np.array(obj.position_3d) - np.array(gt[obj.name].position))
        assert err < 0.035, f"3D pose error too large for {obj.name}: {err:.4f}m"

    # Physics calibration must dramatically reduce Sim-vs-Real trajectory RMSE
    cal = PhysicsCalibrator()
    report, _ = cal.calibrate(
        true_params={"mass": 0.42, "friction": 0.28, "damping": 0.08},
        initial_guess={"mass": 0.95, "friction": 0.72, "damping": 0.35},
        bounds={"mass": [0.10, 1.50], "friction": [0.05, 1.00], "damping": [0.005, 0.60]},
    )
    assert report.error_reduction_pct > 85.0
    assert report.calibrated_rmse_m < 0.01

    # Export OpenUSD .usda and verify valid syntax markers
    usda = export_openusd_usda(objs, report.calibrated_params, tmp_path / "scene.usda")
    content = usda.read_text(encoding="utf-8")
    assert content.startswith("#usda 1.0")
    assert "PhysicsRigidBodyAPI" in content

    # Digital cousins generation passes physical collision audit
    dc = DigitalCousinGenerator()
    manifest = dc.generate_and_render_grid(
        objs,
        report.calibrated_params,
        out_dir=tmp_path / "cousins",
        grid_image_path=tmp_path / "grid.png",
        num_variants=3,
    )
    assert len(manifest) == 4
    assert all(item["physics_audit"]["passed"] for item in manifest)


def test_video2sim_vision_tracking_and_visual_iou_gain(tmp_path: Path):
    tracker = VideoObjectTracker(push_force_x=2.05, push_duration_sec=0.35, rollout_duration_sec=1.20, frame_stride=6)
    report = tracker.run_video2sim_calibration(
        true_params={"mass": 0.42, "friction": 0.28, "damping": 0.08},
        initial_guess={"mass": 0.95, "friction": 0.72, "damping": 0.35},
        bounds={"mass": [0.10, 1.50], "friction": [0.05, 1.00], "damping": [0.005, 0.60]},
        side_by_side_gif_path=tmp_path / "sbs.gif",
    )
    assert report.vision_tracking_rmse_mm < 10.0
    assert report.rmse_reduction_pct > 85.0
    assert report.after_mean_mask_iou > 0.80
    assert report.after_mean_mask_iou > report.before_mean_mask_iou + 0.40
    assert (tmp_path / "sbs.gif").exists()


def test_gym_anything_scene_creation_audit_loop(tmp_path: Path):
    harness = SceneCreationHarness(SceneAuditor(WorkspaceBounds()))
    result = harness.run_creation_audit_loop(figure_out_path=tmp_path / "audit.png")
    assert result["initial_gates_passed"] != "5/5"
    assert result["final_gates_passed"] == "5/5"
    assert result["passed"] is True
    assert (tmp_path / "audit.png").exists()


def test_bootstrap_ci_bounds():
    mean, lo, hi = bootstrap_ci([0.0, 100.0, 100.0, 100.0, 0.0], n_resamples=500, seed=0)
    assert abs(mean - 60.0) < 1e-6
    assert 0.0 <= lo <= mean <= hi <= 100.0


def test_franka_7dof_real_frictional_pick_and_audit(tmp_path: Path):
    adapter = FrankaPandaAdapter(record_video=False)
    bounds = WorkspaceBounds.from_yaml(Path("configs/franka_workspace_bounds.yaml"))
    skills = SkillLibrary(tmp_path / "franka_skills.json")
    llm = MultimodalLLMClient(mock_mode=True, simulate_audit_recovery=True)
    harness = RobotAgentHarness(
        adapter=adapter,
        llm_client=llm,
        sandbox=SafetySandbox(bounds=bounds),
        skill_library=skills,
        max_retries=3,
    )
    res = harness.run_task(FRANKA_TASKS["pick_and_place"], seed=0)
    assert res["success"] is True
    assert res["attempts"] == 2
    assert res["audit_interceptions"] == 1
    wrist = adapter.get_wrist_rgb()
    assert wrist.shape == (240, 320, 3)
    assert float(wrist.mean()) > 15.0, "Wrist camera rendered black frame!"
    adapter.close()


def test_blender_ast_audit_and_visual_metrics(tmp_path: Path):
    import cv2

    # Safe Blender bpy script passes static AST audit
    ok, errs = audit_blender_code(
        "import bpy, math\nbpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.5))\n"
    )
    assert ok is True and errs == []

    # Dangerous scripts are strictly intercepted before Blender execution
    for bad in [
        "import os\nos.system('calc')",
        "import subprocess\nsubprocess.run(['ls'])",
        "open('hack.txt', 'w')",
        "eval('1+1')",
    ]:
        ok_bad, errs_bad = audit_blender_code(bad)
        assert ok_bad is False and len(errs_bad) > 0

    # Visual alignment metrics: identical image scores near 100, inverted image scores much lower
    img = np.zeros((180, 320, 3), dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (140, 140), (200, 120, 60), -1)
    cv2.circle(img, (240, 90), 35, (60, 180, 120), -1)
    p1 = tmp_path / "a.png"
    p2 = tmp_path / "b.png"
    cv2.imwrite(str(p1), img)
    cv2.imwrite(str(p2), 255 - img)
    m_same = compute_visual_alignment_metrics(p1, p1)
    m_diff = compute_visual_alignment_metrics(p1, p2)
    assert m_same["overall_score"] > 99.0
    assert m_same["overall_score"] > m_diff["overall_score"] + 40.0


def test_blender_to_mujoco_bridge_adapter_physics_and_bounds(tmp_path: Path):
    import json

    # Create minimal valid unit-cube OBJ files to verify Blender->MuJoCo bridge CI-wide without needing Blender installed
    cube_obj = (
        "v -0.02 -0.02 -0.03\nv 0.02 -0.02 -0.03\nv 0.02 0.02 -0.03\nv -0.02 0.02 -0.03\n"
        "v -0.02 -0.02 0.03\nv 0.02 -0.02 0.03\nv 0.02 0.02 0.03\nv -0.02 0.02 0.03\n"
        "f 1 2 3\nf 1 3 4\nf 5 7 6\nf 5 8 7\nf 1 5 6\nf 1 6 2\n"
        "f 2 6 7\nf 2 7 3\nf 3 7 8\nf 3 8 4\nf 4 8 5\nf 4 5 1\n"
    )
    (tmp_path / "env_floor.obj").write_text(cube_obj, encoding="utf-8")
    (tmp_path / "manip_vase.obj").write_text(cube_obj, encoding="utf-8")
    (tmp_path / "manip_tray.obj").write_text(cube_obj, encoding="utf-8")

    manifest = {
        "source_blend": "synthetic_ci_test.blend",
        "primary_table": {
            "name": "coffee_table_large_top",
            "center": [0.48, -0.52, 0.48],
            "size": [1.22, 0.72, 0.025],
            "z_top": 0.4925,
            "area": 0.8784,
        },
        "all_tables": [
            {
                "name": "coffee_table_large_top",
                "center": [0.48, -0.52, 0.48],
                "size": [1.22, 0.72, 0.025],
                "z_top": 0.4925,
                "area": 0.8784,
            }
        ],
        "env_groups": [
            {"id": "floor", "mesh_file": "env_floor.obj", "rgba": [0.7, 0.6, 0.5, 1.0], "roughness": 0.4, "metallic": 0.0, "num_verts": 8, "num_tris": 12}
        ],
        "manipulable_objects": [
            {"name": "manip_green_vase", "mesh_file": "manip_vase.obj", "position": [0.66, -0.42, 0.53], "size": [0.044, 0.044, 0.08], "rgba": [0.05, 0.35, 0.2, 1.0], "movable": True},
            {"name": "manip_coaster_tray", "mesh_file": "manip_tray.obj", "position": [0.28, -0.56, 0.496], "size": [0.14, 0.14, 0.008], "rgba": [0.25, 0.14, 0.08, 1.0], "movable": False},
        ],
    }
    (tmp_path / "bridge_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    adapter = BlenderRoomFrankaAdapter(tmp_path, record_video=False)
    bounds = adapter.get_recommended_workspace_bounds()
    assert bounds.z_min > 0.4925
    audit = adapter.get_physics_audit_metrics()
    assert audit["max_penetration_m"] < 0.005
    assert audit["out_of_table_objects"] == []
    wrist = adapter.get_wrist_rgb()
    assert wrist.shape == (240, 320, 3) and float(wrist.mean()) > 15.0
    adapter.close()


def test_cycles_robot_renderer_visual_spec_and_oblique_v2_mass(tmp_path: Path):
    import json

    # Verify official Franka Panda visual mesh parser maps all 11 rigid links cleanly
    spec = parse_panda_visual_spec()
    assert set(FRANKA_BODY_NAMES).issubset(spec.keys())
    assert all(len(spec[b]) >= 1 for b in FRANKA_BODY_NAMES)

    # Verify oblique V2 room layout (tdy > tdx) + flat 0-volume artwork plane shell inertia + realistic 0.11kg object mass
    cube_obj = (
        "v -0.02 -0.02 -0.04\nv 0.02 -0.02 -0.04\nv 0.02 0.02 -0.04\nv -0.02 0.02 -0.04\n"
        "v -0.02 -0.02 0.04\nv 0.02 -0.02 0.04\nv 0.02 0.02 0.04\nv -0.02 0.02 0.04\n"
        "f 1 2 3\nf 1 3 4\nf 5 7 6\nf 5 8 7\nf 1 5 6\nf 1 6 2\n"
        "f 2 6 7\nf 2 7 3\nf 3 7 8\nf 3 8 4\nf 4 8 5\nf 4 5 1\n"
    )
    flat_plane_obj = "v 1.8 0.0 1.5\nv 1.8 0.4 1.5\nv 1.8 0.4 1.9\nv 1.8 0.0 1.9\nf 1 2 3\nf 1 3 4\n"
    (tmp_path / "env_art_plane.obj").write_text(flat_plane_obj, encoding="utf-8")
    (tmp_path / "manip_vase.obj").write_text(cube_obj, encoding="utf-8")

    manifest = {
        "source_blend": "v2_oblique_ci.blend",
        "primary_table": {
            "name": "coffee_table_large_top",
            "center": [0.40, 0.55, 0.435],
            "size": [0.64, 0.90, 0.010],
            "z_top": 0.440,
            "area": 0.576,
        },
        "all_tables": [
            {
                "name": "coffee_table_large_top",
                "center": [0.40, 0.55, 0.435],
                "size": [0.64, 0.90, 0.010],
                "z_top": 0.440,
                "area": 0.576,
            }
        ],
        "env_groups": [
            {"id": "art_plane", "mesh_file": "env_art_plane.obj", "rgba": [0.8, 0.8, 0.8, 1.0], "roughness": 0.3, "metallic": 0.0, "num_verts": 4, "num_tris": 2}
        ],
        "manipulable_objects": [
            {"name": "manip_green_vase", "mesh_file": "manip_vase.obj", "position": [0.28, 0.47, 0.483], "size": [0.046, 0.046, 0.086], "rgba": [0.05, 0.35, 0.2, 1.0], "movable": True},
        ],
    }
    (tmp_path / "bridge_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    adapter = BlenderRoomFrankaAdapter(tmp_path, record_video=False)
    # Oblique right-wall room places Franka pedestal on -X open side of the table
    assert adapter._robot_base[0] < 0.0
    bid = adapter._mj.mj_name2id(adapter.model, adapter._mj.mjtObj.mjOBJ_BODY, "manip_green_vase")
    assert 0.05 < float(adapter.model.body_mass[bid]) < 0.25, "Visual mesh must not inflate rigid-body mass!"
    adapter.close()


def test_scene_agnostic_obstacle_aware_robot_placement_and_prompt_hygiene(tmp_path: Path):
    import json

    # 1. Verify autonomous Real2Sim system prompts contain zero hardcoded room coordinates
    combined = BLUEPRINT_SYSTEM_PROMPT + MODULE_SYSTEM_PROMPT + CRITIC_SYSTEM_PROMPT
    for forbidden_hardcode in ("1.85", "right_wall_x", "17.2mm", "nordic_living_room"):
        assert forbidden_hardcode not in combined

    # 2. Verify obstacle-aware Franka pedestal automatically avoids an obstacle blocking the -Y side
    cube_obj = (
        "v -0.02 -0.02 -0.04\nv 0.02 -0.02 -0.04\nv 0.02 0.02 -0.04\nv -0.02 0.02 -0.04\n"
        "v -0.02 -0.02 0.04\nv 0.02 -0.02 0.04\nv 0.02 0.02 0.04\nv -0.02 0.02 0.04\n"
        "f 1 2 3\nf 1 3 4\nf 5 7 6\nf 5 8 7\nf 1 5 6\nf 1 6 2\n"
        "f 2 6 7\nf 2 7 3\nf 3 7 8\nf 3 8 4\nf 4 8 5\nf 4 5 1\n"
    )
    (tmp_path / "env_floor.obj").write_text(cube_obj, encoding="utf-8")
    (tmp_path / "manip_vase.obj").write_text(cube_obj, encoding="utf-8")
    manifest = {
        "source_blend": "obstacle_aware_ci.blend",
        "primary_table": {
            "name": "coffee_table_large_top",
            "center": [0.0, 0.0, 0.43],
            "size": [0.70, 0.70, 0.01],
            "z_top": 0.435,
            "area": 0.49,
        },
        "all_tables": [
            {"name": "coffee_table_large_top", "center": [0.0, 0.0, 0.43], "size": [0.70, 0.70, 0.01], "z_top": 0.435, "area": 0.49}
        ],
        "env_groups": [
            {"id": "floor", "mesh_file": "env_floor.obj", "rgba": [0.7, 0.6, 0.5, 1.0], "roughness": 0.4, "metallic": 0.0, "num_verts": 8, "num_tris": 12}
        ],
        "manipulable_objects": [
            {"name": "manip_green_vase", "mesh_file": "manip_vase.obj", "position": [0.10, 0.05, 0.48], "size": [0.045, 0.045, 0.08], "rgba": [0.05, 0.35, 0.2, 1.0], "movable": True},
        ],
        "scene_camera": {"location": [-1.8, -1.8, 1.3], "forward": [0.7, 0.7, -0.2], "lens_mm": 22.0},
        # Place a blocking sofa on -Y and +X so only -X (camera-facing open side!) is unobstructed
        "obstacle_bboxes": [
            {"name": "blocking_table_neg_y", "min": [-0.4, -0.9, 0.0], "max": [0.4, -0.4, 0.5]},
            {"name": "blocking_sofa_pos_x", "min": [0.4, -1.0, 0.0], "max": [1.3, 1.0, 0.8]},
        ],
    }
    (tmp_path / "bridge_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    adapter = BlenderRoomFrankaAdapter(tmp_path, record_video=False)
    assert adapter._robot_base[0] < -0.4, f"Expected unobstructed -X placement, got {adapter._robot_base}"
    adapter.close()
