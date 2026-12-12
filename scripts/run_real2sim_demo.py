"""
End-to-End Real2Sim + Physics Calibration + Digital Cousins Expansion Demo.

Pipeline stages:
  1. Capture metric RGB-D frame from MuJoCo scene (simulating RealSense input).
  2. Segment tabletop objects & back-project masked depth to 3D world point clouds + 6D poses.
  3. Run closed-loop Real-vs-Sim trajectory optimization to calibrate mass, friction, and damping.
  4. Export Digital Twin assets (OpenUSD .usda + Trimesh .obj + MuJoCo .xml).
  5. Synthesize 5 collision-audited Digital Cousin scenes & render a 2x3 visual comparison grid.
  6. Distill verified calibration & scene schema into SkillLibrary.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adapters import MuJoCoTabletopAdapter
from src.harness import SkillLibrary
from src.real2sim import (
    DigitalCousinGenerator,
    PhysicsCalibrator,
    Real2SimPerceptionPipeline,
    export_openusd_usda,
    export_trimesh_assets,
)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "real2sim_config.yaml").read_text(encoding="utf-8"))
    out_dir = ROOT / "outputs" / "real2sim"
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = ROOT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Capture calibrated RGB-D frame from MuJoCo tabletop
    adapter = MuJoCoTabletopAdapter(record_video=False)
    adapter.reset("pick_and_place", seed=0)
    rgb, depth = adapter.get_rgb_depth(width=640, height=480)

    import mujoco
    cam_id = mujoco.mj_name2id(adapter.model, mujoco.mjtObj.mjOBJ_CAMERA, "front_cam")
    cam_pos = adapter.data.cam_xpos[cam_id].copy()
    cam_rot_c2w = adapter.data.cam_xmat[cam_id].reshape(3, 3).copy()
    fovy = float(adapter.model.cam_fovy[cam_id])
    gt_objects = adapter.get_scene_objects()
    adapter.close()

    # 2. Visual Perception: Segmentation + 3D Back-Projection + 6D Pose Estimation
    perception = Real2SimPerceptionPipeline()
    perceived_objs, masks = perception.estimate_objects_6d(
        rgb, depth, cam_pos=cam_pos, cam_rot_c2w=cam_rot_c2w, fovy_deg=fovy
    )
    perception.save_perception_figure(
        rgb, depth, masks, perceived_objs, assets_dir / "real2sim_perception.png"
    )

    pose_errors_cm = {}
    for pobj in perceived_objs:
        if pobj.name in gt_objects:
            gt_p = np.array(gt_objects[pobj.name].position)
            est_p = np.array(pobj.position_3d)
            err_cm = float(np.linalg.norm(gt_p - est_p) * 100.0)
            pose_errors_cm[pobj.name] = round(err_cm, 2)
    print(f"[Real2Sim] Perceived {len(perceived_objs)} objects | 3D centroid errors (cm): {pose_errors_cm}")

    # 3. Closed-Loop Physics Parameter Calibration (System Identification)
    cal_cfg = cfg["calibration"]
    calibrator = PhysicsCalibrator(
        push_force_x=float(cal_cfg["push_force_x"]),
        push_duration_sec=float(cal_cfg["push_duration_sec"]),
        rollout_duration_sec=float(cal_cfg["rollout_duration_sec"]),
    )
    cal_report, trajectories = calibrator.calibrate(
        true_params=cal_cfg["true_physics"],
        initial_guess=cal_cfg["initial_guess"],
        bounds=cal_cfg["bounds"],
    )
    calibrator.save_calibration_figure(
        cal_report, trajectories, assets_dir / "calibration_report.png"
    )
    print(
        f"[Real2Sim] Physics calibrated in {cal_report.num_evaluations} rollouts: "
        f"RMSE {cal_report.initial_rmse_m*100:.2f}cm -> {cal_report.calibrated_rmse_m*100:.2f}cm "
        f"(-{cal_report.error_reduction_pct:.1f}%)"
    )

    # 4. Export OpenUSD (.usda) & 3D OBJ Meshes
    usda_path = export_openusd_usda(
        perceived_objs, cal_report.calibrated_params, out_dir / "digital_twin.usda"
    )
    mesh_paths = export_trimesh_assets(perceived_objs, out_dir / "meshes")
    print(f"[Real2Sim] Exported OpenUSD -> {usda_path} & {len(mesh_paths)} OBJ meshes")

    # 5. Generate & Audit 5 Digital Cousins + 2x3 Visual Comparison Grid
    dc_cfg = cfg["digital_cousins"]
    dc_gen = DigitalCousinGenerator(
        min_clearance_m=float(dc_cfg["min_object_clearance"]),
        x_bounds=tuple(dc_cfg["table_bounds"]["x"]),
        y_bounds=tuple(dc_cfg["table_bounds"]["y"]),
    )
    cousins_manifest = dc_gen.generate_and_render_grid(
        base_objects=perceived_objs,
        calibrated_physics=cal_report.calibrated_params,
        out_dir=out_dir / "cousins",
        grid_image_path=assets_dir / "digital_cousins_grid.png",
        num_variants=int(dc_cfg["num_variants"]),
        seed=int(dc_cfg["seed"]),
    )
    passed_count = sum(1 for c in cousins_manifest if c["physics_audit"]["passed"])
    print(f"[Real2Sim] Digital Cousins audited: {passed_count}/{len(cousins_manifest)} PASSED")

    # 6. Distill Verified Real2Sim Pipeline as a Reusable Skill
    skills = SkillLibrary(ROOT / "skills" / "skill_registry.json")
    skill_payload = {
        "pipeline": ["rgb_d_capture", "segmentation", "depth_backproj_6d", "powell_physics_sysid", "openusd_export", "digital_cousins"],
        "calibrated_physics": cal_report.calibrated_params,
        "pose_errors_cm": pose_errors_cm,
        "cousins_audit_pass_rate": f"{passed_count}/{len(cousins_manifest)}",
    }
    skills.register(
        skill_id="real2sim_tabletop_calibrated",
        name="Real2Sim Tabletop Digital Twin & Physics SysID",
        category="real2sim",
        description="End-to-end RGB-D segmentation, 6D pose estimation, Powell physics calibration, OpenUSD export, and audited Digital Cousins generation.",
        tags=["real2sim", "openusd", "physics_calibration", "digital_cousins", "tabletop"],
        code_or_config=json.dumps(skill_payload, indent=2),
        verified_metrics={
            "rmse_reduction_pct": cal_report.error_reduction_pct,
            "mean_pose_error_cm": round(float(np.mean(list(pose_errors_cm.values()))), 2) if pose_errors_cm else 0.0,
            "cousins_passed": passed_count,
        },
    )

    summary = {
        "perceived_objects": [o.to_dict() for o in perceived_objs],
        "pose_errors_cm": pose_errors_cm,
        "calibration": cal_report.to_dict(),
        "digital_cousins": cousins_manifest,
    }
    (out_dir / "real2sim_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Real2Sim] Summary saved -> {out_dir / 'real2sim_summary.json'}")


if __name__ == "__main__":
    main()
