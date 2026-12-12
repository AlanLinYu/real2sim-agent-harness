"""
Run both advanced v2 demos:
  1. Video-to-Sim Dynamic Perception & Closed-Loop Visual-Physics Calibration
     -> assets/real2sim_side_by_side.gif
  2. Gym-Anything Style 5-Gate Adversarial Scene Creation-Audit Loop
     -> assets/scene_creation_audit.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.harness import SceneAuditor, SceneCreationHarness, WorkspaceBounds
from src.real2sim import VideoObjectTracker


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "real2sim_config.yaml").read_text(encoding="utf-8"))
    cal_cfg = cfg["calibration"]
    out_dir = ROOT / "outputs" / "v2_demos"
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = ROOT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Video-to-Sim Calibration & 3-Panel Comparison GIF
    tracker = VideoObjectTracker(
        push_force_x=2.05,
        push_duration_sec=float(cal_cfg["push_duration_sec"]),
        rollout_duration_sec=1.35,
        frame_stride=5,
    )
    v2s_report = tracker.run_video2sim_calibration(
        true_params=cal_cfg["true_physics"],
        initial_guess=cal_cfg["initial_guess"],
        bounds=cal_cfg["bounds"],
        side_by_side_gif_path=assets_dir / "real2sim_side_by_side.gif",
    )
    (out_dir / "video2sim_report.json").write_text(
        json.dumps(v2s_report.to_dict(), indent=2), encoding="utf-8"
    )
    print(
        f"[Video2Sim] Tracked {v2s_report.num_frames} RGB-D frames (vision tracking RMSE={v2s_report.vision_tracking_rmse_mm:.2f}mm) | "
        f"Traj RMSE: {v2s_report.before_traj_rmse_cm:.2f}cm -> {v2s_report.after_traj_rmse_cm:.2f}cm (-{v2s_report.rmse_reduction_pct:.1f}%) | "
        f"Visual Mask IoU: {v2s_report.before_mean_mask_iou*100:.1f}% -> {v2s_report.after_mean_mask_iou*100:.1f}%"
    )

    # 2. Gym-Anything Style 5-Gate Adversarial Scene Creation-Audit Loop
    bounds = WorkspaceBounds.from_yaml(ROOT / "configs" / "workspace_bounds.yaml")
    scene_harness = SceneCreationHarness(SceneAuditor(bounds=bounds))
    scene_report = scene_harness.run_creation_audit_loop(
        figure_out_path=assets_dir / "scene_creation_audit.png"
    )
    (out_dir / "scene_creation_audit.json").write_text(
        json.dumps(
            {k: v for k, v in scene_report.items() if k != "repaired_mjcf"},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out_dir / "audited_scene_repaired.xml").write_text(
        scene_report["repaired_mjcf"], encoding="utf-8"
    )
    print(
        f"[SceneAudit] Attempt 1: {scene_report['initial_gates_passed']} gates -> "
        f"Attempt 2 (Auto-Repaired): {scene_report['final_gates_passed']} gates | Passed={scene_report['passed']}"
    )


if __name__ == "__main__":
    main()
