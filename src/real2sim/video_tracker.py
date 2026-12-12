"""
Video-to-Sim Dynamic Perception & Closed-Loop Visual-Physics Calibration.

Inspired by Real2SimLab (building calibrated simulations directly from real video):
  1. Captures a multi-frame RGB-D video sequence of a physical push rollout.
  2. Tracks the moving object purely from RGB-D pixels via segmentation + 3D back-projection
     (zero access to simulator ground-truth qpos) and estimates velocity via Savitzky-Golay filtering.
  3. Runs closed-loop physics System Identification (mass / friction / damping) against the
     vision-tracked 3D trajectory.
  4. Renders a synchronized 3-panel comparison GIF (Real Video | Before Calib | After Calib)
     and computes per-frame visual Mask IoU before vs. after calibration.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize
from scipy.signal import savgol_filter

from .perception import Real2SimPerceptionPipeline
from ..utils.recorder import save_gif


@dataclass
class Video2SimReport:
    num_frames: int
    vision_tracking_rmse_mm: float
    true_params: Dict[str, float]
    initial_params: Dict[str, float]
    calibrated_params: Dict[str, float]
    before_traj_rmse_cm: float
    after_traj_rmse_cm: float
    rmse_reduction_pct: float
    before_mean_mask_iou: float
    after_mean_mask_iou: float
    num_eval_rollouts: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _build_visual_push_mjcf(mass: float, friction: float, damping: float) -> str:
    """Studio-lit tabletop push arena with subtle metric track markers for clear visual comparison."""
    return f"""
<mujoco model="video2sim_push_arena">
  <option timestep="0.005" gravity="0 0 -9.81" viscosity="{damping:.5f}"/>
  <visual>
    <global offwidth="360" offheight="270"/>
    <headlight ambient="0.36 0.36 0.40" diffuse="0.55 0.55 0.55" specular="0.2 0.2 0.2"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.93 0.95 0.98" rgb2="0.80 0.84 0.91" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.89 0.91 0.95" rgb2="0.81 0.84 0.89" width="512" height="512"/>
    <material name="table_mat" texture="grid" texrepeat="7 5" reflectance="0.06"/>
  </asset>
  <worldbody>
    <light pos="0.25 -0.45 1.05" dir="-0.2 0.4 -1" diffuse="0.85 0.85 0.85" castshadow="true"/>
    <light pos="-0.45 0.35 0.85" dir="0.35 -0.25 -1" diffuse="0.32 0.35 0.42" castshadow="false"/>
    <camera name="track_cam" pos="0.0 -0.74 0.44" xyaxes="1 0 0 0 0.50 0.866" fovy="44"/>

    <geom name="table" type="box" pos="0 0 -0.025" size="0.46 0.32 0.025"
          material="table_mat" friction="{friction:.5f} 0.005 0.001" solref="0.006 1"/>
    <!-- Start / Mid / End reference tick strips on tabletop (purely visual) -->
    <geom name="tick_start" type="box" pos="-0.20 0.0 0.0005" size="0.003 0.14 0.0005" rgba="0.35 0.45 0.60 0.5" contype="0" conaffinity="0"/>
    <geom name="tick_mid" type="box" pos="0.00 0.0 0.0005" size="0.003 0.14 0.0005" rgba="0.35 0.45 0.60 0.5" contype="0" conaffinity="0"/>
    <geom name="tick_end" type="box" pos="0.15 0.0 0.0005" size="0.003 0.14 0.0005" rgba="0.10 0.65 0.42 0.65" contype="0" conaffinity="0"/>

    <body name="probe_block" pos="-0.20 0.0 0.032">
      <freejoint name="block_free"/>
      <geom name="block_geom" type="box" size="0.032 0.032 0.032"
            rgba="0.88 0.20 0.22 1" mass="{mass:.5f}" friction="{friction:.5f} 0.005 0.001"/>
    </body>
  </worldbody>
</mujoco>
"""


def _segment_red_mask(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 110, 70], np.uint8), np.array([10, 255, 255], np.uint8))
    m2 = cv2.inRange(hsv, np.array([170, 110, 70], np.uint8), np.array([180, 255, 255], np.uint8))
    mask = cv2.bitwise_or(m1, m2)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask > 0


def _mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = int(np.logical_and(m1, m2).sum())
    union = int(np.logical_or(m1, m2).sum())
    return float(inter / union) if union > 0 else 0.0


def _compose_three_panel_frame(
    f_real: np.ndarray,
    f_init: np.ndarray,
    f_cal: np.ndarray,
    t_sec: float,
    iou_init: float,
    iou_cal: float,
) -> np.ndarray:
    """Stitch Real | Before Calib | After Calib frames with crisp top HUD badges."""
    h, w, _ = f_real.shape
    gap = 6
    bar_h = 30
    canvas = Image.new("RGB", (w * 3 + gap * 2, h + bar_h), (15, 23, 42))

    panels = [
        (0, f_real, f"1. REAL VIDEO (t={t_sec:.2f}s)", (37, 99, 235)),
        (w + gap, f_init, f"2. BEFORE CALIB | IoU={iou_init*100:.0f}%", (220, 38, 38)),
        ((w + gap) * 2, f_cal, f"3. AFTER CALIB | IoU={iou_cal*100:.0f}%", (5, 150, 105)),
    ]
    draw = ImageDraw.Draw(canvas)
    for x0, frame, title, accent in panels:
        canvas.paste(Image.fromarray(frame), (x0, bar_h))
        draw.rectangle([(x0, 0), (x0 + w, bar_h - 1)], fill=(15, 23, 42))
        draw.rectangle([(x0, bar_h - 3), (x0 + w, bar_h - 1)], fill=accent)
        draw.text((x0 + 10, 8), title, fill=(248, 250, 252))

    return np.asarray(canvas)


class VideoObjectTracker:
    """Extracts 3D metric trajectories purely from RGB-D video frames and runs Video-to-Sim calibration."""

    def __init__(
        self,
        push_force_x: float = 2.05,
        push_duration_sec: float = 0.35,
        rollout_duration_sec: float = 1.35,
        frame_stride: int = 5,
    ):
        import mujoco

        self._mj = mujoco
        self.push_force_x = push_force_x
        self.push_duration_sec = push_duration_sec
        self.rollout_duration_sec = rollout_duration_sec
        self.frame_stride = frame_stride

    def rollout_push(
        self,
        mass: float,
        friction: float,
        damping: float,
        render_video: bool = False,
        width: int = 320,
        height: int = 240,
    ) -> Dict[str, Any]:
        """Run a MuJoCo push rollout; optionally capture synchronized RGB-D frames."""
        xml = _build_visual_push_mjcf(mass, friction, damping)
        model = self._mj.MjModel.from_xml_string(xml)
        data = self._mj.MjData(model)
        bid = self._mj.mj_name2id(model, self._mj.mjtObj.mjOBJ_BODY, "probe_block")

        for _ in range(15):
            self._mj.mj_step(model, data)

        dt = float(model.opt.timestep)
        n_steps = int(self.rollout_duration_sec / dt)
        times_f: List[float] = []
        gt_xs: List[float] = []
        gt_vs: List[float] = []
        rgb_frames: List[np.ndarray] = []
        depth_frames: List[np.ndarray] = []

        renderer = self._mj.Renderer(model, height=height, width=width) if render_video else None
        cam_id = self._mj.mj_name2id(model, self._mj.mjtObj.mjOBJ_CAMERA, "track_cam")
        cam_pos = data.cam_xpos[cam_id].copy()
        cam_rot = data.cam_xmat[cam_id].reshape(3, 3).copy()
        fovy = float(model.cam_fovy[cam_id])

        for i in range(n_steps):
            t = i * dt
            fx = self.push_force_x if t < self.push_duration_sec else 0.0
            vx = float(data.qvel[0])
            data.xfrc_applied[bid, 0] = fx - damping * vx
            self._mj.mj_step(model, data)

            if i % self.frame_stride == 0:
                times_f.append(t)
                gt_xs.append(float(data.qpos[0]))
                gt_vs.append(float(data.qvel[0]))
                if renderer is not None:
                    renderer.disable_depth_rendering()
                    renderer.update_scene(data, camera="track_cam")
                    rgb_frames.append(renderer.render().copy())
                    renderer.enable_depth_rendering()
                    renderer.update_scene(data, camera="track_cam")
                    depth_frames.append(renderer.render().copy().astype(np.float32))
                    renderer.disable_depth_rendering()

        if renderer is not None:
            renderer.close()

        return {
            "times": np.array(times_f, dtype=np.float64),
            "gt_x": np.array(gt_xs, dtype=np.float64),
            "gt_v": np.array(gt_vs, dtype=np.float64),
            "rgb_frames": rgb_frames,
            "depth_frames": depth_frames,
            "cam_pos": cam_pos,
            "cam_rot": cam_rot,
            "fovy": fovy,
        }

    @staticmethod
    def track_3d_x_from_rgbd_video(
        rgb_frames: List[np.ndarray],
        depth_frames: List[np.ndarray],
        cam_pos: np.ndarray,
        cam_rot: np.ndarray,
        fovy: float,
        dt_frame: float,
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        """
        Pure vision-based 3D trajectory extraction:
        RGB-D -> red mask -> world 3D point cloud -> robust centroid X(t) -> Savitzky-Golay velocity V(t).
        """
        xs: List[float] = []
        masks: List[np.ndarray] = []
        last_x = -0.20

        for rgb, depth in zip(rgb_frames, depth_frames):
            mask = _segment_red_mask(rgb)
            masks.append(mask)
            pts = Real2SimPerceptionPipeline.backproject_mask_to_world(
                mask, depth, cam_pos, cam_rot, fovy
            )
            if len(pts) >= 20:
                x_est = float(np.median(pts[:, 0]))
                last_x = x_est
            xs.append(last_x)

        x_arr = np.array(xs, dtype=np.float64)
        win = min(9, len(x_arr) if len(x_arr) % 2 == 1 else len(x_arr) - 1)
        if win >= 5:
            x_smooth = savgol_filter(x_arr, window_length=win, polyorder=2)
            v_est = savgol_filter(x_arr, window_length=win, polyorder=2, deriv=1, delta=dt_frame)
        else:
            x_smooth = x_arr
            v_est = np.gradient(x_arr, dt_frame)
        return x_smooth, v_est, masks

    def run_video2sim_calibration(
        self,
        true_params: Dict[str, float],
        initial_guess: Dict[str, float],
        bounds: Dict[str, List[float]],
        side_by_side_gif_path: str | Path,
    ) -> Video2SimReport:
        """Execute full Video -> 3D Vision Tracking -> Physics Calibration -> 3-Panel Visual Verification."""
        # 1. Capture "Real" RGB-D video with hidden ground-truth physics
        real_rollout = self.rollout_push(
            true_params["mass"],
            true_params["friction"],
            true_params["damping"],
            render_video=True,
        )
        dt_frame = float(real_rollout["times"][1] - real_rollout["times"][0])

        # 2. Extract 3D trajectory purely from video frames (no qpos cheating!)
        x_tracked, v_tracked, real_masks = self.track_3d_x_from_rgbd_video(
            real_rollout["rgb_frames"],
            real_rollout["depth_frames"],
            real_rollout["cam_pos"],
            real_rollout["cam_rot"],
            real_rollout["fovy"],
            dt_frame,
        )
        tracking_rmse_mm = float(np.sqrt(np.mean((x_tracked - real_rollout["gt_x"]) ** 2)) * 1000.0)

        # 3. Evaluate uncalibrated baseline simulation (with video frames for side-by-side comparison)
        init_rollout = self.rollout_push(
            initial_guess["mass"],
            initial_guess["friction"],
            initial_guess["damping"],
            render_video=True,
        )
        before_rmse_cm = float(np.sqrt(np.mean((init_rollout["gt_x"] - x_tracked) ** 2)) * 100.0)

        # 4. Optimize physics parameters directly against vision-tracked trajectory
        b_list = [tuple(bounds["mass"]), tuple(bounds["friction"]), tuple(bounds["damping"])]
        eval_count = 0

        def objective(theta: np.ndarray) -> float:
            nonlocal eval_count
            eval_count += 1
            m = float(np.clip(theta[0], b_list[0][0], b_list[0][1]))
            mu = float(np.clip(theta[1], b_list[1][0], b_list[1][1]))
            c = float(np.clip(theta[2], b_list[2][0], b_list[2][1]))
            sim = self.rollout_push(m, mu, c, render_video=False)
            pos_rmse = float(np.sqrt(np.mean((sim["gt_x"] - x_tracked) ** 2)))
            vel_rmse = float(np.sqrt(np.mean((sim["gt_v"] - v_tracked) ** 2)))
            return pos_rmse + 0.15 * vel_rmse

        best_theta = np.array(
            [initial_guess["mass"], initial_guess["friction"], initial_guess["damping"]],
            dtype=np.float64,
        )
        best_val = objective(best_theta)
        for m_c in np.linspace(b_list[0][0] + 0.15, b_list[0][1] - 0.35, 3):
            for mu_c in np.linspace(b_list[1][0] + 0.08, b_list[1][1] - 0.30, 3):
                cand = np.array([m_c, mu_c, 0.12], dtype=np.float64)
                val = objective(cand)
                if val < best_val:
                    best_val = val
                    best_theta = cand

        res = minimize(
            objective,
            x0=best_theta,
            method="Nelder-Mead",
            bounds=b_list,
            options={"maxiter": 130, "xatol": 1e-3, "fatol": 1e-4},
        )
        cal_params = {
            "mass": round(float(res.x[0]), 4),
            "friction": round(float(res.x[1]), 4),
            "damping": round(float(res.x[2]), 4),
        }

        # 5. Re-render calibrated simulation video & compute frame-by-frame Mask IoU
        cal_rollout = self.rollout_push(
            cal_params["mass"], cal_params["friction"], cal_params["damping"], render_video=True
        )
        after_rmse_cm = float(np.sqrt(np.mean((cal_rollout["gt_x"] - x_tracked) ** 2)) * 100.0)
        reduction_pct = max(0.0, (1.0 - after_rmse_cm / max(1e-6, before_rmse_cm)) * 100.0)

        ious_init: List[float] = []
        ious_cal: List[float] = []
        stitched_frames: List[np.ndarray] = []
        for idx, (fr, fi, fc, mr) in enumerate(
            zip(
                real_rollout["rgb_frames"],
                init_rollout["rgb_frames"],
                cal_rollout["rgb_frames"],
                real_masks,
            )
        ):
            mi = _segment_red_mask(fi)
            mc = _segment_red_mask(fc)
            iou_i = _mask_iou(mr, mi)
            iou_c = _mask_iou(mr, mc)
            ious_init.append(iou_i)
            ious_cal.append(iou_c)
            stitched_frames.append(
                _compose_three_panel_frame(
                    fr, fi, fc, float(real_rollout["times"][idx]), iou_i, iou_c
                )
            )

        # Hold final frame briefly so viewers can clearly inspect final alignment
        stitched_frames.extend([stitched_frames[-1]] * 12)
        save_gif(stitched_frames, side_by_side_gif_path, fps=16)

        return Video2SimReport(
            num_frames=len(real_rollout["rgb_frames"]),
            vision_tracking_rmse_mm=round(tracking_rmse_mm, 2),
            true_params=true_params,
            initial_params=initial_guess,
            calibrated_params=cal_params,
            before_traj_rmse_cm=round(before_rmse_cm, 2),
            after_traj_rmse_cm=round(after_rmse_cm, 2),
            rmse_reduction_pct=round(reduction_pct, 2),
            before_mean_mask_iou=round(float(np.mean(ious_init)), 4),
            after_mean_mask_iou=round(float(np.mean(ious_cal)), 4),
            num_eval_rollouts=eval_count,
        )
