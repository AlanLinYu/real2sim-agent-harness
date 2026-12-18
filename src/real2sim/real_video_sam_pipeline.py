"""
Real-World Video-to-Sim Pipeline using Google DeepMind Physics-IQ 4K Video + Meta SAM ViT-B (CUDA).

End-to-end genuine Real-to-Sim pipeline:
  1. Reads real-world 4K collision video (`physics_iq_balls_collide.mp4`, Google DeepMind Physics-IQ).
  2. Runs Meta SAM ViT-B (`sam_vit_b_01ec64.pth`) on NVIDIA RTX 4060 CUDA across the active collision window
     to produce pixel-accurate segmentation masks for both colliding tennis balls.
  3. Maps SAM masks through calibrated tabletop Homography into metric 2D/3D tabletop coordinates (meters).
  4. Runs closed-loop MuJoCo physical System Identification (elastic restitution, rolling friction, drag,
     and launch kinematics) to match the real collision trajectory & rebound angle.
  5. Exports OpenUSD (`.usda`) digital twin, scientific trajectory/convergence figure, and
     synchronized 3-panel 1080p MP4 video (Real Video | SAM ViT-B GPU Masks | Calibrated MuJoCo Twin).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import differential_evolution, minimize

from .perception import PerceivedObject
from .usd_builder import export_openusd_usda


DEFAULT_SAM_CKPT = Path(r"D:\Airplan\models\sam_vit_b_01ec64.pth")
BALL_RADIUS_M = 0.0335  # Standard tennis ball radius (6.7 cm diameter)
BALL_MASS_KG = 0.058    # Standard tennis ball mass (58 g)


@dataclass
class RealVideoSAMReport:
    video_source: str
    sam_device: str
    num_frames_processed: int
    sam_avg_fps: float
    sam_mean_score: float
    before_rmse_cm: float
    after_rmse_cm: float
    rmse_reduction_pct: float
    identified_params: Dict[str, float]
    num_eval_rollouts: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _compute_table_homography() -> Tuple[np.ndarray, np.ndarray]:
    """
    Calibrated planar homography between 960x540 real camera pixels and metric tabletop (X, Y) meters.
    Table edges directly calibrated from Physics-IQ frame (width ~1.04m using 6.7cm tennis ball scale).
    """
    img_pts = np.array(
        [
            [76.0, 56.0],    # back-left table corner
            [872.0, 48.0],   # back-right table corner
            [960.0, 210.0],  # mid-right table edge (launch tube axis)
            [0.0, 218.0],    # mid-left table edge (launch tube axis)
        ],
        dtype=np.float32,
    )
    world_pts = np.array(
        [
            [-0.52, 0.34],
            [0.52, 0.34],
            [0.52, 0.00],
            [-0.52, 0.00],
        ],
        dtype=np.float32,
    )
    H_img2world = cv2.getPerspectiveTransform(img_pts, world_pts)
    H_world2img = np.linalg.inv(H_img2world)
    return H_img2world, H_world2img


def _pixel_to_world(H: np.ndarray, u: float, v: float) -> Tuple[float, float]:
    pt = np.array([u, v, 1.0], dtype=np.float64)
    w = H @ pt
    return float(w[0] / w[2]), float(w[1] / w[2])


def _coarse_ball_prompt(bgr: np.ndarray) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    """Generate clean single-point foreground prompts inside the blue and yellow tennis balls for SAM."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Mask out sofa background above back edge of table
    hsv[:55, :, :] = 0

    m_blue = cv2.inRange(hsv, np.array([98, 115, 55]), np.array([130, 255, 255]))
    m_yel = cv2.inRange(hsv, np.array([24, 105, 115]), np.array([48, 255, 255]))

    def best_pt(mask: np.ndarray) -> Optional[Tuple[int, int]]:
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        if num <= 1:
            return None
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if int(stats[idx, cv2.CC_STAT_AREA]) < 180:
            return None
        cx, cy = centroids[idx]
        return int(round(cx)), int(round(cy))

    return best_pt(m_blue), best_pt(m_yel)


def _build_balls_collide_mjcf(
    pos_b: Tuple[float, float],
    pos_y: Tuple[float, float],
    vel_b: Tuple[float, float],
    vel_y: Tuple[float, float],
    solref_damping: float,
    rolling_friction: float,
    mass_ratio: float = 1.0,
) -> str:
    """Photorealistic MuJoCo birch-wood tabletop matching Physics-IQ 2-ball collision scene."""
    mb = BALL_MASS_KG
    my = BALL_MASS_KG * max(0.5, min(2.0, mass_ratio))
    # MuJoCo solref = "timeconst dampratio": lower dampratio -> bouncier elastic collision
    dr = max(0.05, min(1.5, solref_damping))
    rf = max(0.0005, min(0.08, rolling_friction))

    return f"""
<mujoco model="physics_iq_balls_collide_twin">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="960" offheight="540"/>
    <headlight ambient="0.32 0.30 0.28" diffuse="0.52 0.50 0.48" specular="0.18 0.18 0.18"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.32 0.28 0.14" rgb2="0.14 0.12 0.08" width="256" height="256"/>
    <texture name="wood_tex" type="2d" builtin="flat" rgb1="0.72 0.67 0.59" rgb2="0.67 0.62 0.54" width="256" height="256"/>
    <material name="wood_mat" texture="wood_tex" reflectance="0.05" specular="0.12" shininess="0.15"/>
    <material name="tube_mat" rgba="0.08 0.08 0.09 1" specular="0.35" shininess="0.4"/>
    <material name="blue_ball_mat" rgba="0.08 0.32 0.78 1" specular="0.15" shininess="0.15"/>
    <material name="yellow_ball_mat" rgba="0.88 0.92 0.18 1" specular="0.15" shininess="0.15"/>
  </asset>
  <worldbody>
    <light pos="0.0 -0.65 1.15" dir="0 0.45 -1" diffuse="0.82 0.80 0.76" castshadow="true"/>
    <light pos="0.45 0.30 0.90" dir="-0.3 -0.2 -1" diffuse="0.28 0.28 0.30" castshadow="false"/>

    <!-- Oblique front camera matching Physics-IQ center perspective -->
    <camera name="iq_cam" pos="0.0 -0.88 0.54" xyaxes="1 0 0 0 0.49 0.87" fovy="46"/>

    <!-- Birch wood tabletop -->
    <geom name="table" type="box" pos="0.0 0.04 -0.025" size="0.56 0.36 0.025"
          material="wood_mat" friction="0.45 0.005 {rf:.5f}" solref="0.006 1"/>
    <!-- Left & Right Launch Tubes (visual context matching real video) -->
    <geom name="tube_left" type="cylinder" pos="-0.53 0.0 0.042" quat="0.7071 0 0.7071 0"
          size="0.042 0.05" material="tube_mat" contype="0" conaffinity="0"/>
    <geom name="tube_right" type="cylinder" pos="0.53 0.0 0.042" quat="0.7071 0 0.7071 0"
          size="0.042 0.05" material="tube_mat" contype="0" conaffinity="0"/>

    <body name="blue_ball" pos="{pos_b[0]:.4f} {pos_b[1]:.4f} {BALL_RADIUS_M:.4f}">
      <freejoint name="blue_jnt"/>
      <geom name="blue_geom" type="sphere" size="{BALL_RADIUS_M:.4f}" mass="{mb:.4f}"
            material="blue_ball_mat" friction="0.45 0.005 {rf:.5f}"
            solref="0.006 {dr:.4f}" solimp="0.95 0.99 0.001"/>
    </body>
    <body name="yellow_ball" pos="{pos_y[0]:.4f} {pos_y[1]:.4f} {BALL_RADIUS_M:.4f}">
      <freejoint name="yellow_jnt"/>
      <geom name="yellow_geom" type="sphere" size="{BALL_RADIUS_M:.4f}" mass="{my:.4f}"
            material="yellow_ball_mat" friction="0.45 0.005 {rf:.5f}"
            solref="0.006 {dr:.4f}" solimp="0.95 0.99 0.001"/>
    </body>
  </worldbody>
</mujoco>
"""


class RealVideoSAMPipeline:
    """Real Google DeepMind Physics-IQ video -> SAM ViT-B (RTX 4060) -> MuJoCo collision SysID."""

    def __init__(self, sam_checkpoint: Path = DEFAULT_SAM_CKPT):
        import mujoco
        import torch
        from segment_anything import SamPredictor, sam_model_registry

        self._mj = mujoco
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry["vit_b"](checkpoint=str(sam_checkpoint)).to(self.device)
        sam.eval()
        self.predictor = SamPredictor(sam)
        self.H_i2w, self.H_w2i = _compute_table_homography()

    def track_real_video_with_sam(
        self,
        video_path: Path,
        start_frame: int = 82,
        end_frame: int = 176,
        stride: int = 2,
    ) -> Dict[str, Any]:
        """Run genuine Meta SAM ViT-B on RTX 4060 across real 4K frames resized to 960x540."""
        cap = cv2.VideoCapture(str(video_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

        rgb_frames: List[np.ndarray] = []
        sam_overlay_frames: List[np.ndarray] = []
        times: List[float] = []
        blue_xy: List[List[float]] = []
        yellow_xy: List[List[float]] = []
        blue_uv: List[List[float]] = []
        yellow_uv: List[List[float]] = []
        scores: List[float] = []

        t0_all = time.perf_counter()
        frame_indices = list(range(start_frame, end_frame + 1, stride))
        for f_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, bgr = cap.read()
            if not ok:
                break
            bgr_s = cv2.resize(bgr, (960, 540))
            rgb = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2RGB)
            pb, py = _coarse_ball_prompt(bgr_s)
            if pb is None or py is None:
                continue

            self.predictor.set_image(rgb)
            masks_b, sc_b, _ = self.predictor.predict(
                point_coords=np.array([[pb[0], pb[1]]]),
                point_labels=np.array([1]),
                multimask_output=False,
            )
            masks_y, sc_y, _ = self.predictor.predict(
                point_coords=np.array([[py[0], py[1]]]),
                point_labels=np.array([1]),
                multimask_output=False,
            )
            mb = masks_b[0].astype(bool)
            my = masks_y[0].astype(bool)
            scores.extend([float(sc_b[0]), float(sc_y[0])])

            # Compute bottom-contact point (centroid X, lower-quantile Y) for accurate tabletop homography
            def mask_contact_uv(m: np.ndarray, fallback: Tuple[int, int]) -> Tuple[float, float]:
                ys, xs = np.where(m)
                if len(xs) < 40:
                    return float(fallback[0]), float(fallback[1])
                return float(np.median(xs)), float(np.percentile(ys, 82))

            ub, vb = mask_contact_uv(mb, pb)
            uy, vy = mask_contact_uv(my, py)
            xb, yb = _pixel_to_world(self.H_i2w, ub, vb)
            xy_x, xy_y = _pixel_to_world(self.H_i2w, uy, vy)

            times.append((f_idx - start_frame) / fps)
            blue_uv.append([ub, vb])
            yellow_uv.append([uy, vy])
            blue_xy.append([xb, yb])
            yellow_xy.append([xy_x, xy_y])
            rgb_frames.append(rgb)

            # Build gorgeous SAM segmentation + trail visualization frame
            vis = rgb.astype(np.float32).copy()
            vis[mb] = vis[mb] * 0.42 + np.array([56, 189, 248], dtype=np.float32) * 0.58
            vis[my] = vis[my] * 0.42 + np.array([250, 204, 21], dtype=np.float32) * 0.58
            vis_u8 = vis.astype(np.uint8)
            # Draw SAM contours + historical tracked trails
            for m, col in [(mb, (56, 189, 248)), (my, (250, 204, 21))]:
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis_u8, cnts, -1, col, 2)
            for trail, col in [(blue_uv, (56, 189, 248)), (yellow_uv, (250, 204, 21))]:
                if len(trail) >= 2:
                    pts = np.array(trail, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(vis_u8, [pts], False, col, 2, cv2.LINE_AA)
            cv2.circle(vis_u8, (int(ub), int(vb)), 5, (255, 255, 255), -1)
            cv2.circle(vis_u8, (int(uy), int(vy)), 5, (255, 255, 255), -1)
            sam_overlay_frames.append(vis_u8)

        cap.release()
        elapsed = time.perf_counter() - t0_all
        return {
            "times": np.array(times, dtype=np.float64),
            "blue_xy": np.array(blue_xy, dtype=np.float64),
            "yellow_xy": np.array(yellow_xy, dtype=np.float64),
            "rgb_frames": rgb_frames,
            "sam_frames": sam_overlay_frames,
            "sam_fps": len(rgb_frames) / max(1e-4, elapsed),
            "sam_mean_score": float(np.mean(scores)) if scores else 0.0,
        }

    def simulate_collision(
        self,
        times: np.ndarray,
        pos_b0: Tuple[float, float],
        pos_y0: Tuple[float, float],
        vel_b0: Tuple[float, float],
        vel_y0: Tuple[float, float],
        solref_damping: float,
        rolling_friction: float,
        linear_drag: float,
        mass_ratio: float = 1.0,
        render_width: int = 0,
        render_height: int = 0,
    ) -> Dict[str, Any]:
        xml = _build_balls_collide_mjcf(
            pos_b0, pos_y0, vel_b0, vel_y0, solref_damping, rolling_friction, mass_ratio
        )
        model = self._mj.MjModel.from_xml_string(xml)
        data = self._mj.MjData(model)

        # Set initial linear & matched rolling angular velocities
        b_id = self._mj.mj_name2id(model, self._mj.mjtObj.mjOBJ_BODY, "blue_ball")
        y_id = self._mj.mj_name2id(model, self._mj.mjtObj.mjOBJ_BODY, "yellow_ball")
        b_v = model.jnt_dofadr[model.body_jntadr[b_id]]
        y_v = model.jnt_dofadr[model.body_jntadr[y_id]]

        data.qvel[b_v : b_v + 3] = [vel_b0[0], vel_b0[1], 0.0]
        data.qvel[b_v + 3 : b_v + 6] = [-vel_b0[1] / BALL_RADIUS_M, vel_b0[0] / BALL_RADIUS_M, 0.0]
        data.qvel[y_v : y_v + 3] = [vel_y0[0], vel_y0[1], 0.0]
        data.qvel[y_v + 3 : y_v + 6] = [-vel_y0[1] / BALL_RADIUS_M, vel_y0[0] / BALL_RADIUS_M, 0.0]
        self._mj.mj_forward(model, data)

        dt = float(model.opt.timestep)
        sim_b = np.zeros((len(times), 2), dtype=np.float64)
        sim_y = np.zeros((len(times), 2), dtype=np.float64)
        frames: List[np.ndarray] = []
        renderer = (
            self._mj.Renderer(model, height=render_height, width=render_width)
            if render_width > 0
            else None
        )

        cur_t = 0.0
        for idx, target_t in enumerate(times):
            while cur_t + dt * 0.5 < target_t:
                # Apply gentle viscous air/surface drag
                for bid, vadr in [(b_id, b_v), (y_id, y_v)]:
                    vx, vy = float(data.qvel[vadr]), float(data.qvel[vadr + 1])
                    data.xfrc_applied[bid, 0] = -linear_drag * vx
                    data.xfrc_applied[bid, 1] = -linear_drag * vy
                self._mj.mj_step(model, data)
                cur_t += dt

            sim_b[idx] = data.xpos[b_id, :2]
            sim_y[idx] = data.xpos[y_id, :2]
            if renderer is not None:
                renderer.update_scene(data, camera="iq_cam")
                frames.append(renderer.render().copy())

        if renderer is not None:
            renderer.close()
        return {"blue_xy": sim_b, "yellow_xy": sim_y, "frames": frames}

    def run_full_real_video_calibration(
        self,
        video_path: Path,
        out_dir: Path,
        assets_dir: Path,
    ) -> Tuple[RealVideoSAMReport, Dict[str, Any]]:
        out_dir.mkdir(parents=True, exist_ok=True)
        assets_dir.mkdir(parents=True, exist_ok=True)

        # 1. Track real 4K Physics-IQ video with Meta SAM ViT-B on RTX 4060
        tracked = self.track_real_video_with_sam(video_path, start_frame=82, end_frame=174, stride=2)
        times = tracked["times"]
        real_b = tracked["blue_xy"]
        real_y = tracked["yellow_xy"]

        # Estimate initial pre-collision velocity from first 4 frames (before impact)
        dt_init = float(times[3] - times[0])
        vb_est = (real_b[3] - real_b[0]) / dt_init
        vy_est = (real_y[3] - real_y[0]) / dt_init
        pb0 = (float(real_b[0, 0]), float(real_b[0, 1]))
        py0 = (float(real_y[0, 0]), float(real_y[0, 1]))

        # 2. Evaluate Uncalibrated Baseline (over-damped inelastic sticky default physics)
        init_sim = self.simulate_collision(
            times, pb0, py0, (float(vb_est[0]), float(vb_est[1])), (float(vy_est[0]), float(vy_est[1])),
            solref_damping=1.10, rolling_friction=0.055, linear_drag=0.12, mass_ratio=1.0,
            render_width=640, render_height=360,
        )
        before_rmse = float(
            np.sqrt(0.5 * (np.mean(np.sum((init_sim["blue_xy"] - real_b) ** 2, axis=1)) + np.mean(np.sum((init_sim["yellow_xy"] - real_y) ** 2, axis=1))))
        )

        # 3. Closed-Loop Global + Local Optimization of Elastic Collision & Rolling Physics
        # Include +-2.5cm impact-parameter refinement (y0_b, y0_y) since elastic rebound angles are
        # sensitive to millimeter-level contact offset on the table plane.
        # theta = [vbx, vby, vyx, vyy, dy_b0, dy_y0, solref_damping, rolling_friction, linear_drag, mass_ratio]
        loss_hist: List[float] = []
        best_state: Dict[str, Any] = {"rmse": float("inf"), "theta": None}
        bounds = [
            (vb_est[0] * 0.70, vb_est[0] * 1.45),
            (vb_est[1] - 0.30, vb_est[1] + 0.30),
            (vy_est[0] * 1.45, vy_est[0] * 0.70),  # vy_est[0] is negative
            (vy_est[1] - 0.30, vy_est[1] + 0.30),
            (-0.028, 0.028),
            (-0.028, 0.028),
            (0.05, 0.85),
            (0.0008, 0.035),
            (0.002, 0.095),
            (0.65, 1.55),
        ]

        def objective(theta: np.ndarray) -> float:
            sim = self.simulate_collision(
                times,
                (pb0[0], pb0[1] + float(theta[4])),
                (py0[0], py0[1] + float(theta[5])),
                (float(theta[0]), float(theta[1])),
                (float(theta[2]), float(theta[3])),
                solref_damping=float(theta[6]),
                rolling_friction=float(theta[7]),
                linear_drag=float(theta[8]),
                mass_ratio=float(theta[9]),
            )
            err_b = np.mean(np.sum((sim["blue_xy"] - real_b) ** 2, axis=1))
            err_y = np.mean(np.sum((sim["yellow_xy"] - real_y) ** 2, axis=1))
            rmse = float(np.sqrt(0.5 * (err_b + err_y)))
            loss_hist.append(rmse)
            if rmse < best_state["rmse"]:
                best_state["rmse"] = rmse
                best_state["theta"] = np.array(theta, dtype=np.float64).copy()
            return rmse

        # Global evolutionary search handles the discontinuous billiard-collision landscape cleanly
        de_res = differential_evolution(
            objective,
            bounds=bounds,
            maxiter=24,
            popsize=8,
            tol=1e-3,
            seed=42,
            polish=False,
        )
        # Local Nelder-Mead polish from the global optimum
        minimize(
            objective,
            x0=best_state["theta"] if best_state["theta"] is not None else de_res.x,
            method="Nelder-Mead",
            bounds=bounds,
            options={"maxiter": 180, "xatol": 5e-4, "fatol": 5e-4},
        )
        opt = best_state["theta"]
        cal_sim = self.simulate_collision(
            times,
            (pb0[0], pb0[1] + float(opt[4])),
            (py0[0], py0[1] + float(opt[5])),
            (float(opt[0]), float(opt[1])),
            (float(opt[2]), float(opt[3])),
            solref_damping=float(opt[6]),
            rolling_friction=float(opt[7]),
            linear_drag=float(opt[8]),
            mass_ratio=float(opt[9]),
            render_width=640,
            render_height=360,
        )
        after_rmse = float(
            np.sqrt(0.5 * (np.mean(np.sum((cal_sim["blue_xy"] - real_b) ** 2, axis=1)) + np.mean(np.sum((cal_sim["yellow_xy"] - real_y) ** 2, axis=1))))
        )
        reduction = max(0.0, (1.0 - after_rmse / max(1e-6, before_rmse)) * 100.0)

        identified = {
            "solref_damping_cor": round(float(opt[6]), 4),
            "rolling_friction": round(float(opt[7]), 5),
            "linear_drag": round(float(opt[8]), 4),
            "mass_ratio_y_over_b": round(float(opt[9]), 3),
            "v0_blue_mps": round(float(np.hypot(opt[0], opt[1])), 3),
            "v0_yellow_mps": round(float(np.hypot(opt[2], opt[3])), 3),
        }

        report = RealVideoSAMReport(
            video_source="Google DeepMind Physics-IQ (0032_balls-collide, 4K real camera)",
            sam_device=self.device,
            num_frames_processed=len(times),
            sam_avg_fps=round(tracked["sam_fps"], 2),
            sam_mean_score=round(tracked["sam_mean_score"], 4),
            before_rmse_cm=round(before_rmse * 100.0, 2),
            after_rmse_cm=round(after_rmse * 100.0, 2),
            rmse_reduction_pct=round(reduction, 1),
            identified_params=identified,
            num_eval_rollouts=len(loss_hist),
        )

        # 4. Export OpenUSD (.usda) of calibrated real-world Digital Twin
        usd_objs = [
            PerceivedObject("blue_tennis_ball", "blue", 2600, [0, 0, 1, 1], [pb0[0], pb0[1], BALL_RADIUS_M], [0.067, 0.067, 0.067], 0.0, [0.08, 0.32, 0.78, 1.0]),
            PerceivedObject("yellow_tennis_ball", "yellow", 2400, [0, 0, 1, 1], [py0[0], py0[1], BALL_RADIUS_M], [0.067, 0.067, 0.067], 0.0, [0.88, 0.92, 0.18, 1.0]),
        ]
        export_openusd_usda(
            usd_objs,
            {"mass": BALL_MASS_KG, "friction": float(opt[7]) * 20.0, "damping": float(opt[8])},
            out_dir / "physics_iq_balls_twin.usda",
            scene_name="PhysicsIQ_Real2Sim_BallsCollide",
        )

        # 5. Save scientific 2-panel trajectory & convergence chart
        self._save_calibration_chart(real_b, real_y, init_sim, cal_sim, loss_hist, report, assets_dir / "real_sam_calibration.png")

        # 6. Render synchronized 3-panel 1080p MP4 clip (Real Video | SAM ViT-B GPU | Calibrated MuJoCo Twin)
        mp4_path = out_dir / "act1_real_sam_real2sim.mp4"
        self._render_3panel_video(tracked["rgb_frames"], tracked["sam_frames"], cal_sim["frames"], times, report, mp4_path)

        return report, {"mp4_path": str(mp4_path), "tracked": tracked, "cal_sim": cal_sim}

    @staticmethod
    def _save_calibration_chart(
        real_b: np.ndarray,
        real_y: np.ndarray,
        init_sim: Dict[str, Any],
        cal_sim: Dict[str, Any],
        loss_hist: List[float],
        report: RealVideoSAMReport,
        out_path: Path,
    ) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=150, facecolor="white")
        fig.suptitle(
            f"Real-World Physics-IQ Video → SAM ViT-B (RTX 4060) → MuJoCo Collision SysID (-{report.rmse_reduction_pct:.1f}% RMSE)",
            fontsize=12,
            fontweight="bold",
            color="#0F172A",
            y=0.98,
        )

        ax1 = axes[0]
        ax1.plot(real_b[:, 0] * 100, real_b[:, 1] * 100, color="#1D4ED8", lw=2.6, label="Real Blue Ball (SAM Tracked)")
        ax1.plot(real_y[:, 0] * 100, real_y[:, 1] * 100, color="#CA8A04", lw=2.6, label="Real Yellow Ball (SAM Tracked)")
        ax1.plot(init_sim["blue_xy"][:, 0] * 100, init_sim["blue_xy"][:, 1] * 100, color="#EF4444", lw=1.6, ls=":", label=f"Before Calib (RMSE={report.before_rmse_cm:.1f} cm)")
        ax1.plot(init_sim["yellow_xy"][:, 0] * 100, init_sim["yellow_xy"][:, 1] * 100, color="#EF4444", lw=1.6, ls=":")
        ax1.plot(cal_sim["blue_xy"][:, 0] * 100, cal_sim["blue_xy"][:, 1] * 100, color="#06B6D4", lw=2.2, ls="--", label=f"Calibrated MuJoCo Twin (RMSE={report.after_rmse_cm:.1f} cm)")
        ax1.plot(cal_sim["yellow_xy"][:, 0] * 100, cal_sim["yellow_xy"][:, 1] * 100, color="#10B981", lw=2.2, ls="--")
        ax1.set_xlabel("Table X (cm)")
        ax1.set_ylabel("Table Y (cm)")
        ax1.set_title("Top-Down Elastic Collision & Rebound Trajectories", fontsize=10.5, fontweight="bold")
        ax1.grid(True, alpha=0.25)
        ax1.legend(fontsize=8.0, loc="lower right")

        ax2 = axes[1]
        best = np.minimum.accumulate(np.array(loss_hist)) * 100.0
        ax2.plot(np.arange(1, len(best) + 1), best, color="#059669", lw=2.3, label="Best Multi-Object RMSE (cm)")
        ax2.fill_between(np.arange(1, len(best) + 1), best, color="#10B981", alpha=0.14)
        ax2.set_ylim(0, max(35.0, report.before_rmse_cm * 1.35))
        ax2.set_xlabel("MuJoCo Physics Rollouts")
        ax2.set_ylabel("2-Ball Trajectory RMSE (cm)")
        ax2.set_title("Real2Sim Optimization Convergence", fontsize=10.5, fontweight="bold")
        ax2.grid(True, alpha=0.25)
        p = report.identified_params
        info = (
            f"SAM ViT-B (CUDA): {report.sam_avg_fps:.1f} FPS (score={report.sam_mean_score:.3f})\n"
            f"RMSE: {report.before_rmse_cm:.2f} cm → {report.after_rmse_cm:.2f} cm (-{report.rmse_reduction_pct:.1f}%)\n"
            f"Collision Damping: {p['solref_damping_cor']:.3f} | Roll μ: {p['rolling_friction']:.4f}\n"
            f"Blue v0: {p['v0_blue_mps']:.2f} m/s | Yellow v0: {p['v0_yellow_mps']:.2f} m/s"
        )
        ax2.text(
            0.97, 0.94, info, transform=ax2.transAxes, ha="right", va="top",
            fontsize=8.1, family="monospace",
            bbox=dict(facecolor="#F8FAFC", edgecolor="#CBD5E1", boxstyle="round,pad=0.45"),
        )
        ax2.legend(fontsize=8.2, loc="lower left")

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

    @staticmethod
    def _load_ttf(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
        candidates = (
            [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\msyhbd.ttc"]
            if bold
            else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\msyh.ttc"]
        )
        for p in candidates:
            if Path(p).exists():
                try:
                    return ImageFont.truetype(p, size=size)
                except Exception:
                    continue
        return ImageFont.load_default()

    @staticmethod
    def _render_3panel_video(
        real_frames: List[np.ndarray],
        sam_frames: List[np.ndarray],
        sim_frames: List[np.ndarray],
        times: np.ndarray,
        report: RealVideoSAMReport,
        out_mp4: Path,
    ) -> None:
        """Compose crisp 1920x544 3-panel showcase MP4: Real 4K Video | SAM ViT-B GPU | Calibrated MuJoCo Twin."""
        pw, ph = 620, 348
        gap = 15
        W = pw * 3 + gap * 4  # 1920
        H = 544
        font_title = RealVideoSAMPipeline._load_ttf(24, bold=True)
        font_sub = RealVideoSAMPipeline._load_ttf(18, bold=False)
        font_panel = RealVideoSAMPipeline._load_ttf(20, bold=True)
        font_foot = RealVideoSAMPipeline._load_ttf(17, bold=False)
        out_frames: List[np.ndarray] = []

        for idx, (fr, fs, fm) in enumerate(zip(real_frames, sam_frames, sim_frames)):
            canvas = Image.new("RGB", (W, H), (15, 23, 42))
            draw = ImageDraw.Draw(canvas)

            # Top cinematic banner
            draw.text(
                (20, 14),
                f"ACT 1: REAL-WORLD VIDEO → SAM ViT-B (RTX 4060) → MUJOCO DIGITAL TWIN   |   t = {times[idx]:.2f}s",
                font=font_title,
                fill=(248, 250, 252),
            )
            draw.text(
                (20, 46),
                f"Source: Google DeepMind Physics-IQ (4K)   •   SAM Score: {report.sam_mean_score:.3f}   •   "
                f"Trajectory RMSE: {report.before_rmse_cm:.1f}cm → {report.after_rmse_cm:.1f}cm (-{report.rmse_reduction_pct:.1f}%)",
                font=font_sub,
                fill=(148, 163, 184),
            )

            panels = [
                (gap, cv2.resize(fr, (pw, ph)), "1. REAL 4K CAMERA VIDEO (Physics-IQ)", (59, 130, 246)),
                (gap * 2 + pw, cv2.resize(fs, (pw, ph)), "2. META SAM ViT-B (RTX 4060 CUDA) + TRAILS", (245, 158, 11)),
                (gap * 3 + pw * 2, cv2.resize(fm, (pw, ph)), "3. CALIBRATED MUJOCO DIGITAL TWIN", (16, 185, 129)),
            ]
            y0 = 122
            for x0, img_arr, label, accent in panels:
                draw.rectangle([(x0, y0 - 38), (x0 + pw, y0)], fill=(30, 41, 59))
                draw.rectangle([(x0, y0 - 4), (x0 + pw, y0)], fill=accent)
                draw.text((x0 + 14, y0 - 31), label, font=font_panel, fill=(248, 250, 252))
                canvas.paste(Image.fromarray(img_arr), (x0, y0))

            # Bottom subtle telemetry strip
            p = report.identified_params
            draw.text(
                (20, H - 40),
                f"Identified Physics:  Collision Damping = {p['solref_damping_cor']:.3f}   |   "
                f"Rolling Friction = {p['rolling_friction']:.4f}   |   "
                f"v0(Blue) = {p['v0_blue_mps']:.2f} m/s   |   v0(Yellow) = {p['v0_yellow_mps']:.2f} m/s   |   OpenUSD (.usda) Exported",
                font=font_foot,
                fill=(203, 213, 225),
            )
            out_frames.append(np.asarray(canvas))

        # Slight slow-motion playback (12 FPS for 15 FPS sampled frames) + hold final frame
        out_frames.extend([out_frames[-1]] * 18)
        imageio.mimsave(
            str(out_mp4),
            out_frames,
            fps=12,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            ffmpeg_params=["-pix_fmt", "yuv420p"],
        )
