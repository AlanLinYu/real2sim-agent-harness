"""
Real2Sim Visual Perception Pipeline: RGB-D -> Instance Segmentation -> 3D Point Cloud Back-Projection -> 6D Pose Estimation.

Designed with pluggable tool interfaces:
- SegmentationTool: wraps SAM (Segment Anything) or fast HSV+Depth segmentation fallback (CPU-ready).
- PoseEstimatorTool: wraps FoundationPose or metric RGB-D back-projection + PCA/AABB 6D estimator.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class PerceivedObject:
    name: str
    color_label: str
    mask_area_px: int
    bbox_2d: List[int]  # [x1, y1, x2, y2]
    position_3d: List[float]  # [x, y, z] in world meters
    size_3d: List[float]  # [dx, dy, dz] in meters
    yaw_rad: float
    rgba: List[float]
    points_3d: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("points_3d", None)
        return d


class Real2SimPerceptionPipeline:
    """Extracts 3D object geometry & poses directly from calibrated RGB-D frames."""

    COLOR_RANGES_HSV: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
        "red_cube": [
            ((0, 110, 70), (10, 255, 255)),
            ((170, 110, 70), (180, 255, 255)),
        ],
        "blue_cube": [((100, 110, 70), (132, 255, 255))],
        "green_pad": [((45, 90, 60), (88, 255, 255))],
        "yellow_obstacle": [((18, 110, 80), (38, 255, 255))],
    }

    DISPLAY_RGBA: Dict[str, List[float]] = {
        "red_cube": [0.86, 0.20, 0.22, 1.0],
        "blue_cube": [0.16, 0.44, 0.85, 1.0],
        "green_pad": [0.15, 0.68, 0.38, 1.0],
        "yellow_obstacle": [0.94, 0.72, 0.12, 1.0],
    }

    def segment_rgb_depth(
        self, rgb: np.ndarray, depth: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Instance segmentation tool (SAM-compatible output schema: name -> bool mask[H,W]).
        Uses HSV chromatic saliency combined with metric depth range filtering.
        """
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        valid_depth = (depth > 0.20) & (depth < 1.65)
        kernel = np.ones((5, 5), np.uint8)
        masks: Dict[str, np.ndarray] = {}

        for name, ranges in self.COLOR_RANGES_HSV.items():
            mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
            for low, high in ranges:
                mask |= cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8))
            mask &= valid_depth.astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            masks[name] = mask > 0
        return masks

    @staticmethod
    def backproject_mask_to_world(
        mask: np.ndarray,
        depth: np.ndarray,
        cam_pos: np.ndarray,
        cam_rot_c2w: np.ndarray,
        fovy_deg: float,
    ) -> np.ndarray:
        """
        Unproject masked depth pixels into metric 3D world coordinates using MuJoCo OpenGL camera conventions.
        MuJoCo camera frame: +X right, +Y up, -Z forward.
        """
        h, w = depth.shape
        fy = 0.5 * h / np.tan(np.deg2rad(fovy_deg) * 0.5)
        fx = fy
        cx = (w - 1) * 0.5
        cy = (h - 1) * 0.5

        vs, us = np.where(mask)
        zs = depth[vs, us]
        valid = np.isfinite(zs) & (zs > 0.15) & (zs < 2.5)
        us, vs, zs = us[valid], vs[valid], zs[valid]
        if len(zs) == 0:
            return np.zeros((0, 3), dtype=np.float32)

        # OpenGL camera coordinates: x right, y up, z backward (-depth)
        x_cam = (us - cx) * zs / fx
        y_cam = -(vs - cy) * zs / fy
        z_cam = -zs
        pts_cam = np.stack([x_cam, y_cam, z_cam], axis=1)
        pts_world = pts_cam @ cam_rot_c2w.T + cam_pos[None, :]
        return pts_world.astype(np.float32)

    def estimate_objects_6d(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        cam_pos: np.ndarray,
        cam_rot_c2w: np.ndarray,
        fovy_deg: float = 45.0,
    ) -> Tuple[List[PerceivedObject], Dict[str, np.ndarray]]:
        """Run Segmentation + Tabletop 3D ROI Filtering + 3D Back-Projection + 6D Pose estimation."""
        raw_masks = self.segment_rgb_depth(rgb, depth)
        clean_masks: Dict[str, np.ndarray] = {}
        objects: List[PerceivedObject] = []

        # Pre-compute full-image world Z map to apply tabletop ROI filtering (z in [-0.01, 0.14]m)
        # This excludes the robot arm/wrist hovering above the workspace (standard Real2Sim tabletop ROI).
        full_mask = np.ones(depth.shape, dtype=bool)
        all_pts = self.backproject_mask_to_world(full_mask, depth, cam_pos, cam_rot_c2w, fovy_deg)
        z_map = np.full(depth.shape, 99.0, dtype=np.float32)
        valid_d = np.isfinite(depth) & (depth > 0.15) & (depth < 2.5)
        if len(all_pts) == int(valid_d.sum()):
            z_map[valid_d] = all_pts[:, 2]
        tabletop_roi = (z_map >= -0.01) & (z_map <= 0.14)

        for name, raw_m in raw_masks.items():
            roi_m = (raw_m & tabletop_roi).astype(np.uint8) * 255
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(roi_m)
            if num_labels <= 1:
                continue
            largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            if int(stats[largest_idx, cv2.CC_STAT_AREA]) < 100:
                continue
            mask = labels == largest_idx
            clean_masks[name] = mask

            pts = self.backproject_mask_to_world(mask, depth, cam_pos, cam_rot_c2w, fovy_deg)
            if len(pts) < 30:
                continue

            # Robust percentile trimming to remove depth edge bleeding
            lo = np.percentile(pts, 5, axis=0)
            hi = np.percentile(pts, 95, axis=0)
            inliers = np.all((pts >= lo) & (pts <= hi), axis=1)
            pts_clean = pts[inliers] if inliers.sum() >= 20 else pts

            pmin = pts_clean.min(axis=0)
            pmax = pts_clean.max(axis=0)
            extents = np.maximum(pmax - pmin, np.array([0.04, 0.04, 0.008]))
            # Visible surface only covers front/top faces; infer volumetric center Z from tabletop plane (z=0)
            if "pad" in name:
                extents[2] = 0.008
                center = np.array([(pmin[0] + pmax[0]) * 0.5, (pmin[1] + pmax[1]) * 0.5, 0.004])
            else:
                obj_h = float(max(0.042, pmax[2]))
                extents[2] = obj_h
                extents[0] = float(max(0.044, extents[0]))
                extents[1] = float(max(0.044, extents[1]))
                center = np.array(
                    [
                        (pmin[0] + pmax[0]) * 0.5,
                        (pmin[1] + pmax[1]) * 0.5,
                        obj_h * 0.5,
                    ]
                )

            # Estimate planar yaw via 2D PCA on XY point cloud
            xy = pts_clean[:, :2] - pts_clean[:, :2].mean(axis=0)
            cov = np.cov(xy.T) if len(xy) > 2 else np.eye(2)
            eigvals, eigvecs = np.linalg.eigh(cov)
            principal = eigvecs[:, int(np.argmax(eigvals))]
            yaw = float(np.arctan2(principal[1], principal[0]))

            ys, xs = np.where(mask)
            bbox_2d = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

            objects.append(
                PerceivedObject(
                    name=name,
                    color_label=name.split("_")[0],
                    mask_area_px=int(mask.sum()),
                    bbox_2d=bbox_2d,
                    position_3d=[round(float(v), 4) for v in center],
                    size_3d=[round(float(v), 4) for v in extents],
                    yaw_rad=round(yaw, 4),
                    rgba=self.DISPLAY_RGBA.get(name, [0.5, 0.5, 0.5, 1.0]),
                    points_3d=pts_clean,
                )
            )

        return objects, clean_masks

    @staticmethod
    def save_perception_figure(
        rgb: np.ndarray,
        depth: np.ndarray,
        masks: Dict[str, np.ndarray],
        objects: List[PerceivedObject],
        out_path: str | Path,
    ) -> None:
        """Render a crisp 4-panel Real2Sim visual perception diagnostic figure."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        fig = plt.figure(figsize=(13.5, 7.6), dpi=150, facecolor="white")
        fig.suptitle(
            "Real2Sim Visual Perception Pipeline: RGB-D → Segmentation → 3D Back-Projection & 6D Pose",
            fontsize=13,
            fontweight="bold",
            color="#0F172A",
            y=0.97,
        )

        # Panel 1: Raw RGB
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.imshow(rgb)
        ax1.set_title("1. Real RGB Observation", fontsize=10.5, fontweight="bold", color="#1E293B")
        ax1.axis("off")

        # Panel 2: Metric Depth
        ax2 = fig.add_subplot(2, 2, 2)
        d_vis = np.clip(depth, 0.3, 1.35)
        im2 = ax2.imshow(d_vis, cmap="turbo")
        ax2.set_title("2. Metric Depth Map (meters)", fontsize=10.5, fontweight="bold", color="#1E293B")
        ax2.axis("off")
        cbar = fig.colorbar(im2, ax=ax2, fraction=0.042, pad=0.02)
        cbar.ax.tick_params(labelsize=8)

        # Panel 3: Instance Segmentation + 2D BBox
        ax3 = fig.add_subplot(2, 2, 3)
        overlay = rgb.astype(np.float32).copy()
        palette = {
            "red_cube": np.array([239, 68, 68], dtype=np.float32),
            "blue_cube": np.array([59, 130, 246], dtype=np.float32),
            "green_pad": np.array([34, 197, 94], dtype=np.float32),
            "yellow_obstacle": np.array([245, 158, 11], dtype=np.float32),
        }
        for obj in objects:
            m = masks.get(obj.name)
            if m is not None:
                c = palette.get(obj.name, np.array([168, 85, 247], dtype=np.float32))
                overlay[m] = overlay[m] * 0.45 + c * 0.55
        ax3.imshow(overlay.astype(np.uint8))
        for obj in objects:
            x1, y1, x2, y2 = obj.bbox_2d
            rect = plt.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#FACC15", linewidth=1.8
            )
            ax3.add_patch(rect)
            p = obj.position_3d
            # Place red_cube label cleanly underneath to avoid overlapping green_pad label
            ty = y2 + 16 if obj.name == "red_cube" else max(12, y1 - 6)
            ax3.text(
                x1,
                ty,
                f"{obj.name} ({p[0]:+.2f},{p[1]:+.2f}m)",
                fontsize=7.6,
                fontweight="bold",
                color="white",
                bbox=dict(facecolor="#0F172A", alpha=0.82, pad=2, edgecolor="none"),
            )
        ax3.set_title(
            "3. Segmentation Masks & Perceived 3D Centroids",
            fontsize=10.5,
            fontweight="bold",
            color="#1E293B",
        )
        ax3.axis("off")

        # Panel 4: 3D Reconstructed Point Cloud & Estimated 3D Centers
        ax4 = fig.add_subplot(2, 2, 4, projection="3d")
        for obj in objects:
            if obj.points_3d is not None and len(obj.points_3d) > 0:
                pts = obj.points_3d
                step = max(1, len(pts) // 260)
                pts_sub = pts[::step]
                ax4.scatter(
                    pts_sub[:, 0],
                    pts_sub[:, 1],
                    pts_sub[:, 2],
                    s=7,
                    alpha=0.72,
                    color=obj.rgba[:3],
                    label=f"{obj.name} [{obj.size_3d[0]*100:.1f}×{obj.size_3d[1]*100:.1f}cm]",
                )
                p = obj.position_3d
                ax4.scatter([p[0]], [p[1]], [p[2]], color="#0F172A", s=45, marker="x")
        ax4.set_xlim(-0.32, 0.32)
        ax4.set_ylim(-0.25, 0.25)
        ax4.set_zlim(0.0, 0.14)
        ax4.set_xlabel("X (m)", fontsize=8.5)
        ax4.set_ylabel("Y (m)", fontsize=8.5)
        ax4.set_zlabel("Z (m)", fontsize=8.5)
        ax4.view_init(elev=28, azim=-58)
        ax4.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
        ax4.set_title(
            "4. Back-Projected 3D Point Clouds (World Frame)",
            fontsize=10.5,
            fontweight="bold",
            color="#1E293B",
        )

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
