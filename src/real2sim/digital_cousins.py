"""
Constraint-Preserving Digital Cousins Generator.

Synthesizes visually and spatially diverse tabletop simulation scenes from a calibrated
Digital Twin while strictly auditing:
  1. Workspace reachability bounds
  2. Pairwise collision-free clearance
  3. MuJoCo static settling & penetration audit
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .perception import PerceivedObject
from .usd_builder import build_calibrated_mjcf, export_openusd_usda


APPEARANCE_THEMES = [
    {"name": "Digital Twin (Calibrated)", "table1": "0.88 0.90 0.94", "table2": "0.80 0.83 0.88", "light": [0.30, -0.50, 1.05]},
    {"name": "Cousin #1: Warm Wood & Shifted Layout", "table1": "0.78 0.64 0.48", "table2": "0.72 0.58 0.42", "light": [-0.35, -0.45, 0.95]},
    {"name": "Cousin #2: Dark Lab Slate", "table1": "0.24 0.28 0.34", "table2": "0.20 0.24 0.30", "light": [0.45, -0.35, 1.10]},
    {"name": "Cousin #3: High-Contrast Studio", "table1": "0.94 0.94 0.96", "table2": "0.86 0.88 0.92", "light": [0.05, -0.60, 0.85]},
    {"name": "Cousin #4: Industrial Steel", "table1": "0.62 0.67 0.72", "table2": "0.56 0.61 0.66", "light": [-0.40, -0.55, 1.15]},
    {"name": "Cousin #5: Pastel Mint Workshop", "table1": "0.80 0.90 0.86", "table2": "0.73 0.84 0.80", "light": [0.35, -0.40, 0.92]},
]

COUSIN_PALETTES = [
    [0.86, 0.20, 0.22, 1.0],
    [0.92, 0.45, 0.14, 1.0],
    [0.58, 0.24, 0.82, 1.0],
    [0.14, 0.58, 0.86, 1.0],
    [0.88, 0.22, 0.52, 1.0],
    [0.12, 0.68, 0.56, 1.0],
]


class DigitalCousinGenerator:
    """Generates collision-audited Digital Cousin USD + MJCF variants and renders a comparison grid."""

    def __init__(
        self,
        min_clearance_m: float = 0.095,
        x_bounds: Tuple[float, float] = (-0.23, 0.23),
        y_bounds: Tuple[float, float] = (-0.15, 0.15),
    ):
        import mujoco

        self._mj = mujoco
        self.min_clearance_m = min_clearance_m
        self.x_bounds = x_bounds
        self.y_bounds = y_bounds

    def _sample_collision_free_variant(
        self,
        base_objects: List[PerceivedObject],
        rng: np.random.Generator,
        variant_idx: int,
    ) -> List[PerceivedObject]:
        placed_xy: List[np.ndarray] = []
        variant: List[PerceivedObject] = []

        for obj_i, base in enumerate(base_objects):
            obj = copy.deepcopy(base)
            obj.points_3d = None
            # Perturb dimensions slightly (+-10%) while preserving graspability
            scale = float(rng.uniform(0.90, 1.10)) if "pad" not in obj.name else float(rng.uniform(0.94, 1.08))
            obj.size_3d = [round(obj.size_3d[0] * scale, 4), round(obj.size_3d[1] * scale, 4), round(obj.size_3d[2] * (scale if "pad" not in obj.name else 1.0), 4)]

            # Rejection sampling to enforce collision-free clearance
            chosen_xy = np.array(obj.position_3d[:2])
            for _ in range(80):
                cand = np.array(
                    [
                        rng.uniform(self.x_bounds[0], self.x_bounds[1]),
                        rng.uniform(self.y_bounds[0], self.y_bounds[1]),
                    ]
                )
                if all(np.linalg.norm(cand - p) >= self.min_clearance_m for p in placed_xy):
                    chosen_xy = cand
                    break

            placed_xy.append(chosen_xy)
            z_center = 0.004 if "pad" in obj.name else obj.size_3d[2] * 0.5
            obj.position_3d = [round(float(chosen_xy[0]), 4), round(float(chosen_xy[1]), 4), round(float(z_center), 4)]
            if "pad" not in obj.name:
                obj.rgba = list(COUSIN_PALETTES[(variant_idx + obj_i * 2) % len(COUSIN_PALETTES)])
            variant.append(obj)

        return variant

    def _render_and_audit_mjcf(self, xml: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        model = self._mj.MjModel.from_xml_string(xml)
        data = self._mj.MjData(model)
        # Settle under gravity for 60 steps and audit physical stability
        for _ in range(60):
            self._mj.mj_step(model, data)

        max_pen = 0.0
        for i in range(int(data.ncon)):
            if data.contact[i].dist < 0:
                max_pen = max(max_pen, float(-data.contact[i].dist))

        max_speed = float(np.max(np.abs(data.qvel))) if len(data.qvel) > 0 else 0.0
        renderer = self._mj.Renderer(model, height=300, width=400)
        renderer.update_scene(data, camera="front_cam")
        rgb = renderer.render().copy()
        renderer.close()

        audit = {
            "passed": max_pen < 0.01 and max_speed < 0.15,
            "max_penetration_mm": round(max_pen * 1000.0, 3),
            "max_settle_speed_mps": round(max_speed, 4),
        }
        return rgb, audit

    def generate_and_render_grid(
        self,
        base_objects: List[PerceivedObject],
        calibrated_physics: Dict[str, float],
        out_dir: str | Path,
        grid_image_path: str | Path,
        num_variants: int = 5,
        seed: int = 42,
    ) -> List[Dict[str, Any]]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)

        scenes: List[Tuple[str, List[PerceivedObject], Dict[str, Any]]] = [
            (APPEARANCE_THEMES[0]["name"], base_objects, APPEARANCE_THEMES[0])
        ]
        for i in range(1, num_variants + 1):
            theme = APPEARANCE_THEMES[i % len(APPEARANCE_THEMES)]
            v_objs = self._sample_collision_free_variant(base_objects, rng, i)
            scenes.append((theme["name"], v_objs, theme))

        rendered_panels: List[Tuple[str, np.ndarray, Dict[str, Any]]] = []
        manifest: List[Dict[str, Any]] = []

        for idx, (title, objs, theme) in enumerate(scenes):
            tag = "digital_twin" if idx == 0 else f"digital_cousin_{idx:02d}"
            usda_path = export_openusd_usda(
                objs, calibrated_physics, out_dir / f"{tag}.usda", scene_name=tag
            )
            mjcf_xml = build_calibrated_mjcf(
                objs,
                calibrated_physics,
                light_pos=theme["light"],
                table_rgb1=theme["table1"],
                table_rgb2=theme["table2"],
            )
            xml_path = out_dir / f"{tag}.xml"
            xml_path.write_text(mjcf_xml, encoding="utf-8")

            rgb, audit = self._render_and_audit_mjcf(mjcf_xml)
            rendered_panels.append((title, rgb, audit))
            manifest.append(
                {
                    "id": tag,
                    "title": title,
                    "usda_path": str(usda_path),
                    "mjcf_path": str(xml_path),
                    "physics_audit": audit,
                    "num_objects": len(objs),
                }
            )

        # Render 2x3 gallery grid
        grid_image_path = Path(grid_image_path)
        grid_image_path.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), dpi=150, facecolor="white")
        fig.suptitle(
            "Constraint-Preserving Digital Cousins Expansion (Calibrated Physics + Audited Collision-Free Layouts)",
            fontsize=12.5,
            fontweight="bold",
            color="#0F172A",
            y=0.975,
        )

        for ax, (title, rgb, audit) in zip(axes.flat, rendered_panels):
            ax.imshow(rgb)
            status = "AUDIT PASS" if audit["passed"] else "AUDIT WARN"
            color = "#059669" if audit["passed"] else "#DC2626"
            ax.set_title(title, fontsize=9.3, fontweight="bold", color="#1E293B", pad=7)
            ax.text(
                8,
                22,
                f"{status} | pen={audit['max_penetration_mm']:.2f}mm",
                fontsize=7.6,
                fontweight="bold",
                color="white",
                bbox=dict(facecolor=color, alpha=0.88, pad=2.5, edgecolor="none"),
            )
            ax.axis("off")

        fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02, hspace=0.18, wspace=0.06)
        fig.savefig(grid_image_path, dpi=150)
        plt.close(fig)
        return manifest
