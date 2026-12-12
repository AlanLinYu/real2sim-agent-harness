"""
Lightweight Kinematic Adapter (`BaseSimAdapter` #2).

Proves cross-simulator portability: the exact same Agent Harness, Safety Sandbox,
and Skill Library run identically on this adapter with zero changes to agent code.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ..harness.base_adapter import BaseSimAdapter
from ..harness.types import ObjectState, TaskSpec


class KinematicMockAdapter(BaseSimAdapter):
    """Fast pure-NumPy tabletop kinematics adapter for CI, unit tests, and cross-adapter eval."""

    adapter_name = "kinematic_mock"

    def __init__(self) -> None:
        self._ee_pos = np.array([0.0, 0.0, 0.26], dtype=float)
        self._held: Optional[str] = None
        self._objects: Dict[str, ObjectState] = {}
        self.reset("pick_and_place", seed=0)

    def reset(self, scene_preset: str = "pick_and_place", seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        jx = float(rng.uniform(-0.02, 0.02))
        jy = float(rng.uniform(-0.02, 0.02))
        self._ee_pos = np.array([0.0, 0.0, 0.26], dtype=float)
        self._held = None

        if scene_preset == "pick_and_place":
            self._objects = {
                "red_cube": ObjectState("red_cube", [-0.14 + jx, -0.04 + jy, 0.026], [1, 0, 0, 0], [0.052, 0.052, 0.052], "red", True),
                "blue_cube": ObjectState("blue_cube", [0.02, 0.11, 0.026], [1, 0, 0, 0], [0.052, 0.052, 0.052], "blue", True),
                "green_pad": ObjectState("green_pad", [0.16, -0.03, 0.004], [1, 0, 0, 0], [0.13, 0.13, 0.008], "green", False),
            }
        elif scene_preset == "stack_blocks":
            self._objects = {
                "red_cube": ObjectState("red_cube", [0.12 + jx * 0.5, jy * 0.5, 0.026], [1, 0, 0, 0], [0.052, 0.052, 0.052], "red", True),
                "blue_cube": ObjectState("blue_cube", [-0.13 + jx, 0.02 + jy, 0.026], [1, 0, 0, 0], [0.050, 0.050, 0.050], "blue", True),
                "green_pad": ObjectState("green_pad", [0.0, 0.16, 0.004], [1, 0, 0, 0], [0.12, 0.12, 0.008], "green", False),
            }
        else:
            self._objects = {
                "red_cube": ObjectState("red_cube", [-0.16 + jx, -0.05 + jy, 0.026], [1, 0, 0, 0], [0.052, 0.052, 0.052], "red", True),
                "yellow_obstacle": ObjectState("yellow_obstacle", [0.0, -0.04, 0.032], [1, 0, 0, 0], [0.064, 0.090, 0.064], "yellow", True),
                "green_pad": ObjectState("green_pad", [0.17, -0.04, 0.004], [1, 0, 0, 0], [0.13, 0.13, 0.008], "green", False),
            }

    def get_rgb_depth(self, width: int = 480, height: int = 360) -> Tuple[np.ndarray, np.ndarray]:
        rgb = np.full((height, width, 3), 235, dtype=np.uint8)
        depth = np.full((height, width), 0.75, dtype=np.float32)
        return rgb, depth

    def get_scene_objects(self) -> Dict[str, ObjectState]:
        return {
            k: ObjectState(
                v.name, list(v.position), list(v.quaternion), list(v.size), v.color, v.movable
            )
            for k, v in self._objects.items()
        }

    def get_ee_pose(self) -> Tuple[List[float], List[float]]:
        return self._ee_pos.tolist(), [1.0, 0.0, 0.0, 0.0]

    def move_to_pose(
        self, position: List[float], quat: Optional[List[float]] = None, speed: float = 0.5
    ) -> bool:
        self._ee_pos = np.array(position, dtype=float)
        if self._held is not None:
            obj = self._objects[self._held]
            obj.position = [float(self._ee_pos[0]), float(self._ee_pos[1]), max(obj.size[2] * 0.5, float(self._ee_pos[2]))]
        return True

    def open_gripper(self) -> bool:
        if self._held is not None:
            obj = self._objects[self._held]
            # Snap onto supporting surface (another cube or table)
            support_z = obj.size[2] * 0.5
            for other_name, other in self._objects.items():
                if other_name == self._held:
                    continue
                xy = np.linalg.norm(np.array(obj.position[:2]) - np.array(other.position[:2]))
                if xy < 0.045:
                    support_z = max(support_z, other.position[2] + other.size[2] * 0.5 + obj.size[2] * 0.5)
            obj.position[2] = round(float(support_z), 4)
            self._held = None
        return True

    def close_gripper(self, force: float = 35.0) -> bool:
        best_name, best_dist = None, 0.055
        for name, obj in self._objects.items():
            if not obj.movable:
                continue
            d = float(np.linalg.norm(np.array(obj.position) - self._ee_pos))
            if d < best_dist:
                best_dist = d
                best_name = name
        self._held = best_name
        return best_name is not None

    def check_task_success(self, task: TaskSpec) -> Tuple[bool, str]:
        tgt = np.array(self._objects[task.target_object].position)
        goal = np.array(self._objects[task.goal_region].position)
        xy_dist = float(np.linalg.norm(tgt[:2] - goal[:2]))
        if task.scene_preset == "stack_blocks":
            dz = float(tgt[2] - goal[2])
            ok = bool(xy_dist <= task.success_threshold_m and 0.038 <= dz <= 0.068)
            return ok, f"xy_dist={xy_dist*100:.1f}cm, dz={dz*100:.1f}cm"
        if task.scene_preset == "obstacle_clear":
            obs = np.array(self._objects["yellow_obstacle"].position)
            obs_cleared = bool(float(np.linalg.norm(obs[:2] - np.array([0.0, -0.04]))) > 0.12)
            ok = bool(obs_cleared and xy_dist <= task.success_threshold_m)
            return ok, f"obstacle_cleared={obs_cleared}, xy_err={xy_dist*100:.1f}cm"
        ok = bool(xy_dist <= task.success_threshold_m)
        return ok, f"xy_err={xy_dist*100:.1f}cm"

    def get_physics_audit_metrics(self) -> Dict[str, Any]:
        return {
            "num_contacts": 0,
            "max_penetration_m": 0.0,
            "max_object_speed_mps": 0.0,
            "out_of_table_objects": [],
        }
