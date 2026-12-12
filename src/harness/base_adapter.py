"""Abstract robot/simulator adapter interface enabling zero-change cross-platform execution."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .types import ObjectState, TaskSpec


class BaseSimAdapter(ABC):
    """
    Uniform control & perception primitives exposed to Agent-generated Python policies.

    Replacing only this thin adapter script allows the entire Agent Harness,
    Safety Sandbox, Creation-Audit Loop, and Skill Library to run across
    MuJoCo, PyBullet, Isaac Sim, or a real robot SDK with zero changes to the agent core.
    """

    adapter_name: str = "base"

    @abstractmethod
    def reset(self, scene_preset: str = "pick_and_place", seed: int = 0) -> None:
        """Reset simulation state, robot pose, and scene objects."""

    @abstractmethod
    def get_rgb_depth(
        self, width: int = 480, height: int = 360
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (rgb_uint8[H,W,3], depth_float32[H,W] in meters) from the primary camera."""

    @abstractmethod
    def get_scene_objects(self) -> Dict[str, ObjectState]:
        """Return dictionary mapping object names to their current 6D states."""

    @abstractmethod
    def get_ee_pose(self) -> Tuple[List[float], List[float]]:
        """Return end-effector (position[x,y,z], quaternion[w,x,y,z])."""

    @abstractmethod
    def move_to_pose(
        self,
        position: List[float],
        quat: Optional[List[float]] = None,
        speed: float = 0.5,
    ) -> bool:
        """Move end-effector smoothly to target position (and optional orientation)."""

    @abstractmethod
    def open_gripper(self) -> bool:
        """Open gripper fingers and release held object if any."""

    @abstractmethod
    def close_gripper(self, force: float = 35.0) -> bool:
        """Close gripper fingers; returns True if an object is securely grasped."""

    @abstractmethod
    def check_task_success(self, task: TaskSpec) -> Tuple[bool, str]:
        """Evaluate task completion condition and return (success, diagnostic_message)."""

    @abstractmethod
    def get_physics_audit_metrics(self) -> Dict[str, Any]:
        """
        Return physical health telemetry used by the Creation-Audit Loop:
        max_penetration_m, max_velocity_mps, out_of_table_objects, num_contacts, etc.
        """

    def get_recorded_frames(self) -> List[np.ndarray]:
        """Return list of RGB frames captured during the current episode."""
        return []

    def clear_recorded_frames(self) -> None:
        """Clear frame buffer before starting a new episode."""

    def close(self) -> None:
        """Release renderer / simulator resources."""
