"""
Template Adapter for Real Robot Hardware (Franka / UR / xArm / ROS 2).

Drop in your robot SDK or ROS 2 MoveIt2 client here without modifying
`RobotAgentHarness`, `SafetySandbox`, or `SkillLibrary`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ..harness.base_adapter import BaseSimAdapter
from ..harness.types import ObjectState, TaskSpec


class RealRobotAdapterTemplate(BaseSimAdapter):
    """Reference blueprint showing minimal hardware bindings required to transfer from sim to real."""

    adapter_name = "real_robot_template"

    def __init__(self, robot_ip: str = "192.168.1.100", camera_serial: str = "realsense_0"):
        self.robot_ip = robot_ip
        self.camera_serial = camera_serial
        self._e_stop_triggered = False

    def trigger_estop(self) -> None:
        self._e_stop_triggered = True

    def _guard_estop(self) -> None:
        if self._e_stop_triggered:
            raise RuntimeError("Hardware E-Stop is active! Reset robot controller before continuing.")

    def reset(self, scene_preset: str = "pick_and_place", seed: int = 0) -> None:
        self._guard_estop()
        raise NotImplementedError("Bind your robot home-pose controller here (e.g., MoveIt2 / Franka Desk).")

    def get_rgb_depth(self, width: int = 640, height: int = 480) -> Tuple[np.ndarray, np.ndarray]:
        self._guard_estop()
        raise NotImplementedError("Bind Intel RealSense / Azure Kinect RGB-D frame capture here.")

    def get_scene_objects(self) -> Dict[str, ObjectState]:
        self._guard_estop()
        raise NotImplementedError("Run SAM + FoundationPose over live RGB-D to populate ObjectState dict.")

    def get_ee_pose(self) -> Tuple[List[float], List[float]]:
        self._guard_estop()
        raise NotImplementedError("Read forward kinematics TCP pose from robot state topic.")

    def move_to_pose(self, position: List[float], quat: Optional[List[float]] = None, speed: float = 0.25) -> bool:
        self._guard_estop()
        raise NotImplementedError("Send Cartesian impedance / MoveL command to real arm.")

    def open_gripper(self) -> bool:
        self._guard_estop()
        raise NotImplementedError("Command parallel gripper open.")

    def close_gripper(self, force: float = 20.0) -> bool:
        self._guard_estop()
        raise NotImplementedError("Command force-controlled grasp and check finger width feedback.")

    def check_task_success(self, task: TaskSpec) -> Tuple[bool, str]:
        raise NotImplementedError("Evaluate via VLM visual judge or tracked object pose.")

    def get_physics_audit_metrics(self) -> Dict[str, Any]:
        return {"e_stop": self._e_stop_triggered, "max_penetration_m": 0.0, "max_object_speed_mps": 0.0, "out_of_table_objects": []}
