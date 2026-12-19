"""Astra-to-Blender Indoor Scene Real2Sim & Visual Self-Critique Harness."""

from .blender_runner import (
    BlenderRunResult,
    audit_blender_code,
    find_blender_executable,
    render_indoor_cousins,
    render_orbit_frames,
    run_blender_scene_script,
)
from .astra_indoor_pipeline import AstraBlenderIndoorPipeline
from .autonomous_real2sim import run_autonomous_indoor_real2sim
from .blender_mcp_bridge import BlenderMCPClient, BlenderMCPSession
from .blender_to_mujoco import (
    BlenderRoomFrankaAdapter,
    audit_mujoco_static_settling,
    export_blender_scene_for_mujoco,
)
from .cycles_robot_renderer import record_mujoco_physics_trajectory, render_cycles_robot_replay
from .rgbd_geometry_prior import annotate_occlusion_and_grounding_priors, extract_rgbd_geometry_prior
from .rgbd_mcp_agent import HarnessConfig, evaluate_exit_gates, run_rgbd_mcp_real2sim

__all__ = [
    "AstraBlenderIndoorPipeline",
    "BlenderMCPClient",
    "BlenderMCPSession",
    "BlenderRoomFrankaAdapter",
    "BlenderRunResult",
    "HarnessConfig",
    "annotate_occlusion_and_grounding_priors",
    "audit_blender_code",
    "audit_mujoco_static_settling",
    "evaluate_exit_gates",
    "export_blender_scene_for_mujoco",
    "extract_rgbd_geometry_prior",
    "find_blender_executable",
    "record_mujoco_physics_trajectory",
    "render_cycles_robot_replay",
    "render_indoor_cousins",
    "render_orbit_frames",
    "run_autonomous_indoor_real2sim",
    "run_blender_scene_script",
    "run_rgbd_mcp_real2sim",
]
