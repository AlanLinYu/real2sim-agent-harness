"""
MuJoCo Rigid-Body Tabletop Manipulation Adapter (`BaseSimAdapter` implementation).

Features:
- Studio-lit MuJoCo MJCF tabletop scene with articulated parallel-jaw gantry arm.
- Real RGB + metric Depth rendering via `mujoco.Renderer`.
- Real contact/penetration/velocity telemetry for Gym-Anything style physics auditing.
- Three built-in zero-shot manipulation tasks:
    1. pick_and_place: relocate red_cube onto green_pad
    2. stack_blocks: stack blue_cube cleanly atop red_cube
    3. obstacle_clear: move yellow_obstacle aside, then place red_cube onto green_pad
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ..harness.base_adapter import BaseSimAdapter
from ..harness.types import ObjectState, TaskSpec


BUILTIN_TASKS: Dict[str, TaskSpec] = {
    "pick_and_place": TaskSpec(
        task_id="task_pick_place_01",
        instruction="Pick up the red_cube and place it neatly on the green_pad.",
        scene_preset="pick_and_place",
        target_object="red_cube",
        goal_region="green_pad",
        success_threshold_m=0.06,
    ),
    "stack_blocks": TaskSpec(
        task_id="task_stack_02",
        instruction="Pick up the blue_cube and stack it stably on top of the red_cube.",
        scene_preset="stack_blocks",
        target_object="blue_cube",
        goal_region="red_cube",
        success_threshold_m=0.055,
    ),
    "obstacle_clear": TaskSpec(
        task_id="task_obstacle_03",
        instruction="First clear the yellow_obstacle away from the workspace corridor, then move red_cube onto green_pad.",
        scene_preset="obstacle_clear",
        target_object="red_cube",
        goal_region="green_pad",
        success_threshold_m=0.06,
    ),
}


def _build_tabletop_mjcf(scene_preset: str, rng: np.random.Generator) -> Tuple[str, Dict[str, Dict[str, Any]]]:
    """Generate a clean, well-lit MJCF XML string with deterministic slight pose jitter."""
    jx = float(rng.uniform(-0.02, 0.02))
    jy = float(rng.uniform(-0.02, 0.02))

    # Define scene objects (name -> position, half-size, rgba, movable)
    objects: Dict[str, Dict[str, Any]] = {}
    if scene_preset == "pick_and_place":
        objects = {
            "red_cube": {
                "pos": [-0.14 + jx, -0.04 + jy, 0.026],
                "half": [0.026, 0.026, 0.026],
                "rgba": "0.86 0.20 0.22 1",
                "color": "red",
                "movable": True,
            },
            "blue_cube": {
                "pos": [0.02 + jx * 0.5, 0.11, 0.026],
                "half": [0.026, 0.026, 0.026],
                "rgba": "0.16 0.44 0.85 1",
                "color": "blue",
                "movable": True,
            },
            "green_pad": {
                "pos": [0.16, -0.03, 0.004],
                "half": [0.065, 0.065, 0.004],
                "rgba": "0.15 0.68 0.38 1",
                "color": "green",
                "movable": False,
            },
        }
    elif scene_preset == "stack_blocks":
        objects = {
            "red_cube": {
                "pos": [0.12 + jx * 0.5, 0.0 + jy * 0.5, 0.026],
                "half": [0.026, 0.026, 0.026],
                "rgba": "0.86 0.20 0.22 1",
                "color": "red",
                "movable": True,
            },
            "blue_cube": {
                "pos": [-0.13 + jx, 0.02 + jy, 0.026],
                "half": [0.025, 0.025, 0.025],
                "rgba": "0.16 0.44 0.85 1",
                "color": "blue",
                "movable": True,
            },
            "green_pad": {
                "pos": [0.0, 0.16, 0.004],
                "half": [0.06, 0.06, 0.004],
                "rgba": "0.15 0.68 0.38 1",
                "color": "green",
                "movable": False,
            },
        }
    else:  # obstacle_clear
        objects = {
            "red_cube": {
                "pos": [-0.16 + jx, -0.05 + jy, 0.026],
                "half": [0.026, 0.026, 0.026],
                "rgba": "0.86 0.20 0.22 1",
                "color": "red",
                "movable": True,
            },
            "yellow_obstacle": {
                "pos": [0.0, -0.04, 0.032],
                "half": [0.032, 0.045, 0.032],
                "rgba": "0.94 0.72 0.12 1",
                "color": "yellow",
                "movable": True,
            },
            "green_pad": {
                "pos": [0.17, -0.04, 0.004],
                "half": [0.065, 0.065, 0.004],
                "rgba": "0.15 0.68 0.38 1",
                "color": "green",
                "movable": False,
            },
        }

    obj_xml_parts: List[str] = []
    for name, spec in objects.items():
        px, py, pz = spec["pos"]
        hx, hy, hz = spec["half"]
        if spec["movable"]:
            obj_xml_parts.append(
                f"""
    <body name="{name}" pos="{px:.4f} {py:.4f} {pz:.4f}">
      <freejoint name="{name}_jnt"/>
      <geom name="{name}_geom" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}"
            rgba="{spec['rgba']}" mass="0.30" friction="0.85 0.02 0.005"
            solref="0.008 1" solimp="0.95 0.99 0.001"/>
    </body>"""
            )
        else:
            obj_xml_parts.append(
                f"""
    <body name="{name}" pos="{px:.4f} {py:.4f} {pz:.4f}">
      <geom name="{name}_geom" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}"
            rgba="{spec['rgba']}" contype="1" conaffinity="1"/>
    </body>"""
            )

    xml = f"""
<mujoco model="real2sim_tabletop_{scene_preset}">
  <compiler angle="radian" inertiafromgeom="true"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient="0.35 0.35 0.38" diffuse="0.55 0.55 0.55" specular="0.2 0.2 0.2"/>
    <rgba haze="0.92 0.94 0.98 1"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.93 0.95 0.98" rgb2="0.80 0.84 0.91" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.88 0.90 0.94" rgb2="0.81 0.84 0.89" width="512" height="512"/>
    <material name="table_mat" texture="grid" texrepeat="6 6" reflectance="0.08" specular="0.15"/>
    <material name="arm_dark" rgba="0.16 0.20 0.27 1" specular="0.5" shininess="0.6"/>
    <material name="arm_accent" rgba="0.28 0.34 0.44 1" specular="0.6" shininess="0.7"/>
    <material name="finger_mat" rgba="0.30 0.35 0.42 1" specular="0.4"/>
  </asset>

  <worldbody>
    <light pos="0.3 -0.5 1.1" dir="-0.25 0.45 -1" diffuse="0.85 0.85 0.85" specular="0.3 0.3 0.3" castshadow="true"/>
    <light pos="-0.5 0.4 0.9" dir="0.4 -0.3 -1" diffuse="0.35 0.38 0.45" castshadow="false"/>

    <!-- Main Camera (3/4 lab tabletop view) -->
    <camera name="front_cam" pos="0.0 -0.72 0.52" xyaxes="1 0 0 0 0.56 0.83" fovy="45"/>

    <!-- Workspace Tabletop -->
    <geom name="table" type="box" pos="0 0 -0.025" size="0.42 0.34 0.025" material="table_mat" friction="0.8 0.02 0.005"/>
    <geom name="table_border_back" type="box" pos="0 0.34 0.005" size="0.42 0.008 0.03" rgba="0.20 0.25 0.33 1"/>

    <!-- Articulated 3-Axis Gantry Manipulator + Parallel Jaw Gripper -->
    <body name="gantry_base" pos="0 0 0.46">
      <geom type="cylinder" fromto="-0.40 0.32 -0.46 -0.40 0.32 0.02" size="0.014" material="arm_dark" contype="0" conaffinity="0"/>
      <geom type="cylinder" fromto="0.40 0.32 -0.46 0.40 0.32 0.02" size="0.014" material="arm_dark" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0.32 0.02" size="0.41 0.016 0.016" material="arm_dark" contype="0" conaffinity="0"/>

      <body name="ee_mount" pos="0 0 -0.18">
        <joint name="ee_x" type="slide" axis="1 0 0" range="-0.38 0.38" damping="25"/>
        <joint name="ee_y" type="slide" axis="0 1 0" range="-0.32 0.32" damping="25"/>
        <joint name="ee_z" type="slide" axis="0 0 1" range="-0.26 0.22" damping="25"/>

        <!-- Vertical mast & wrist housing -->
        <geom name="mast" type="cylinder" fromto="0 0 0.04 0 0 0.26" size="0.014" material="arm_dark" contype="0" conaffinity="0"/>
        <geom name="wrist" type="box" pos="0 0 0.04" size="0.036 0.024 0.018" material="arm_accent" contype="0" conaffinity="0"/>
        <site name="ee_tip" pos="0 0 0" size="0.005" rgba="0.95 0.3 0.2 0.7"/>

        <!-- Left & Right Parallel Fingers -->
        <body name="left_finger" pos="-0.036 0 0.006">
          <joint name="finger_l" type="slide" axis="1 0 0" range="-0.005 0.028" damping="8"/>
          <geom type="box" size="0.006 0.012 0.024" material="finger_mat" contype="0" conaffinity="0"/>
        </body>
        <body name="right_finger" pos="0.036 0 0.006">
          <joint name="finger_r" type="slide" axis="-1 0 0" range="-0.005 0.028" damping="8"/>
          <geom type="box" size="0.006 0.012 0.024" material="finger_mat" contype="0" conaffinity="0"/>
        </body>
      </body>
    </body>

    <!-- Scene Objects -->
    {''.join(obj_xml_parts)}
  </worldbody>

  <actuator>
    <position name="act_x" joint="ee_x" kp="600" kv="55"/>
    <position name="act_y" joint="ee_y" kp="600" kv="55"/>
    <position name="act_z" joint="ee_z" kp="600" kv="55"/>
    <position name="act_fl" joint="finger_l" kp="180" kv="15"/>
    <position name="act_fr" joint="finger_r" kp="180" kv="15"/>
  </actuator>
</mujoco>
"""
    return xml, objects


class MuJoCoTabletopAdapter(BaseSimAdapter):
    """Real MuJoCo physics adapter with RGB-D rendering and frame capture."""

    adapter_name = "mujoco_tabletop"

    def __init__(
        self,
        record_video: bool = False,
        render_width: int = 480,
        render_height: int = 360,
        frame_stride: int = 6,
    ):
        import mujoco

        self._mj = mujoco
        self.record_video = record_video
        self.render_width = render_width
        self.render_height = render_height
        self.frame_stride = frame_stride

        self.model = None
        self.data = None
        self.renderer = None
        self._obj_meta: Dict[str, Dict[str, Any]] = {}
        self._held_object: Optional[str] = None
        self._held_offset = np.zeros(3)
        self._frames: List[np.ndarray] = []
        self._step_counter = 0

        self.reset("pick_and_place", seed=0)

    def reset(self, scene_preset: str = "pick_and_place", seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        xml, self._obj_meta = _build_tabletop_mjcf(scene_preset, rng)
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        self.model = self._mj.MjModel.from_xml_string(xml)
        self.data = self._mj.MjData(self.model)
        self._held_object = None
        self._held_offset = np.zeros(3)
        self._step_counter = 0

        # Home end-effector at (0, 0, 0.28) -> ee_mount base is at z=0.28
        self.data.ctrl[:] = [0.0, 0.0, 0.0, 0.0, 0.0]
        for _ in range(30):
            self._mj.mj_step(self.model, self.data)

    def _ensure_renderer(self, width: int, height: int):
        if (
            self.renderer is None
            or self.renderer.width != width
            or self.renderer.height != height
        ):
            if self.renderer is not None:
                self.renderer.close()
            self.renderer = self._mj.Renderer(self.model, height=height, width=width)

    def _step_physics(self, n_steps: int = 1) -> None:
        for _ in range(n_steps):
            self._mj.mj_step(self.model, self.data)
            if self._held_object is not None:
                ee_pos, _ = self.get_ee_pose()
                bid = self._mj.mj_name2id(
                    self.model, self._mj.mjtObj.mjOBJ_BODY, self._held_object
                )
                jnt_id = self.model.body_jntadr[bid]
                qpos_adr = self.model.jnt_qposadr[jnt_id]
                qvel_adr = self.model.jnt_dofadr[jnt_id]
                target_pos = np.array(ee_pos) + self._held_offset
                target_pos[2] = max(0.026, target_pos[2])
                self.data.qpos[qpos_adr : qpos_adr + 3] = target_pos
                self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
                self.data.qvel[qvel_adr : qvel_adr + 6] = 0.0
                self._mj.mj_forward(self.model, self.data)

            self._step_counter += 1
            if self.record_video and (self._step_counter % self.frame_stride == 0):
                rgb, _ = self.get_rgb_depth(self.render_width, self.render_height)
                self._frames.append(rgb)

    def get_rgb_depth(
        self, width: int = 480, height: int = 360
    ) -> Tuple[np.ndarray, np.ndarray]:
        self._ensure_renderer(width, height)
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera="front_cam")
        rgb = self.renderer.render().copy()

        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera="front_cam")
        depth = self.renderer.render().copy().astype(np.float32)
        self.renderer.disable_depth_rendering()
        return rgb, depth

    def get_scene_objects(self) -> Dict[str, ObjectState]:
        result: Dict[str, ObjectState] = {}
        for name, spec in self._obj_meta.items():
            bid = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_BODY, name)
            pos = self.data.xpos[bid].tolist()
            quat = self.data.xquat[bid].tolist()
            size = [h * 2.0 for h in spec["half"]]
            result[name] = ObjectState(
                name=name,
                position=[round(float(v), 4) for v in pos],
                quaternion=[round(float(v), 4) for v in quat],
                size=[round(float(v), 4) for v in size],
                color=spec["color"],
                movable=spec["movable"],
            )
        return result

    def get_ee_pose(self) -> Tuple[List[float], List[float]]:
        sid = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_SITE, "ee_tip")
        pos = self.data.site_xpos[sid].tolist()
        return [float(p) for p in pos], [1.0, 0.0, 0.0, 0.0]

    def move_to_pose(
        self,
        position: List[float],
        quat: Optional[List[float]] = None,
        speed: float = 0.5,
    ) -> bool:
        start, _ = self.get_ee_pose()
        start_arr = np.array(start, dtype=float)
        target_arr = np.array(position, dtype=float)
        dist = float(np.linalg.norm(target_arr - start_arr))
        n_waypoints = max(12, int(dist / (0.008 * max(0.25, speed))))

        # ee_mount origin is (0, 0, 0.28), so joint z = world_z - 0.28
        for i in range(1, n_waypoints + 1):
            alpha = i / n_waypoints
            # Smooth cosine ease-in-out
            s = 0.5 - 0.5 * np.cos(np.pi * alpha)
            p = start_arr + s * (target_arr - start_arr)
            self.data.ctrl[0] = p[0]
            self.data.ctrl[1] = p[1]
            self.data.ctrl[2] = p[2] - 0.28
            self._step_physics(2)

        # Short settle
        self._step_physics(10)
        final_pos, _ = self.get_ee_pose()
        return float(np.linalg.norm(np.array(final_pos) - target_arr)) < 0.025

    def open_gripper(self) -> bool:
        self._held_object = None
        self.data.ctrl[3] = 0.0
        self.data.ctrl[4] = 0.0
        # Let released object settle naturally under MuJoCo gravity & friction
        self._step_physics(38)
        return True

    def close_gripper(self, force: float = 35.0) -> bool:
        self.data.ctrl[3] = 0.014
        self.data.ctrl[4] = 0.014
        self._step_physics(18)

        ee_pos, _ = self.get_ee_pose()
        ee_arr = np.array(ee_pos)
        best_name: Optional[str] = None
        best_dist = 0.055
        for name, obj in self.get_scene_objects().items():
            if not obj.movable:
                continue
            d = float(np.linalg.norm(np.array(obj.position) - ee_arr))
            if d < best_dist:
                best_dist = d
                best_name = name

        if best_name is not None:
            self._held_object = best_name
            obj_pos = np.array(self.get_scene_objects()[best_name].position)
            self._held_offset = obj_pos - ee_arr
            return True
        return False

    def check_task_success(self, task: TaskSpec) -> Tuple[bool, str]:
        objs = self.get_scene_objects()
        if task.target_object not in objs or task.goal_region not in objs:
            return False, "Target or goal object missing from scene."
        tgt = np.array(objs[task.target_object].position)
        goal = np.array(objs[task.goal_region].position)
        xy_dist = float(np.linalg.norm(tgt[:2] - goal[:2]))

        if task.scene_preset == "stack_blocks":
            dz = float(tgt[2] - goal[2])
            ok = bool(xy_dist <= task.success_threshold_m and 0.038 <= dz <= 0.068)
            return (
                ok,
                f"xy_dist={xy_dist*100:.1f}cm, dz={dz*100:.1f}cm (target stacked on base)",
            )

        if task.scene_preset == "obstacle_clear":
            obs = np.array(objs["yellow_obstacle"].position)
            obs_cleared = bool(float(np.linalg.norm(obs[:2] - np.array([0.0, -0.04]))) > 0.12)
            ok = bool(obs_cleared and xy_dist <= task.success_threshold_m and tgt[2] <= 0.06)
            return (
                ok,
                f"obstacle_cleared={obs_cleared}, target_xy_err={xy_dist*100:.1f}cm",
            )

        ok = bool(xy_dist <= task.success_threshold_m and tgt[2] <= 0.06)
        return ok, f"target_xy_err={xy_dist*100:.1f}cm, z={tgt[2]*100:.1f}cm"

    def get_physics_audit_metrics(self) -> Dict[str, Any]:
        max_pen = 0.0
        for i in range(int(self.data.ncon)):
            dist = float(self.data.contact[i].dist)
            if dist < 0.0:
                max_pen = max(max_pen, -dist)

        max_speed = 0.0
        dropped: List[str] = []
        for name, spec in self._obj_meta.items():
            if not spec["movable"]:
                continue
            bid = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_BODY, name)
            pos = self.data.xpos[bid]
            if pos[2] < -0.02 or abs(pos[0]) > 0.45 or abs(pos[1]) > 0.38:
                dropped.append(name)
            jnt_id = self.model.body_jntadr[bid]
            v_adr = self.model.jnt_dofadr[jnt_id]
            speed = float(np.linalg.norm(self.data.qvel[v_adr : v_adr + 3]))
            max_speed = max(max_speed, speed)

        return {
            "num_contacts": int(self.data.ncon),
            "max_penetration_m": round(max_pen, 6),
            "max_object_speed_mps": round(max_speed, 4),
            "out_of_table_objects": dropped,
        }

    def get_recorded_frames(self) -> List[np.ndarray]:
        return list(self._frames)

    def clear_recorded_frames(self) -> None:
        self._frames = []

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
