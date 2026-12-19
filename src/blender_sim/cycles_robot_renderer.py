"""
Photorealistic Blender 4.2 Cycles RTX Replay Engine Driven by Genuine MuJoCo 3.x Physics.

Why this exists:
  MuJoCo's built-in OpenGL renderer is designed for fast physics debugging, NOT photorealistic rendering
  (no ray-traced GI, no Blender procedural PBR wood/fabric/glass refraction shaders, no AgX tone mapping).

How this engine solves it with 100% physical fidelity (zero animation fakery):
  1. Executes the exact `gpt-6.3-astra (xhigh)` policy inside MuJoCo 3.x (`BlenderRoomFrankaAdapter`)
     with real 7-DOF DLS-IK & genuine elliptic-cone contact friction.
  2. Records the exact world-space 6D poses `(xpos, xquat)` of every Franka Panda link (`link0..link7`,
     `hand`, `left_finger`, `right_finger`) and every movable tabletop object (`manip_green_vase`,
     `manip_brass_candle`) at each physics keyframe.
  3. Loads the original, un-degraded Blender 4.2 `.blend` scene (preserving 100% of procedural oak planks,
     woven sofa upholstery, fluted glass chandelier, gallery prints, origami tripod lamp, and clear glass
     refraction), mounts official Franka Panda visual OBJ meshes with automotive-grade PBR materials
     (clearcoat white, anodized metal, glowing status LED ring), and replays the EXACT MuJoCo 6D physics
     trajectories under RTX 4060 Cycles OPTIX ray tracing!
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET
import numpy as np

from ..adapters.franka_panda import PANDA_DIR
from ..harness.safety_sandbox import SafetySandbox
from .blender_runner import find_blender_executable
from .blender_to_mujoco import BlenderRoomFrankaAdapter


FRANKA_BODY_NAMES = [
    "link0",
    "link1",
    "link2",
    "link3",
    "link4",
    "link5",
    "link6",
    "link7",
    "hand",
    "left_finger",
    "right_finger",
]


def parse_panda_visual_spec() -> Dict[str, List[Dict[str, str]]]:
    """Parse official panda.xml to map each Franka link body -> list of (obj_file, material_name)."""
    tree = ET.parse(PANDA_DIR / "panda.xml")
    root = tree.getroot()
    body_map: Dict[str, List[Dict[str, str]]] = {}

    for body in root.iter("body"):
        bname = body.get("name", "")
        if bname not in FRANKA_BODY_NAMES:
            continue
        geoms: List[Dict[str, str]] = []
        for g in body.findall("geom"):
            if g.get("class") == "visual" and g.get("mesh"):
                geoms.append(
                    {
                        "mesh_file": f"{g.get('mesh')}.obj",
                        "material": g.get("material", "white"),
                    }
                )
        body_map[bname] = geoms
    return body_map


def record_mujoco_physics_trajectory(
    bridge_dir: Path,
    policy_code: str,
    out_traj_json: Path,
    sample_stride: int = 24,
) -> Dict[str, Any]:
    """
    Execute verified Python policy code inside MuJoCo `BlenderRoomFrankaAdapter` and record exact
    6D world poses (xpos, xquat) of all 11 Franka links + movable tabletop objects every `sample_stride` steps.
    """
    adapter = BlenderRoomFrankaAdapter(bridge_dir, record_video=False, record_wrist=False)
    bounds = adapter.get_recommended_workspace_bounds()
    sandbox = SafetySandbox(bounds=bounds)

    tracked_objs = [
        m["name"] for m in adapter.manifest["manipulable_objects"] if m.get("movable", True)
    ]
    all_bodies = FRANKA_BODY_NAMES + tracked_objs
    body_ids = {
        name: adapter._mj.mj_name2id(adapter.model, adapter._mj.mjtObj.mjOBJ_BODY, name)
        for name in all_bodies
    }

    keyframes: List[Dict[str, Any]] = []
    orig_step = adapter._step_physics

    def _capture_snapshot() -> Dict[str, Any]:
        poses: Dict[str, Any] = {}
        for name, bid in body_ids.items():
            if bid < 0:
                continue
            poses[name] = {
                "pos": [round(float(v), 6) for v in adapter.data.xpos[bid]],
                "quat": [round(float(v), 6) for v in adapter.data.xquat[bid]],
            }
        # Also record grasp_site pose so wrist camera in Blender Cycles can follow the real palm!
        ee_pos, ee_quat = adapter.get_ee_pose()
        poses["_grasp_site"] = {
            "pos": [round(float(v), 6) for v in ee_pos],
            "quat": [round(float(v), 6) for v in ee_quat],
        }
        return poses

    # Capture initial settled frame
    keyframes.append(_capture_snapshot())

    def _hooked_step(n_steps: int = 1) -> None:
        for _ in range(n_steps):
            orig_step(1)
            if adapter._step_counter % sample_stride == 0:
                keyframes.append(_capture_snapshot())

    adapter._step_physics = _hooked_step  # type: ignore[method-assign]
    static_rep, runtime_err, _ = sandbox.execute(policy_code, adapter)
    keyframes.append(_capture_snapshot())
    phys_audit = sandbox.audit_physics_state(adapter)

    # Record initial object centers from manifest so Blender shifts object origins cleanly
    init_obj_centers = {
        m["name"]: {
            "blender_center": m["position"],
            "mujoco_init_pos": keyframes[0][m["name"]]["pos"],
            "mujoco_init_quat": keyframes[0][m["name"]]["quat"],
        }
        for m in adapter.manifest["manipulable_objects"]
        if m.get("movable", True) and m["name"] in keyframes[0]
    }
    robot_base = list(adapter._robot_base)
    tbl = adapter.manifest["primary_table"]
    scene_cam = adapter.manifest.get("scene_camera")
    adapter.close()

    if not static_rep.passed or runtime_err is not None:
        raise RuntimeError(f"Policy execution failed during trajectory recording: {runtime_err or static_rep.summary()}")

    payload = {
        "num_keyframes": len(keyframes),
        "sample_stride": sample_stride,
        "robot_base": robot_base,
        "primary_table": tbl,
        "scene_camera": scene_cam,
        "panda_assets_dir": str((PANDA_DIR / "assets").resolve()).replace("\\", "/"),
        "panda_visual_spec": parse_panda_visual_spec(),
        "tracked_objects": init_obj_centers,
        "physics_audit": phys_audit.metrics,
        "keyframes": keyframes,
    }
    out_traj_json.parent.mkdir(parents=True, exist_ok=True)
    out_traj_json.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def render_cycles_robot_replay(
    blend_path: Path,
    traj_json_path: Path,
    out_dir: Path,
    frame_indices: Optional[List[int]] = None,
    width: int = 1280,
    height: int = 720,
    samples: int = 28,
    render_wrist: bool = True,
    camera_mode: str = "hero_3q",
) -> Tuple[List[Path], List[Path]]:
    """
    Replay genuine MuJoCo 6D physics trajectories inside the original Blender 4.2 `.blend` living room
    using RTX 4060 Cycles OPTIX ray tracing with realistic PBR Franka Panda materials & glass reflections!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    blender_exe = find_blender_executable()
    out_posix = str(out_dir.resolve()).replace("\\", "/")
    traj_posix = str(traj_json_path.resolve()).replace("\\", "/")
    indices_literal = repr(frame_indices) if frame_indices is not None else "None"

    script = f'''import bpy, bmesh, json, math, os
from mathutils import Vector, Quaternion, Matrix

OUT_DIR = "{out_posix}"
TRAJ_PATH = "{traj_posix}"
FRAME_INDICES = {indices_literal}
RENDER_WRIST = {str(render_wrist)}
CAMERA_MODE = "{camera_mode}"

os.makedirs(OUT_DIR, exist_ok=True)
with open(TRAJ_PATH, "r", encoding="utf-8") as f:
    traj = json.load(f)

scene = bpy.context.scene

# 1. Polish Room Lighting & Glass Realism for Cinematic Living-Room Clarity
scene.render.engine = 'CYCLES'
scene.render.use_persistent_data = True
scene.cycles.samples = {int(samples)}
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.03
scene.cycles.use_denoising = True
try:
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
except Exception:
    pass
scene.cycles.max_bounces = 8
scene.cycles.diffuse_bounces = 4
scene.cycles.glossy_bounces = 4
scene.cycles.transmission_bounces = 6

try:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for b in ('OPTIX', 'CUDA'):
        try:
            prefs.compute_device_type = b
            prefs.get_devices()
            if [d for d in prefs.devices if d.type != 'CPU']:
                for d in prefs.devices:
                    d.use = (d.type != 'CPU')
                scene.cycles.device = 'GPU'
                break
        except Exception:
            continue
except Exception:
    pass

try:
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - High Contrast'
except Exception:
    scene.view_settings.view_transform = 'Filmic'
scene.view_settings.exposure = -0.22

# 2. Build Automotive-Grade PBR Materials for Official 7-DOF Franka Emika Panda
def make_pbr(name, rgba, rough=0.22, metal=0.0, coat=0.0, emit_col=None, emit_str=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if emit_col and emit_str > 0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emit_col
        bsdf.inputs["Emission Strength"].default_value = emit_str
    return m

panda_mats = {{
    "white": make_pbr("Panda_Clearcoat_White", (0.94, 0.95, 0.96, 1.0), rough=0.18, metal=0.05, coat=0.70),
    "off_white": make_pbr("Panda_Satin_OffWhite", (0.84, 0.86, 0.88, 1.0), rough=0.26, metal=0.12, coat=0.45),
    "black": make_pbr("Panda_Anodized_Black", (0.045, 0.050, 0.058, 1.0), rough=0.28, metal=0.55, coat=0.20),
    "light_blue": make_pbr("Panda_Status_Cyan", (0.04, 0.58, 0.88, 1.0), rough=0.18, metal=0.1, coat=0.5, emit_col=(0.06, 0.65, 0.98, 1.0), emit_str=1.8),
    "green": make_pbr("Panda_LED_Green", (0.08, 0.85, 0.35, 1.0), rough=0.2, emit_col=(0.1, 0.95, 0.4, 1.0), emit_str=2.2),
}}
pedestal_dark = make_pbr("Pedestal_Matte_Graphite", (0.06, 0.075, 0.095, 1.0), rough=0.35, metal=0.65, coat=0.15)
pedestal_ring = make_pbr("Pedestal_Accent_Cyan", (0.04, 0.56, 0.84, 1.0), rough=0.2, metal=0.2, emit_col=(0.05, 0.62, 0.95, 1.0), emit_str=1.5)

# 3. Direct Zero-Axis-Distortion OBJ Loader (1:1 MuJoCo Z-up coordinate fidelity!)
def load_raw_obj_mesh(obj_path, mesh_name):
    verts = []
    faces = []
    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                parts = line.split()[1:]
                idxs = []
                for p in parts:
                    vi = int(p.split("/")[0])
                    idxs.append(vi - 1 if vi > 0 else len(verts) + vi)
                if len(idxs) >= 3:
                    faces.append(tuple(idxs))
    me = bpy.data.meshes.new(mesh_name)
    me.from_pydata(verts, [], faces)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    return me

# Build sleek cylindrical robot pedestal directly under Franka link0 on the living-room rug/floor
rbase = traj["robot_base"]
ped_h = rbase[2]
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.115, depth=ped_h, location=(rbase[0], rbase[1], ped_h * 0.5))
ped_col = bpy.context.object; ped_col.name = "Franka_Pedestal_Column"; ped_col.data.materials.append(pedestal_dark)
bpy.ops.object.shade_smooth()
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.19, depth=0.045, location=(rbase[0], rbase[1], 0.0225))
ped_base = bpy.context.object; ped_base.name = "Franka_Pedestal_Base"; ped_base.data.materials.append(pedestal_dark)
bpy.ops.object.shade_smooth()
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.121, depth=0.014, location=(rbase[0], rbase[1], ped_h - 0.012))
ped_accent = bpy.context.object; ped_accent.name = "Franka_Pedestal_Ring"; ped_accent.data.materials.append(pedestal_ring)
bpy.ops.object.shade_smooth()

# 4. Instantiate Every Official Franka Panda Link Parent Empty + High-Poly Visual Meshes
assets_dir = traj["panda_assets_dir"]
link_empties = {{}}
for bname, geoms in traj["panda_visual_spec"].items():
    emp = bpy.data.objects.new(f"Franka_{{bname}}", None)
    emp.rotation_mode = 'QUATERNION'
    scene.collection.objects.link(emp)
    link_empties[bname] = emp
    for gi, gspec in enumerate(geoms):
        obj_p = os.path.join(assets_dir, gspec["mesh_file"])
        if not os.path.exists(obj_p):
            continue
        me = load_raw_obj_mesh(obj_p, f"me_{{bname}}_{{gi}}")
        ob = bpy.data.objects.new(f"vis_{{bname}}_{{gi}}", me)
        ob.data.materials.append(panda_mats.get(gspec["material"], panda_mats["white"]))
        scene.collection.objects.link(ob)
        ob.parent = emp

# 5. Re-center Movable Blender Tabletop Objects to Their World Bounding Center So MuJoCo (xpos, xquat) Maps 1:1!
tracked_bl_objs = {{}}
for oname, oinfo in traj["tracked_objects"].items():
    ob = bpy.data.objects.get(oname)
    if ob is None or ob.type != 'MESH':
        continue
    # Bake world transform into mesh vertices centered around its exact 3D bounding box center
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    eval_ob = ob.evaluated_get(deps)
    bm = bmesh.new()
    bm.from_mesh(eval_ob.to_mesh())
    mw = eval_ob.matrix_world.copy()
    for v in bm.verts:
        v.co = mw @ v.co
    xs = [v.co.x for v in bm.verts]; ys = [v.co.y for v in bm.verts]; zs = [v.co.z for v in bm.verts]
    cx, cy, cz = (min(xs)+max(xs))*0.5, (min(ys)+max(ys))*0.5, (min(zs)+max(zs))*0.5
    for v in bm.verts:
        v.co -= Vector((cx, cy, cz))
    ob.modifiers.clear()
    bm.to_mesh(ob.data)
    bm.free()
    eval_ob.to_mesh_clear()
    ob.matrix_world = Matrix.Identity(4)
    ob.rotation_mode = 'QUATERNION'
    ob.location = Vector((cx, cy, cz))
    tracked_bl_objs[oname] = ob

# Enhance contrast & tactile richness of key tabletop props so vase & walnut tray pop naturally under AgX
for _mname, _col, _rough in [
    ("manip_green_vase", (0.015, 0.24, 0.12, 1.0), 0.12),
    ("manip_coaster_tray", (0.14, 0.075, 0.04, 1.0), 0.36),
]:
    _ob = bpy.data.objects.get(_mname)
    if _ob and _ob.data and _ob.data.materials and _ob.data.materials[0] and _ob.data.materials[0].use_nodes:
        _bsdf = next((n for n in _ob.data.materials[0].node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if _bsdf:
            _bsdf.inputs["Base Color"].default_value = _col
            _bsdf.inputs["Roughness"].default_value = _rough

# Add a balanced soft studio rim light above the coffee table (prevents blown-out white highlights on Franka)
bpy.ops.object.light_add(type='AREA', location=(1.65, -1.95, 2.30))
key_l = bpy.context.object; key_l.name = "Franka_Hero_Key"
key_l.data.energy = 75; key_l.data.shape = 'DISK'; key_l.data.size = 1.8; key_l.data.color = (1.0, 0.97, 0.93)
key_l.rotation_euler = (Vector((0.48, -0.52, 0.55)) - key_l.location).to_track_quat('-Z', 'Y').to_euler()

# 6. Configure Scene-Agnostic Main Camera & Exposure-Balanced Eye-in-Hand Wrist Camera!
tbl = traj["primary_table"]
tcx, tcy, _ = tbl["center"]
tdx, tdy, _ = tbl["size"]
z_top = float(tbl["z_top"])
orig_cam = scene.camera

# Place soft fill light on the camera side of the coffee table (adapts automatically to any inferred room frame!)
if orig_cam is not None:
    _dir_xy = Vector((orig_cam.location.x - tcx, orig_cam.location.y - tcy, 0.0))
    if _dir_xy.length > 0.1:
        _dir_xy.normalize()
    else:
        _dir_xy = Vector((-0.6, -0.8, 0.0))
    key_l.location = Vector((tcx + _dir_xy.x * 1.9, tcy + _dir_xy.y * 1.9, max(2.15, z_top + 1.65)))
    key_l.data.energy = 55.0
else:
    key_l.location = Vector((-1.15, -1.35, 2.25))
key_l.rotation_euler = (Vector((tcx, tcy, z_top + 0.15)) - key_l.location).to_track_quat('-Z', 'Y').to_euler()
base_exposure = 0.0
scene.view_settings.exposure = base_exposure

main_cam_data = bpy.data.cameras.new("CyclesHeroCam")
main_cam_data.dof.use_dof = False
main_cam = bpy.data.objects.new("CyclesHeroCam", main_cam_data)
scene.collection.objects.link(main_cam)

if CAMERA_MODE == "wide_room" and orig_cam is not None:
    # Preserve the exact autonomous inferred room camera!
    main_cam_data.lens = orig_cam.data.lens
    main_cam.location = orig_cam.location.copy()
    main_cam.rotation_euler = orig_cam.rotation_euler.copy()
elif orig_cam is not None:
    # Scene-agnostic 3/4 hero close-up: sits ~2.15m from coffee table toward inferred room camera,
    # framing Franka + coffee table + background room automatically in ANY coordinate convention!
    to_orig = Vector((orig_cam.location.x - tcx, orig_cam.location.y - tcy, 0.0))
    if to_orig.length > 0.1:
        to_orig.normalize()
    else:
        to_orig = Vector((-0.55, -0.83, 0.0))
    main_cam_data.lens = 25.0
    hero_dist = min(2.35, max(1.75, (orig_cam.location - Vector((tcx, tcy, z_top))).length * 0.68))
    main_cam.location = Vector((tcx + to_orig.x * hero_dist, tcy + to_orig.y * hero_dist, z_top + 0.86))
    tgt = Vector(((tcx + rbase[0]) * 0.5 + (tcx - rbase[0]) * 0.35, (tcy + rbase[1]) * 0.5 + (tcy - rbase[1]) * 0.35, z_top + 0.28))
    main_cam.rotation_euler = (tgt - main_cam.location).to_track_quat('-Z', 'Y').to_euler()
else:
    main_cam_data.lens = 27.5
    main_cam.location = Vector((tcx + 1.32, tcy - 1.86, z_top + 0.98))
    tgt = Vector((tcx + 0.02, tcy + 0.48, z_top + 0.30))
    main_cam.rotation_euler = (tgt - main_cam.location).to_track_quat('-Z', 'Y').to_euler()

wrist_cam_data = bpy.data.cameras.new("CyclesWristCam")
wrist_cam_data.lens = 24.0
wrist_cam = bpy.data.objects.new("CyclesWristCam", wrist_cam_data)
wrist_cam.rotation_mode = 'QUATERNION'
scene.collection.objects.link(wrist_cam)
if "hand" in link_empties:
    wrist_cam.parent = link_empties["hand"]
    wrist_cam.location = Vector((0.068, 0.0, 0.025))
    # Point along +Z_hand (straight down between fingertips): MuJoCo xyaxes=(0,1,0, 1,0,0) -> -Z_cam = +Z_hand
    rot_m = Matrix(((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0))).to_quaternion()
    wrist_cam.rotation_quaternion = rot_m

# 7. Render Requested Keyframes Directly From Genuine MuJoCo 6D Physics Trajectories!
kfs = traj["keyframes"]
if FRAME_INDICES is None:
    indices = list(range(len(kfs)))
else:
    indices = [i for i in FRAME_INDICES if 0 <= i < len(kfs)]

scene.render.image_settings.file_format = 'PNG'
for seq_idx, kf_idx in enumerate(indices):
    snap = kfs[kf_idx]
    for bname, emp in link_empties.items():
        if bname in snap:
            emp.location = Vector(snap[bname]["pos"])
            emp.rotation_quaternion = Quaternion(snap[bname]["quat"])
    for oname, ob in tracked_bl_objs.items():
        if oname in snap:
            ob.location = Vector(snap[oname]["pos"])
            ob.rotation_quaternion = Quaternion(snap[oname]["quat"])

    # Main Cycles OPTIX render
    scene.view_settings.exposure = base_exposure
    scene.camera = main_cam
    scene.render.resolution_x = {int(width)}
    scene.render.resolution_y = {int(height)}
    scene.cycles.samples = {int(samples)}
    scene.render.filepath = os.path.join(OUT_DIR, f"cycles_main_{{seq_idx:04d}}.png")
    bpy.ops.render.render(write_still=True)

    # Optional eye-in-hand Cycles OPTIX wrist camera render (lower exposure prevents glass glare washout!)
    if RENDER_WRIST:
        scene.view_settings.exposure = base_exposure - 0.65
        scene.camera = wrist_cam
        scene.render.resolution_x = 320
        scene.render.resolution_y = 240
        scene.cycles.samples = max(12, {int(samples)} // 2)
        scene.render.filepath = os.path.join(OUT_DIR, f"cycles_wrist_{{seq_idx:04d}}.png")
        bpy.ops.render.render(write_still=True)
        scene.view_settings.exposure = base_exposure

print("CYCLES_REPLAY_OK", len(indices))
'''
    script_path = out_dir / "_cycles_replay.py"
    script_path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [str(blender_exe), "--background", str(blend_path), "--python-exit-code", "1", "--python", str(script_path)],
        capture_output=True,
        text=True,
        timeout=900,
    )
    if proc.returncode != 0 or "CYCLES_REPLAY_OK" not in proc.stdout:
        raise RuntimeError(f"Cycles robot replay failed:\nSTDOUT:\n{proc.stdout[-800:]}\nSTDERR:\n{proc.stderr[-800:]}")

    mains = sorted(out_dir.glob("cycles_main_*.png"))
    wrists = sorted(out_dir.glob("cycles_wrist_*.png"))
    return mains, wrists
