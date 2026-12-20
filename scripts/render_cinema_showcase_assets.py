"""
Real2Sim Agent Harness — 电影级全屏展示资产渲染流水线（$0 API 费用，100% 真实 MuJoCo 物理与 Cycles 光追）。

支持任意冻结运行目录（默认 outputs/runs/route_a_v2），自动识别场景中的可抓取物体名（兼容有无 __assembly 后缀）：
  --stage verify      : 构建暖光跨布局数字表亲（~44cm 跨距），验证 2.0s 沉降与零重训技能迁移，
                        并渲染 150 帧带接触力矢量的原生 MuJoCo 物理画面供 1:1 分屏
  --stage orbit       : 渲染 75 帧 3D 重建房间环绕漫游镜头
  --stage macro       : 渲染 150 帧 38mm 机械臂桌面微距特写镜头
  --stage cousin      : 渲染 175 帧暖光数字表亲大跨度抓取镜头
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.blender_sim.blender_runner import find_blender_executable
from src.blender_sim.blender_to_mujoco import (
    BlenderRoomFrankaAdapter,
    audit_mujoco_static_settling,
    export_blender_scene_for_mujoco,
)
from src.blender_sim.cycles_robot_renderer import record_mujoco_physics_trajectory
from src.harness.safety_sandbox import SafetySandbox
from src.harness.types import TaskSpec


def _resolve_paths(run_dir: Path) -> Dict[str, Path]:
    rd = run_dir.resolve()
    m3 = rd / "m3_delivery"
    return {
        "run_dir": rd,
        "blend_orig": rd / "frozen_delivery" / "scene_reconstructed.blend",
        "bridge_orig": rd / "mujoco_bridge",
        "m3_dir": m3,
        "cinema_dir": m3 / "cinema_assets",
    }


def _find_manip_names(bridge_dir: Path) -> Tuple[str, str, str, str]:
    manifest = json.loads((bridge_dir / "bridge_manifest.json").read_text(encoding="utf-8"))
    names = [m["name"] for m in manifest.get("manipulable_objects", [])]
    bottle = next((n for n in names if "sanitizer" in n.lower() or "bottle" in n.lower()), names[0])
    notepad = next((n for n in names if "notepad" in n.lower() or "pad" in n.lower() or "tray" in n.lower()), names[-1])
    cup = next((n for n in names if "cup" in n.lower() or "canister" in n.lower()), "")
    phone = next((n for n in names if "phone" in n.lower()), "")
    return bottle, notepad, cup, phone


def _cycles_gpu_header(samples: int, width: int, height: int) -> str:
    return f"""
scene = bpy.context.scene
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
scene.render.resolution_x = {int(width)}
scene.render.resolution_y = {int(height)}
scene.render.image_settings.file_format = 'PNG'
"""


def _build_reachable_warm_cousin_blend(blend_orig: Path, bridge_orig: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cousin_blend = out_dir / "scene_cousin_warm.blend"
    cousin_usda = out_dir / "scene_cousin_warm.usda"
    blender_exe = find_blender_executable()
    bottle, notepad, cup, phone = _find_manip_names(bridge_orig)

    targets: Dict[str, Tuple[float, float, float]] = {
        bottle: (0.34, -0.02, 0.0),
        notepad: (0.00, -0.34, -20.0),
    }
    if cup:
        targets[cup] = (-0.08, 0.22, 35.0)
    if phone:
        targets[phone] = (0.30, 0.26, -25.0)

    script = f'''import bpy, math, os
from mathutils import Vector

def _world_bbox(obj):
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    return (
        Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
        Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))),
    )

scene = bpy.context.scene
for obj in scene.objects:
    if obj.type == 'LIGHT':
        obj.data.energy = obj.data.energy * 1.08
        c = obj.data.color
        obj.data.color = (min(1.0, c[0] * 1.0), min(1.0, c[1] * 0.85), min(1.0, c[2] * 0.66))

for m in bpy.data.materials:
    if m.use_nodes:
        bsdf = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf and not bsdf.inputs['Base Color'].is_linked:
            ln = m.name.lower()
            if "wall" in ln or "plaster" in ln or "drywall" in ln:
                bsdf.inputs['Base Color'].default_value = (0.76, 0.66, 0.56, 1.0)

table_obj = bpy.data.objects.get("table_main__top")
tbl_min, tbl_max = _world_bbox(table_obj)

targets = {repr(targets)}
for oname, (tx, ty, yaw_deg) in targets.items():
    ob = bpy.data.objects.get(oname)
    if ob is None:
        continue
    ob.rotation_euler.z += math.radians(yaw_deg)
    bpy.context.view_layer.update()
    bmin_r, bmax_r = _world_bbox(ob)
    c_r = (bmin_r + bmax_r) * 0.5
    ob.location.x += (tx - c_r.x)
    ob.location.y += (ty - c_r.y)
    ob.location.z += (tbl_max.z - bmin_r.z)
    bpy.context.view_layer.update()

bpy.ops.wm.save_as_mainfile(filepath="{str(cousin_blend.resolve()).replace(chr(92), '/')}")
try:
    bpy.ops.wm.usd_export(filepath="{str(cousin_usda.resolve()).replace(chr(92), '/')}", export_materials=True, generate_preview_surface=True)
except Exception:
    pass
print("WARM_COUSIN_SAVED_OK")
'''
    sp = out_dir / "_build_cousin.py"
    sp.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [str(blender_exe), "--background", str(blend_orig), "--python-exit-code", "1", "--python", str(sp)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0 or "WARM_COUSIN_SAVED_OK" not in proc.stdout:
        raise RuntimeError(f"Failed building warm cousin:\n{proc.stdout[-600:]}\n{proc.stderr[-600:]}")
    return cousin_blend


def stage_verify(paths: Dict[str, Path]) -> None:
    bottle, notepad, _, _ = _find_manip_names(paths["bridge_orig"])
    cousin_dir = paths["cinema_dir"] / "cousin_transfer_warm"
    bridge_c = cousin_dir / "mujoco_bridge"
    cousin_blend = _build_reachable_warm_cousin_blend(paths["blend_orig"], paths["bridge_orig"], cousin_dir)
    export_blender_scene_for_mujoco(cousin_blend, bridge_c)

    adapter_check = BlenderRoomFrankaAdapter(bridge_c, record_video=False, record_wrist=False)
    settling_c = audit_mujoco_static_settling(adapter_check, settle_seconds=2.0, max_drift_mm=2.0, max_tilt_deg=5.0)
    adapter_check.close()
    print(
        f"[VERIFY-COUSIN] 2.0s Settling: passed={settling_c['passed']} "
        f"worst_drift={settling_c['worst_drift_mm']}mm worst_tilt={settling_c['worst_tilt_deg']}deg",
        flush=True,
    )
    if not settling_c["passed"]:
        raise RuntimeError(f"Warm cousin static settling failed: {settling_c}")

    sk_data = json.loads((paths["m3_dir"] / "distilled_skills.json").read_text(encoding="utf-8"))
    policy_code = sk_data["skills"][-1]["code_or_config"]

    task_c = TaskSpec(
        task_id="m3_cousin_warm_zeroshot_transfer",
        instruction="Zero-shot transfer of distilled skill to warm-lit rearranged Digital Cousin.",
        scene_preset="route_a_v2_cousin_warm",
        target_object=bottle,
        goal_region=notepad,
        success_threshold_m=0.06,
    )
    adapter_run = BlenderRoomFrankaAdapter(bridge_c, record_video=False, record_wrist=False)
    sandbox = SafetySandbox(bounds=adapter_run.get_recommended_workspace_bounds())
    t0 = time.perf_counter()
    static_rep, runtime_err, _ = sandbox.execute(policy_code, adapter_run)
    phys_audit = sandbox.audit_physics_state(adapter_run)
    task_ok, task_msg = adapter_run.check_task_success(task_c)
    elapsed = round(time.perf_counter() - t0, 2)
    adapter_run.close()
    print(
        f"[VERIFY-COUSIN] Skill Transfer: ok={task_ok} | {task_msg} | phys={phys_audit.metrics} | {elapsed}s",
        flush=True,
    )
    if not (static_rep.passed and runtime_err is None and phys_audit.passed and task_ok):
        raise RuntimeError(f"Cousin transfer failed: err={runtime_err}, task={task_msg}, phys={phys_audit.metrics}")

    traj_c_path = cousin_dir / "physics_trajectory_cousin.json"
    traj_c = record_mujoco_physics_trajectory(
        bridge_dir=bridge_c,
        policy_code=policy_code,
        out_traj_json=traj_c_path,
        sample_stride=6,
    )
    kfs_c = traj_c["keyframes"]
    b0 = np.array(kfs_c[0][bottle]["pos"])
    b1 = np.array(kfs_c[-1][bottle]["pos"])
    xy_move_cm = round(float(np.linalg.norm(b1[:2] - b0[:2]) * 100.0), 1)
    report_c = {
        "cousin_blend": str(cousin_blend),
        "target_object": bottle,
        "goal_region": notepad,
        "static_settling": settling_c,
        "task_ok": task_ok,
        "task_feedback": task_msg,
        "physics_metrics": phys_audit.metrics,
        "num_keyframes": traj_c["num_keyframes"],
        "bottle_start": [round(float(v), 4) for v in b0],
        "bottle_end": [round(float(v), 4) for v in b1],
        "transfer_distance_cm": xy_move_cm,
    }
    (cousin_dir / "cousin_transfer_report.json").write_text(
        json.dumps(report_c, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[VERIFY-COUSIN] Recorded {traj_c['num_keyframes']} keyframes | Transfer = {xy_move_cm} cm", flush=True)

    # 录制原始场景 150 帧原生 MuJoCo 接触力同步画面
    mj_sync_dir = paths["cinema_dir"] / "mujoco_sync_150f"
    mj_sync_dir.mkdir(parents=True, exist_ok=True)
    orig_traj = json.loads((paths["m3_dir"] / "physics_trajectory.json").read_text(encoding="utf-8"))
    n_kfs_orig = int(orig_traj["num_keyframes"])
    target_indices = [int(round(x)) for x in np.linspace(0, n_kfs_orig - 1, 150)]
    target_set = set(target_indices)

    import mujoco

    ad_mj = BlenderRoomFrankaAdapter(paths["bridge_orig"], record_video=False, record_wrist=False)
    ad_mj._ensure_renderer(960, 720)
    vopt = mujoco.MjvOption()
    vopt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    vopt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True

    tbl = orig_traj["primary_table"]
    tcx, tcy, _ = tbl["center"]
    z_top = float(tbl["z_top"])
    rbase = orig_traj["robot_base"]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [
        (tcx + rbase[0]) * 0.5 + (tcx - rbase[0]) * 0.25,
        (tcy + rbase[1]) * 0.5 + (tcy - rbase[1]) * 0.25,
        z_top + 0.24,
    ]
    cam.distance = 2.05
    cam.azimuth = 56.0
    cam.elevation = -24.0

    captured_by_kf: Dict[int, np.ndarray] = {}
    kf_counter = [0]

    def _grab_if_needed(k_i: int) -> None:
        if k_i in target_set and k_i not in captured_by_kf:
            ad_mj._main_renderer.disable_depth_rendering()
            ad_mj._main_renderer.update_scene(ad_mj.data, camera=cam, scene_option=vopt)
            captured_by_kf[k_i] = ad_mj._main_renderer.render().copy()

    _grab_if_needed(0)
    orig_step = ad_mj._step_physics

    def _hooked_step(n_steps: int = 1) -> None:
        for _ in range(n_steps):
            orig_step(1)
            if ad_mj._step_counter % 6 == 0:
                kf_counter[0] += 1
                _grab_if_needed(kf_counter[0])

    ad_mj._step_physics = _hooked_step  # type: ignore[method-assign]
    orig_rep = json.loads((paths["m3_dir"] / "franka_grasp_report.json").read_text(encoding="utf-8"))
    orig_policy_code = orig_rep.get("verified_policy_code") or policy_code
    sb = SafetySandbox(bounds=ad_mj.get_recommended_workspace_bounds())
    sb.execute(orig_policy_code, ad_mj)
    kf_counter[0] += 1
    _grab_if_needed(kf_counter[0])

    for seq_i, kf_i in enumerate(target_indices):
        rgb = captured_by_kf.get(kf_i)
        if rgb is None:
            nearest = min(captured_by_kf.keys(), key=lambda x: abs(x - kf_i))
            rgb = captured_by_kf[nearest]
        Image.fromarray(rgb).save(mj_sync_dir / f"mujoco_sync_{seq_i:04d}.png")
    ad_mj.close()
    print(f"[VERIFY-MUJOCO] Saved {len(target_indices)} contact-force frames -> {mj_sync_dir}", flush=True)


def stage_orbit(paths: Dict[str, Path], num_frames: int = 75, samples: int = 18, preview_only: bool = False) -> None:
    out_dir = paths["cinema_dir"] / ("room_orbit_preview" if preview_only else "room_orbit_75f")
    out_dir.mkdir(parents=True, exist_ok=True)
    blender_exe = find_blender_executable()
    out_posix = str(out_dir.resolve()).replace("\\", "/")
    indices = [0, num_frames // 2, num_frames - 1] if preview_only else list(range(num_frames))

    script = f'''import bpy, math, os
from mathutils import Vector

OUT_DIR = "{out_posix}"
N_TOTAL = {int(num_frames)}
INDICES = {repr(indices)}
os.makedirs(OUT_DIR, exist_ok=True)
{_cycles_gpu_header(samples, 1280, 720)}
scene.view_settings.exposure = 0.0

orig_cam = scene.camera
p0 = orig_cam.location.copy()
fwd0 = (orig_cam.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
table_obj = bpy.data.objects.get("table_main__top")
tbl_c = Vector((0.0, 0.0, 0.72))
if table_obj:
    pts = [table_obj.matrix_world @ Vector(c) for c in table_obj.bound_box]
    tbl_c = Vector((
        0.5 * (min(p.x for p in pts) + max(p.x for p in pts)),
        0.5 * (min(p.y for p in pts) + max(p.y for p in pts)),
        max(p.z for p in pts) + 0.06,
    ))

t_ray = max(0.5, (tbl_c - p0).dot(fwd0))
look0 = p0 + fwd0 * t_ray
look1 = Vector((tbl_c.x + 0.14, tbl_c.y + 0.05, tbl_c.z + 0.08))

cam_data = orig_cam.data.copy()
cam_obj = bpy.data.objects.new("OrbitCinemaCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

v0 = p0 - look0
r0_xy = math.hypot(v0.x, v0.y)
ang0 = math.atan2(v0.y, v0.x)
z0 = p0.z
lens0 = float(orig_cam.data.lens)

for seq_i, fi in enumerate(INDICES):
    u = fi / max(1, N_TOTAL - 1)
    s = 0.5 - 0.5 * math.cos(math.pi * u)
    ang = ang0 + 0.66 * s
    r_xy = r0_xy * (1.0 - 0.08 * s)
    cz = z0 + 0.24 * s
    look = look0.lerp(look1, s)
    cam_obj.location = Vector((look.x + r_xy * math.cos(ang), look.y + r_xy * math.sin(ang), cz))
    cam_data.lens = lens0 + 2.0 * s
    cam_obj.rotation_euler = (look - cam_obj.location).to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(OUT_DIR, f"orbit_{{seq_i:04d}}.png")
    bpy.ops.render.render(write_still=True)

print("ORBIT_RENDER_OK", len(INDICES))
'''
    sp = out_dir / "_render_orbit.py"
    sp.write_text(script, encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(blender_exe), "--background", str(paths["blend_orig"]), "--python-exit-code", "1", "--python", str(sp)],
        capture_output=True,
        text=True,
        timeout=900,
    )
    if proc.returncode != 0 or "ORBIT_RENDER_OK" not in proc.stdout:
        raise RuntimeError(f"Orbit render failed:\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}")
    print(f"[ORBIT] Rendered {len(indices)} frames in {time.perf_counter() - t0:.1f}s -> {out_dir}", flush=True)


def _render_franka_cinema_shot(
    blend_path: Path,
    traj_json_path: Path,
    out_dir: Path,
    frame_indices: List[int],
    bottle_name: str,
    cam_mode: str,
    samples: int = 16,
    width: int = 1280,
    height: int = 720,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    blender_exe = find_blender_executable()
    out_posix = str(out_dir.resolve()).replace("\\", "/")
    traj_posix = str(traj_json_path.resolve()).replace("\\", "/")

    script = f'''import bpy, bmesh, json, math, os
from mathutils import Vector, Quaternion, Matrix

OUT_DIR = "{out_posix}"
TRAJ_PATH = "{traj_posix}"
FRAME_INDICES = {repr(frame_indices)}
BOTTLE_NAME = "{bottle_name}"
CAM_MODE = "{cam_mode}"
os.makedirs(OUT_DIR, exist_ok=True)

with open(TRAJ_PATH, "r", encoding="utf-8") as f:
    traj = json.load(f)

{_cycles_gpu_header(samples, width, height)}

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
    "white": make_pbr("Panda_Clearcoat_White", (0.94, 0.95, 0.96, 1.0), rough=0.18, metal=0.05, coat=0.72),
    "off_white": make_pbr("Panda_Satin_OffWhite", (0.84, 0.86, 0.88, 1.0), rough=0.26, metal=0.12, coat=0.45),
    "black": make_pbr("Panda_Anodized_Black", (0.045, 0.050, 0.058, 1.0), rough=0.26, metal=0.58, coat=0.22),
    "light_blue": make_pbr("Panda_Status_Cyan", (0.04, 0.58, 0.88, 1.0), rough=0.18, metal=0.1, coat=0.5, emit_col=(0.06, 0.65, 0.98, 1.0), emit_str=2.0),
    "green": make_pbr("Panda_LED_Green", (0.08, 0.85, 0.35, 1.0), rough=0.2, emit_col=(0.1, 0.95, 0.4, 1.0), emit_str=2.4),
}}
pedestal_dark = make_pbr("Pedestal_Matte_Graphite", (0.06, 0.075, 0.095, 1.0), rough=0.35, metal=0.65, coat=0.15)
pedestal_ring = make_pbr("Pedestal_Accent_Cyan", (0.04, 0.56, 0.84, 1.0), rough=0.2, metal=0.2, emit_col=(0.05, 0.62, 0.95, 1.0), emit_str=1.6)

def load_raw_obj_mesh(obj_path, mesh_name):
    verts, faces = [], []
    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                parts = line.split()[1:]
                idxs = [int(p.split("/")[0]) - 1 if int(p.split("/")[0]) > 0 else len(verts) + int(p.split("/")[0]) for p in parts]
                if len(idxs) >= 3:
                    faces.append(tuple(idxs))
    me = bpy.data.meshes.new(mesh_name)
    me.from_pydata(verts, [], faces)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    return me

rbase = traj["robot_base"]
ped_h = rbase[2]
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.115, depth=ped_h, location=(rbase[0], rbase[1], ped_h * 0.5))
c1 = bpy.context.object; c1.data.materials.append(pedestal_dark); bpy.ops.object.shade_smooth()
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.19, depth=0.045, location=(rbase[0], rbase[1], 0.0225))
c2 = bpy.context.object; c2.data.materials.append(pedestal_dark); bpy.ops.object.shade_smooth()
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.121, depth=0.014, location=(rbase[0], rbase[1], ped_h - 0.012))
c3 = bpy.context.object; c3.data.materials.append(pedestal_ring); bpy.ops.object.shade_smooth()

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

tracked_bl_objs = {{}}
for oname in traj["tracked_objects"].keys():
    ob = bpy.data.objects.get(oname)
    if ob is None or ob.type != 'MESH':
        continue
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

tbl = traj["primary_table"]
tcx, tcy, _ = tbl["center"]
z_top = float(tbl["z_top"])
bpy.ops.object.light_add(type='AREA', location=(tcx - 0.85, tcy - 1.25, z_top + 1.35))
rim_l = bpy.context.object
if CAM_MODE == "cousin_sweep":
    rim_l.data.energy = 52.0
    rim_l.data.color = (1.0, 0.78, 0.52)
    scene.view_settings.exposure = -0.16
else:
    rim_l.data.energy = 42.0
    rim_l.data.color = (1.0, 0.96, 0.90)
    scene.view_settings.exposure = -0.18
rim_l.data.shape = 'DISK'
rim_l.data.size = 1.4
rim_l.rotation_euler = (Vector((tcx, tcy, z_top + 0.12)) - rim_l.location).to_track_quat('-Z', 'Y').to_euler()

cam_data = bpy.data.cameras.new("CinemaFrankaCam")
cam_data.dof.use_dof = False
cam_obj = bpy.data.objects.new("CinemaFrankaCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

kfs = traj["keyframes"]
b_start = Vector(kfs[0][BOTTLE_NAME]["pos"])
b_end = Vector(kfs[-1][BOTTLE_NAME]["pos"])
mid_pt = (b_start + b_end) * 0.5

n_seq = len(FRAME_INDICES)
for seq_i, kf_i in enumerate(FRAME_INDICES):
    snap = kfs[kf_i]
    for bname, emp in link_empties.items():
        if bname in snap:
            emp.location = Vector(snap[bname]["pos"])
            emp.rotation_quaternion = Quaternion(snap[bname]["quat"])
    for oname, ob in tracked_bl_objs.items():
        if oname in snap:
            ob.location = Vector(snap[oname]["pos"])
            ob.rotation_quaternion = Quaternion(snap[oname]["quat"])

    u = seq_i / max(1, n_seq - 1)
    s = 0.5 - 0.5 * math.cos(math.pi * u)

    if CAM_MODE == "macro_tabletop":
        cam_data.lens = 38.0
        cam_p0 = Vector((mid_pt.x - 0.58, mid_pt.y - 0.72, z_top + 0.44))
        cam_p1 = Vector((mid_pt.x - 0.36, mid_pt.y - 0.76, z_top + 0.38))
        cam_obj.location = cam_p0.lerp(cam_p1, s)
        b_now = Vector(snap[BOTTLE_NAME]["pos"])
        ee_now = Vector(snap["_grasp_site"]["pos"])
        focus_now = Vector((
            mid_pt.x * 0.55 + b_now.x * 0.45,
            mid_pt.y * 0.55 + b_now.y * 0.45,
            z_top + 0.16 + max(0.0, (b_now.z - z_top - 0.07)) * 0.55 + max(0.0, (ee_now.z - z_top - 0.18)) * 0.22,
        ))
        cam_obj.rotation_euler = (focus_now - cam_obj.location).to_track_quat('-Z', 'Y').to_euler()
    else:
        cam_data.lens = 28.0
        cam_p0 = Vector((-1.08, -1.32, z_top + 0.88))
        cam_p1 = Vector((-0.62, -1.56, z_top + 0.78))
        cam_obj.location = cam_p0.lerp(cam_p1, s)
        b_now = Vector(snap[BOTTLE_NAME]["pos"])
        look = Vector((
            0.20 * (1.0 - s) + 0.14 * s + (b_now.x - 0.18) * 0.25,
            -0.16 + (b_now.y + 0.18) * 0.25,
            z_top + 0.24 + max(0.0, (b_now.z - z_top - 0.08)) * 0.30,
        ))
        cam_obj.rotation_euler = (look - cam_obj.location).to_track_quat('-Z', 'Y').to_euler()

    scene.render.filepath = os.path.join(OUT_DIR, f"frame_{{seq_i:04d}}.png")
    bpy.ops.render.render(write_still=True)

print("CINEMA_FRANKA_OK", len(FRAME_INDICES))
'''
    sp = out_dir / "_render_franka_cinema.py"
    sp.write_text(script, encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(blender_exe), "--background", str(blend_path), "--python-exit-code", "1", "--python", str(sp)],
        capture_output=True,
        text=True,
        timeout=1500,
    )
    if proc.returncode != 0 or "CINEMA_FRANKA_OK" not in proc.stdout:
        raise RuntimeError(f"Cinema Franka render failed:\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}")
    print(f"[{cam_mode.upper()}] Rendered {len(frame_indices)} frames in {time.perf_counter() - t0:.1f}s -> {out_dir}", flush=True)


def stage_macro(paths: Dict[str, Path], num_frames: int = 150, samples: int = 16, preview_only: bool = False) -> None:
    bottle, _, _, _ = _find_manip_names(paths["bridge_orig"])
    traj_p = paths["m3_dir"] / "physics_trajectory.json"
    traj = json.loads(traj_p.read_text(encoding="utf-8"))
    kfs = traj["keyframes"]
    n_kfs = len(kfs)
    if preview_only:
        ee_zs = [k["_grasp_site"]["pos"][2] for k in kfs]
        b_zs = [k[bottle]["pos"][2] for k in kfs]
        idxs = [int(np.argmin(ee_zs)), int(np.argmax(b_zs)), n_kfs - 1]
        out_dir = paths["cinema_dir"] / "macro_preview"
    else:
        seg1 = np.linspace(int(n_kfs * 0.10), int(n_kfs * 0.30), 22, endpoint=False)
        seg2 = np.linspace(int(n_kfs * 0.30), int(n_kfs * 0.52), 44, endpoint=False)
        seg3 = np.linspace(int(n_kfs * 0.52), int(n_kfs * 0.76), 34, endpoint=False)
        seg4 = np.linspace(int(n_kfs * 0.76), n_kfs - 1, num_frames - 100)
        idxs = [int(round(x)) for x in np.concatenate([seg1, seg2, seg3, seg4])]
        out_dir = paths["cinema_dir"] / "macro_150f"
    _render_franka_cinema_shot(
        blend_path=paths["blend_orig"],
        traj_json_path=traj_p,
        out_dir=out_dir,
        frame_indices=idxs,
        bottle_name=bottle,
        cam_mode="macro_tabletop",
        samples=samples,
    )


def stage_cousin(paths: Dict[str, Path], num_frames: int = 175, samples: int = 16, preview_only: bool = False) -> None:
    bottle, _, _, _ = _find_manip_names(paths["bridge_orig"])
    cousin_dir = paths["cinema_dir"] / "cousin_transfer_warm"
    cousin_blend = cousin_dir / "scene_cousin_warm.blend"
    traj_c_p = cousin_dir / "physics_trajectory_cousin.json"
    traj_c = json.loads(traj_c_p.read_text(encoding="utf-8"))
    n_kfs = int(traj_c["num_keyframes"])
    if preview_only:
        idxs = [0, n_kfs // 2, n_kfs - 1]
        out_dir = cousin_dir / "cousin_preview"
    else:
        idxs = [int(round(x)) for x in np.linspace(0, n_kfs - 1, num_frames)]
        out_dir = cousin_dir / "cousin_sweep_175f"
    _render_franka_cinema_shot(
        blend_path=cousin_blend,
        traj_json_path=traj_c_p,
        out_dir=out_dir,
        frame_indices=idxs,
        bottle_name=bottle,
        cam_mode="cousin_sweep",
        samples=samples,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Render cinema showcase assets ($0 API cost)")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "outputs/runs/route_a_v2")
    ap.add_argument("--stage", choices=["verify", "orbit", "macro", "cousin"], required=True)
    ap.add_argument("--preview-only", action="store_true")
    ap.add_argument("--samples", type=int, default=16)
    args = ap.parse_args()

    paths = _resolve_paths(args.run_dir)
    if args.stage == "verify":
        stage_verify(paths)
    elif args.stage == "orbit":
        stage_orbit(paths, num_frames=75, samples=max(16, args.samples), preview_only=args.preview_only)
    elif args.stage == "macro":
        stage_macro(paths, num_frames=150, samples=args.samples, preview_only=args.preview_only)
    elif args.stage == "cousin":
        stage_cousin(paths, num_frames=175, samples=args.samples, preview_only=args.preview_only)


if __name__ == "__main__":
    main()
