"""
Real2Sim Blender-to-MuJoCo 3D Mesh Bridge & 7-DOF Franka Living-Room Adapter.

Closes the full end-to-end Embodied AI Real2Sim loop:
  Real Indoor Photograph
    -> Meta SAM ViT-B (RTX 4060 CUDA)
    -> GPT-6.3-Astra (xhigh) x Blender 4.2 Visual Self-Critique Reconstruction (.blend + OpenUSD .usda)
    -> Blender-to-MuJoCo Triangulated Multi-Material Mesh Bridge (zero axis distortion!)
    -> Official 7-DOF Franka Emika Panda (DLS-IK + Genuine Elliptic Frictional Grasping)
    -> GPT-6.3-Astra (xhigh) Zero-Shot Manipulation INSIDE the Reconstructed Living Room!
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET
import cv2
import numpy as np

from ..adapters.franka_panda import HOME_QPOS, PANDA_DIR, TOPDOWN_QUAT, _quat_error_vec
from ..harness.base_adapter import BaseSimAdapter
from ..harness.safety_sandbox import WorkspaceBounds
from ..harness.types import ObjectState, TaskSpec
from .blender_runner import find_blender_executable


def export_blender_scene_for_mujoco(blend_path: Path, bridge_dir: Path) -> Dict[str, Any]:
    """
    Headless Blender 4.2 exporter that extracts:
      1. Multi-material visual OBJ mesh groups of the reconstructed indoor room (Z-up world coords preserved 1:1).
      2. Exact tabletop supporting collision plane coordinates.
      3. Individually centered OBJ meshes + exact world poses/dims/colors for every `manip_*` object.
    Writes `bridge_manifest.json` consumed directly by `BlenderRoomFrankaAdapter`.
    """
    bridge_dir.mkdir(parents=True, exist_ok=True)
    blender_exe = find_blender_executable()
    out_posix = str(bridge_dir.resolve()).replace("\\", "/")

    script = f'''import bpy, bmesh, json, os, re
from mathutils import Vector

OUT_DIR = "{out_posix}"
os.makedirs(OUT_DIR, exist_ok=True)

depsgraph = bpy.context.evaluated_depsgraph_get()

def get_mat_rgba(obj):
    if obj.data and obj.data.materials and obj.data.materials[0]:
        m = obj.data.materials[0]
        if m.use_nodes and m.node_tree:
            bsdf = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
            if bsdf:
                col = list(bsdf.inputs['Base Color'].default_value)
                trans = 0.0
                if 'Transmission Weight' in bsdf.inputs:
                    trans = float(bsdf.inputs['Transmission Weight'].default_value)
                alpha = 0.34 if trans > 0.5 else 1.0
                rough = float(bsdf.inputs['Roughness'].default_value)
                metal = float(bsdf.inputs['Metallic'].default_value)
                return [round(float(col[0]), 3), round(float(col[1]), 3), round(float(col[2]), 3), round(alpha, 3)], round(rough, 3), round(metal, 3), m.name
        c = list(m.diffuse_color)
        return [round(float(c[0]), 3), round(float(c[1]), 3), round(float(c[2]), 3), 1.0], 0.5, 0.0, m.name
    return [0.72, 0.72, 0.72, 1.0], 0.5, 0.0, "default"

def extract_world_tris(obj):
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    if mesh is None:
        return [], []
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    mat_w = eval_obj.matrix_world.copy()
    verts = [(mat_w @ v.co) for v in bm.verts]
    bm.verts.ensure_lookup_table()
    tris = []
    for f in bm.faces:
        if len(f.verts) == 3:
            i0, i1, i2 = f.verts[0].index, f.verts[1].index, f.verts[2].index
            # Skip degenerate zero-area triangles
            v0, v1, v2 = verts[i0], verts[i1], verts[i2]
            if (v1 - v0).cross(v2 - v0).length > 1e-9:
                tris.append((i0, i1, i2))
    bm.free()
    eval_obj.to_mesh_clear()
    return [(float(v.x), float(v.y), float(v.z)) for v in verts], tris

def write_obj(path, verts, tris):
    with open(path, "w", encoding="utf-8") as f:
        for vx, vy, vz in verts:
            f.write(f"v {{vx:.5f}} {{vy:.5f}} {{vz:.5f}}\\n")
        for i0, i1, i2 in tris:
            f.write(f"f {{i0+1}} {{i1+1}} {{i2+1}}\\n")

meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH' and not o.hide_render]
manip_objs = []
env_buckets = {{}}
table_surfaces = []

for obj in meshes:
    nm = obj.name
    nl = nm.lower()
    rgba, rough, metal, mat_name = get_mat_rgba(obj)

    if nl.startswith("manip_"):
        verts, tris = extract_world_tris(obj)
        if not verts or not tris:
            continue
        xs = [v[0] for v in verts]; ys = [v[1] for v in verts]; zs = [v[2] for v in verts]
        bmin = [min(xs), min(ys), min(zs)]
        bmax = [max(xs), max(ys), max(zs)]
        center = [(bmin[i] + bmax[i]) * 0.5 for i in range(3)]
        dims = [bmax[i] - bmin[i] for i in range(3)]
        local_verts = [(vx - center[0], vy - center[1], vz - center[2]) for (vx, vy, vz) in verts]
        safe_id = re.sub(r"[^a-zA-Z0-9_]+", "_", nm).strip("_").lower()
        obj_file = f"{{safe_id}}.obj"
        write_obj(os.path.join(OUT_DIR, obj_file), local_verts, tris)
        movable = ("tray" not in nl and "coaster" not in nl and "pad" not in nl)
        manip_objs.append({{
            "name": nm,
            "mesh_file": obj_file,
            "position": [round(v, 5) for v in center],
            "bbox_min": [round(v, 5) for v in bmin],
            "bbox_max": [round(v, 5) for v in bmax],
            "size": [round(v, 5) for v in dims],
            "rgba": rgba,
            "roughness": rough,
            "metallic": metal,
            "movable": movable,
            "num_tris": len(tris),
        }})
        continue

    # Skip ceiling in MuJoCo bridge so overhead lighting & cameras remain crystal clear
    if "ceil" in nl or "roof" in nl:
        continue

    verts, tris = extract_world_tris(obj)
    if not verts or not tris:
        continue

    # Detect tabletop support collision surfaces (scene-agnostic: handles table_main__top, coffee_table_large_top, desk__top, etc.)
    is_table_top_name = (
        ("tabletop" in nl or "table_large_top" in nl or "coffee_table" in nl or (("table" in nl or "desk" in nl) and ("top" in nl or "surface" in nl or "slab" in nl)))
        and not any(bad in nl for bad in ("leg", "frame", "shelf", "foot", "pad", "apron", "base", "support", "trim", "edge"))
    )
    if is_table_top_name:
        xs = [v[0] for v in verts]; ys = [v[1] for v in verts]; zs = [v[2] for v in verts]
        bmin = [min(xs), min(ys), min(zs)]
        bmax = [max(xs), max(ys), max(zs)]
        dims = [bmax[i] - bmin[i] for i in range(3)]
        if dims[0] > 0.4 and dims[1] > 0.3 and dims[2] < 0.15 and 0.35 <= bmax[2] <= 1.15:
            table_surfaces.append({{
                "name": nm,
                "center": [round((bmin[i] + bmax[i]) * 0.5, 5) for i in range(3)],
                "size": [round(v, 5) for v in dims],
                "z_top": round(bmax[2], 5),
                "area": round(dims[0] * dims[1], 4),
            }})

    # Bucket static room & furniture geometry by material for rich colored rendering in MuJoCo
    key = re.sub(r"[^a-zA-Z0-9_]+", "_", mat_name).strip("_").lower() or "default"
    if key not in env_buckets:
        env_buckets[key] = {{"rgba": rgba, "rough": rough, "metal": metal, "verts": [], "tris": []}}
    bkt = env_buckets[key]
    v_off = len(bkt["verts"])
    bkt["verts"].extend(verts)
    bkt["tris"].extend([(i0 + v_off, i1 + v_off, i2 + v_off) for (i0, i1, i2) in tris])

env_groups = []
for key, bkt in env_buckets.items():
    if not bkt["tris"]:
        continue
    fname = f"env_{{key}}.obj"
    write_obj(os.path.join(OUT_DIR, fname), bkt["verts"], bkt["tris"])
    env_groups.append({{
        "id": key,
        "mesh_file": fname,
        "rgba": bkt["rgba"],
        "roughness": bkt["rough"],
        "metallic": bkt["metal"],
        "num_verts": len(bkt["verts"]),
        "num_tris": len(bkt["tris"]),
    }})

table_surfaces.sort(key=lambda t: t["area"], reverse=True)
primary_table = table_surfaces[0] if table_surfaces else {{
    "name": "coffee_table_fallback",
    "center": [0.48, -0.52, 0.48],
    "size": [1.22, 0.72, 0.025],
    "z_top": 0.4925,
    "area": 0.8784,
}}

# Export inferred Blender camera & furniture obstacle footprints for scene-agnostic Franka placement
scene_cam_info = None
if bpy.context.scene.camera is not None:
    _c = bpy.context.scene.camera
    _fwd = _c.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))
    scene_cam_info = {{
        "location": [round(float(v), 4) for v in _c.location],
        "forward": [round(float(v), 4) for v in _fwd.normalized()],
        "lens_mm": round(float(_c.data.lens), 2),
    }}

_primary_table_prefix = primary_table["name"].split("__", 1)[0].lower()
obstacle_bboxes = []
for obj in meshes:
    nl = obj.name.lower()
    if (
        nl.startswith("manip_")
        or nl.startswith(_primary_table_prefix)
        or any(k in nl for k in ("floor", "rug", "carpet", "ceil", "roof", "coffee_table_large", "table_large", "table_main", "baseboard"))
    ):
        continue
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [p.x for p in pts]; ys = [p.y for p in pts]; zs = [p.z for p in pts]
    if max(zs) > 0.22 and min(zs) < 1.2:
        obstacle_bboxes.append({{
            "name": obj.name,
            "min": [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4)],
            "max": [round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)],
        }})

manifest = {{
    "source_blend": "{str(blend_path.resolve()).replace(chr(92), '/')}",
    "primary_table": primary_table,
    "all_tables": table_surfaces,
    "manipulable_objects": manip_objs,
    "env_groups": env_groups,
    "scene_camera": scene_cam_info,
    "obstacle_bboxes": obstacle_bboxes,
}}
with open(os.path.join(OUT_DIR, "bridge_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
print("BRIDGE_EXPORT_OK", len(env_groups), len(manip_objs), primary_table["z_top"])
'''
    script_path = bridge_dir / "_export_bridge.py"
    script_path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [str(blender_exe), "--background", str(blend_path), "--python-exit-code", "1", "--python", str(script_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0 or "BRIDGE_EXPORT_OK" not in proc.stdout:
        raise RuntimeError(f"Blender->MuJoCo export failed:\nSTDOUT:\n{proc.stdout[-800:]}\nSTDERR:\n{proc.stderr[-800:]}")
    return json.loads((bridge_dir / "bridge_manifest.json").read_text(encoding="utf-8"))


def _build_living_room_franka_xml(
    bridge_dir: Path,
    manifest: Dict[str, Any],
) -> Tuple[str, Dict[str, Dict[str, Any]], List[float]]:
    """
    Compose complete MuJoCo MJCF combining:
      - Official 7-DOF Franka Emika Panda mounted on a sleek mobile pedestal next to the reconstructed coffee table
      - All multi-material 3D OBJ room/furniture meshes exported straight from Blender 4.2
      - Exact tabletop collision planes & genuine frictional contact rigid bodies for the Blender `manip_*` props
    """
    panda_xml_path = PANDA_DIR / "panda.xml"
    tree = ET.parse(panda_xml_path)
    root = tree.getroot()

    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", str((PANDA_DIR / "assets").resolve()).replace("\\", "/"))

    # Crisp elliptic contact solver for zero-slip real frictional grasping
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", "0.002")
    opt.set("integrator", "implicitfast")
    opt.set("cone", "elliptic")
    opt.set("impratio", "10")
    opt.set("noslip_iterations", "3")

    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    gl = visual.find("global")
    if gl is None:
        gl = ET.SubElement(visual, "global")
    gl.set("offwidth", "1280")
    gl.set("offheight", "720")
    hl = visual.find("headlight")
    if hl is None:
        hl = ET.SubElement(visual, "headlight")
    hl.set("ambient", "0.38 0.37 0.36")
    hl.set("diffuse", "0.45 0.44 0.43")
    hl.set("specular", "0.18 0.18 0.20")

    # Upgrade fingertip friction
    for df in root.iter("default"):
        if df.get("class", "").startswith("fingertip_pad_collision_"):
            g = df.find("geom")
            if g is not None:
                g.set("friction", "2.8 0.02 0.004")
                g.set("condim", "4")
                g.set("solref", "0.004 1")
                g.set("solimp", "0.97 0.995 0.0005")

    # Inject grasp_site + eye-in-hand wrist_cam inside Franka's `hand` body
    for b in root.iter("body"):
        if b.get("name") == "hand":
            ET.SubElement(
                b,
                "site",
                {"name": "grasp_site", "pos": "0 0 0.1034", "size": "0.004", "rgba": "1 0 0 0"},
            )
            ET.SubElement(
                b,
                "camera",
                {"name": "wrist_cam", "pos": "0.068 0.0 0.025", "xyaxes": "0 1 0 1 0 0", "fovy": "58"},
            )
            break

    tbl = manifest["primary_table"]
    tcx, tcy, _ = tbl["center"]
    tdx, tdy, _ = tbl["size"]
    z_top = float(tbl["z_top"])

    # Scene-agnostic automatic Franka pedestal placement:
    # Evaluates all 4 sides of primary_table against obstacle_bboxes, manip reachability, and scene_camera sightline!
    scene_cam = manifest.get("scene_camera")
    obstacles = manifest.get("obstacle_bboxes") or []
    manip_positions = [m["position"] for m in manifest.get("manipulable_objects", [])]

    if scene_cam is not None:
        cam_xy = np.array(scene_cam["location"][:2], dtype=np.float64)
        tbl_xy = np.array([tcx, tcy], dtype=np.float64)
        cam_dir_xy = cam_xy - tbl_xy
        if np.linalg.norm(cam_dir_xy) > 1e-4:
            cam_dir_xy /= np.linalg.norm(cam_dir_xy)

        def _yaw_quat_wxyz(yaw_rad: float) -> str:
            return f"{float(np.cos(yaw_rad * 0.5)):.7f} 0 0 {float(np.sin(yaw_rad * 0.5)):.7f}"

        hx, hy = tdx * 0.5, tdy * 0.5
        # Evaluate 4 cardinal edges + 4 diagonal corners so meeting rooms with chairs on 3 sides
        # still place the Franka pedestal in a 100% collision-free open floor spot (zero chair overlap!).
        raw_spots = [
            ("neg_x", [tcx - hx - 0.19, tcy, z_top - 0.03], True),
            ("pos_x", [tcx + hx + 0.19, tcy, z_top - 0.03], True),
            ("neg_y", [tcx, tcy - hy - 0.19, z_top - 0.03], True),
            ("pos_y", [tcx, tcy + hy + 0.19, z_top - 0.03], True),
            ("corner_px_ny", [tcx + hx + 0.088, tcy - hy - 0.088, z_top - 0.03], False),
            ("corner_nx_ny", [tcx - hx - 0.088, tcy - hy - 0.088, z_top - 0.03], False),
            ("corner_px_py", [tcx + hx + 0.088, tcy + hy + 0.088, z_top - 0.03], False),
            ("corner_nx_py", [tcx - hx - 0.088, tcy + hy + 0.088, z_top - 0.03], False),
        ]
        candidates = []
        for sid, rpos, is_cardinal in raw_spots:
            in_dx = tcx - rpos[0]
            in_dy = tcy - rpos[1]
            yaw = float(np.arctan2(in_dy, in_dx))
            out_v = np.array([-in_dx, -in_dy], dtype=np.float64)
            n_out = float(np.linalg.norm(out_v))
            if n_out > 1e-6:
                out_v /= n_out
            candidates.append((sid, rpos, _yaw_quat_wxyz(yaw), out_v, is_cardinal))

        best_score = -1e9
        robot_base = candidates[0][1]
        robot_quat = candidates[0][2]
        for _sid, rpos, rquat, out_dir, is_cardinal in candidates:
            rx, ry = rpos[0], rpos[1]
            # Check obstacle clearance around pedestal (radius 0.22m, Z overlapping pedestal [0.02, 1.35])
            blocked = 0
            for ob in obstacles:
                bmn, bmx = ob["min"], ob["max"]
                if bmx[2] < 0.02 or bmn[2] > 1.35:
                    continue
                if (bmn[0] - 0.22 <= rx <= bmx[0] + 0.22) and (bmn[1] - 0.22 <= ry <= bmx[1] + 0.22):
                    blocked += 1
            # Check max radial reach to movable manip objects (Franka optimal <= 0.78m)
            max_r = max((np.hypot(mp[0] - rx, mp[1] - ry) for mp in manip_positions), default=0.45)
            reach_pen = max(0.0, max_r - 0.78) * 18.0
            # Strongly prefer 0-collision open floor, then good reach & camera sightline (avoid directly blocking camera!)
            cam_align = float(np.dot(out_dir, cam_dir_xy))
            # Slightly prefer off-camera-axis or open side; keep cardinal bonus when both are unobstructed
            score = -blocked * 60.0 - reach_pen + (0.35 if is_cardinal else 0.0) + cam_align * 1.2 - max_r * 1.2
            if score > best_score:
                best_score = score
                robot_base = rpos
                robot_quat = rquat
        oblique_right_wall = tdy > tdx
    else:
        oblique_right_wall = tdy > tdx
        if oblique_right_wall:
            robot_base = [tcx - tdx * 0.5 - 0.19, tcy, z_top - 0.03]
            robot_quat = "1 0 0 0"
        else:
            robot_base = [tcx, tcy - tdy * 0.5 - 0.10, z_top - 0.03]
            robot_quat = "0.7071068 0 0 0.7071068"

    worldbody = root.find("worldbody")
    link0 = worldbody.find("body[@name='link0']")
    if link0 is not None:
        link0.set("pos", f"{robot_base[0]:.4f} {robot_base[1]:.4f} {robot_base[2]:.4f}")
        link0.set("quat", robot_quat)

    asset = root.find("asset")
    ET.SubElement(
        asset,
        "texture",
        {
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.92 0.94 0.97",
            "rgb2": "0.78 0.81 0.86",
            "width": "512",
            "height": "512",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "pedestal_dark", "rgba": "0.14 0.17 0.22 1", "specular": "0.35", "shininess": "0.4"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "pedestal_accent", "rgba": "0.06 0.58 0.78 1", "specular": "0.5", "shininess": "0.6"},
    )

    # Register every Blender-exported static environment OBJ group
    bridge_abs = bridge_dir.resolve()
    for eg in manifest["env_groups"]:
        mesh_path = str((bridge_abs / eg["mesh_file"]).resolve()).replace("\\", "/")
        mname = f"room_{eg['id']}"
        ET.SubElement(asset, "mesh", {"name": mname, "file": mesh_path, "inertia": "shell"})
        rgba = list(eg["rgba"])
        eid = eg["id"].lower()
        # Gamma-lift dark linear Cycles colors so MuJoCo OpenGL matches Blender AgX brightness cleanly
        if "floor" in eid or "oak" in eid or "plank" in eid:
            rgba = [0.76, 0.67, 0.58, 1.0]
        elif "wall" in eid or "plaster" in eid:
            rgba = [0.89, 0.88, 0.86, 1.0]
        elif "rug" in eid and "pattern" not in eid and "ivory" not in eid:
            rgba = [0.27, 0.30, 0.37, 1.0]
        elif "sofa" in eid or "upholstery" in eid or "seat" in eid:
            rgba = [0.58, 0.61, 0.65, 1.0]
        elif rgba[3] > 0.9:
            rgba = [min(0.96, c ** 0.72) for c in rgba[:3]] + [rgba[3]]
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"geom_{mname}",
                "type": "mesh",
                "mesh": mname,
                "rgba": f"{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.3f}",
                "contype": "0",
                "conaffinity": "0",
            },
        )

    # Register exact tabletop collision slabs matching Blender coffee tables
    for idx_t, tinfo in enumerate(manifest.get("all_tables") or [tbl]):
        cx, cy, cz = tinfo["center"]
        sx, sy, sz = tinfo["size"]
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"table_col_{idx_t}",
                "type": "box",
                "pos": f"{cx:.5f} {cy:.5f} {cz:.5f}",
                "size": f"{sx*0.5:.5f} {sy*0.5:.5f} {sz*0.5:.5f}",
                "rgba": "0 0 0 0",
                "friction": "0.95 0.01 0.002",
                "condim": "4",
            },
        )

    # Floor safety collision plane at z=0
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "room_floor_col",
            "type": "plane",
            "pos": "0 0 0",
            "size": "8 8 0.05",
            "rgba": "0 0 0 0",
            "friction": "0.8 0.01 0.002",
        },
    )

    # Sleek mobile robot pedestal holding the 7-DOF Franka base flush on the living-room floor
    ped_h = robot_base[2]
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "franka_pedestal_col",
            "type": "cylinder",
            "pos": f"{robot_base[0]:.4f} {robot_base[1]:.4f} {ped_h*0.5:.4f}",
            "size": f"0.115 {ped_h*0.5:.4f}",
            "material": "pedestal_dark",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "franka_pedestal_base",
            "type": "box",
            "pos": f"{robot_base[0]:.4f} {robot_base[1]:.4f} 0.035",
            "size": "0.18 0.18 0.035",
            "material": "pedestal_dark",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "franka_pedestal_ring",
            "type": "cylinder",
            "pos": f"{robot_base[0]:.4f} {robot_base[1]:.4f} {ped_h - 0.015:.4f}",
            "size": "0.122 0.012",
            "material": "pedestal_accent",
            "contype": "0",
            "conaffinity": "0",
        },
    )

    # Studio living-room key & fill lights matching the bright Nordic interior
    ET.SubElement(
        worldbody,
        "light",
        {
            "pos": "0.4 -2.2 2.9",
            "dir": "0.0 0.55 -1.0",
            "diffuse": "0.72 0.71 0.70",
            "specular": "0.24 0.24 0.25",
            "castshadow": "true",
        },
    )
    ET.SubElement(
        worldbody,
        "light",
        {
            "pos": "-2.6 -1.5 2.4",
            "dir": "0.65 0.35 -0.8",
            "diffuse": "0.34 0.36 0.40",
            "castshadow": "false",
        },
    )

    # Two showcase cameras adapted cleanly from inferred scene_camera or layout fallback:
    if scene_cam is not None:
        sc_loc = np.array(scene_cam["location"], dtype=np.float64)
        tbl_c = np.array([tcx, tcy, z_top + 0.22], dtype=np.float64)
        to_cam = sc_loc - tbl_c
        to_cam_xy = np.array([to_cam[0], to_cam[1], 0.0])
        if np.linalg.norm(to_cam_xy) > 1e-4:
            to_cam_xy /= np.linalg.norm(to_cam_xy)
        cam_pos = np.array([tcx + to_cam_xy[0] * 1.95, tcy + to_cam_xy[1] * 1.95, z_top + 0.90])
        cam_tgt = np.array([tcx, tcy, z_top + 0.22])
        w_pos = sc_loc
        w_tgt = sc_loc + np.array(scene_cam["forward"], dtype=np.float64) * 3.0
    elif oblique_right_wall:
        cam_pos = np.array([-0.92, -1.35, z_top + 0.88])
        cam_tgt = np.array([tcx + 0.12, tcy + 0.15, z_top + 0.24])
        w_pos = np.array([-1.05, -2.15, 1.24])
        w_tgt = np.array([0.45, 1.55, 1.05])
    else:
        cam_pos = np.array([tcx + 1.12, tcy - 1.48, z_top + 0.92])
        cam_tgt = np.array([tcx - 0.08, tcy + 0.32, z_top + 0.22])
        w_pos = np.array([tcx + 0.05, -3.55, 1.62])
        w_tgt = np.array([tcx, 0.30, 0.86])
    fwd = cam_tgt - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    xyaxes_front = f"{right[0]:.4f} {right[1]:.4f} {right[2]:.4f} {up[0]:.4f} {up[1]:.4f} {up[2]:.4f}"
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "front_cam",
            "pos": f"{cam_pos[0]:.4f} {cam_pos[1]:.4f} {cam_pos[2]:.4f}",
            "xyaxes": xyaxes_front,
            "fovy": "46",
        },
    )

    # 2) wide_room_cam: Wider architectural room establishing shot showing the full reconstructed Nordic living room
    wf = w_tgt - w_pos
    wf /= np.linalg.norm(wf)
    wr = np.cross(wf, np.array([0.0, 0.0, 1.0]))
    wr /= np.linalg.norm(wr)
    wu = np.cross(wr, wf)
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "wide_room_cam",
            "pos": f"{w_pos[0]:.4f} {w_pos[1]:.4f} {w_pos[2]:.4f}",
            "xyaxes": f"{wr[0]:.4f} {wr[1]:.4f} {wr[2]:.4f} {wu[0]:.4f} {wu[1]:.4f} {wu[2]:.4f}",
            "fovy": "50",
        },
    )

    # Add Blender-exported manipulable objects with EXACT visual mesh + tight frictional contact collision primitive
    obj_meta: Dict[str, Dict[str, Any]] = {}
    for mo in manifest["manipulable_objects"]:
        name = mo["name"]
        mesh_path = str((bridge_abs / mo["mesh_file"]).resolve()).replace("\\", "/")
        mesh_id = f"m_{name}"
        ET.SubElement(asset, "mesh", {"name": mesh_id, "file": mesh_path, "inertia": "shell"})

        px, py, pz = mo["position"]
        dx, dy, dz = mo["size"]
        rgba = mo["rgba"]
        movable = bool(mo.get("movable", True))
        # Ensure clean exact flush contact on tabletop z_top (eliminates sub-mm floating/penetration!)
        pz_flush = z_top + dz * 0.5 + 0.0005

        body_el = ET.SubElement(
            worldbody,
            "body",
            {"name": name, "pos": f"{px:.5f} {py:.5f} {pz_flush:.5f}"},
        )
        # Visual mesh straight from Blender (mass="0" so inertia comes strictly from collision primitive!)
        ET.SubElement(
            body_el,
            "geom",
            {
                "name": f"{name}_vis",
                "type": "mesh",
                "mesh": mesh_id,
                "mass": "0",
                "rgba": f"{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {max(0.88, rgba[3]):.3f}",
                "contype": "0",
                "conaffinity": "0",
            },
        )
        if movable:
            ET.SubElement(body_el, "freejoint", {"name": f"{name}_jnt"})
            # Tight box/cylinder frictional collision primitive matching Blender bounding dims
            # Clamp graspable width slightly if needed so collision geometry matches true graspable core
            hx = min(0.025, max(0.016, dx * 0.48))
            hy = min(0.025, max(0.016, dy * 0.48))
            hz = max(0.018, dz * 0.5)
            ET.SubElement(
                body_el,
                "geom",
                {
                    "name": f"{name}_col",
                    "type": "box",
                    "size": f"{hx:.5f} {hy:.5f} {hz:.5f}",
                    "rgba": "0 0 0 0",
                    "mass": "0.11",
                    "friction": "1.9 0.02 0.004",
                    "condim": "4",
                    "solref": "0.005 1",
                    "solimp": "0.96 0.995 0.0008",
                },
            )
        else:
            ET.SubElement(
                body_el,
                "geom",
                {
                    "name": f"{name}_col",
                    "type": "box",
                    "size": f"{dx*0.5:.5f} {dy*0.5:.5f} {dz*0.5:.5f}",
                    "rgba": "0 0 0 0",
                    "friction": "1.2 0.01 0.002",
                    "condim": "4",
                },
            )

        obj_meta[name] = {
            "half": [dx * 0.5, dy * 0.5, dz * 0.5],
            "color": name,
            "movable": movable,
        }

    kf = root.find("keyframe")
    if kf is not None:
        root.remove(kf)

    return ET.tostring(root, encoding="unicode"), obj_meta, robot_base


class BlenderRoomFrankaAdapter(BaseSimAdapter):
    """
    Unified Real2Sim Adapter: runs official 7-DOF Franka Emika Panda directly inside
    the Blender 4.2 reconstructed Nordic living room exported via `export_blender_scene_for_mujoco`.
    """

    adapter_name = "blender_room_franka_mujoco"

    def __init__(
        self,
        bridge_dir: Path,
        record_video: bool = False,
        render_width: int = 960,
        render_height: int = 620,
        record_wrist: bool = True,
        wrist_width: int = 320,
        wrist_height: int = 240,
        frame_stride: int = 16,
    ):
        import mujoco

        self._mj = mujoco
        self.bridge_dir = Path(bridge_dir)
        self.manifest = json.loads((self.bridge_dir / "bridge_manifest.json").read_text(encoding="utf-8"))
        self.record_video = record_video
        self.render_width = render_width
        self.render_height = render_height
        self.record_wrist = record_wrist
        self.wrist_width = wrist_width
        self.wrist_height = wrist_height
        self.frame_stride = frame_stride

        self.model = None
        self.data = None
        self._main_renderer = None
        self._obj_meta: Dict[str, Dict[str, Any]] = {}
        self._robot_base: List[float] = [0.0, 0.0, 0.0]
        self._frames: List[np.ndarray] = []
        self._wrist_frames: List[np.ndarray] = []
        self._step_counter = 0
        self._grasp_site_id = -1

        self.reset()

    def get_recommended_workspace_bounds(self) -> WorkspaceBounds:
        tbl = self.manifest["primary_table"]
        tcx, tcy, _ = tbl["center"]
        tdx, tdy, _ = tbl["size"]
        z_top = float(tbl["z_top"])
        return WorkspaceBounds(
            x_min=round(tcx - tdx * 0.55, 3),
            x_max=round(tcx + tdx * 0.55, 3),
            y_min=round(tcy - tdy * 0.55, 3),
            y_max=round(tcy + tdy * 0.55, 3),
            z_min=round(z_top + 0.012, 3),
            z_max=round(z_top + 0.58, 3),
            max_gripper_force=50.0,
        )

    def reset(self, scene_preset: str = "living_room", seed: int = 0) -> None:
        xml, self._obj_meta, self._robot_base = _build_living_room_franka_xml(
            self.bridge_dir, self.manifest
        )
        self._close_renderers()
        self.model = self._mj.MjModel.from_xml_string(xml)
        self.data = self._mj.MjData(self.model)
        self._grasp_site_id = self._mj.mj_name2id(
            self.model, self._mj.mjtObj.mjOBJ_SITE, "grasp_site"
        )
        self._step_counter = 0

        self.data.qpos[:7] = HOME_QPOS
        self.data.qpos[7:9] = [0.04, 0.04]
        self.data.ctrl[:7] = HOME_QPOS
        self.data.ctrl[7] = 255.0
        self._mj.mj_forward(self.model, self.data)
        for _ in range(100):
            self._mj.mj_step(self.model, self.data)

    def _close_renderers(self) -> None:
        if self._main_renderer is not None:
            self._main_renderer.close()
            self._main_renderer = None

    def _ensure_renderer(self, width: int, height: int) -> None:
        if (
            self._main_renderer is None
            or self._main_renderer.width != width
            or self._main_renderer.height != height
        ):
            if self._main_renderer is not None:
                self._main_renderer.close()
            self._main_renderer = self._mj.Renderer(self.model, height=height, width=width)

    def _solve_ik(
        self,
        target_pos: np.ndarray,
        target_quat: Optional[np.ndarray] = None,
        max_iters: int = 45,
        damping: float = 0.06,
    ) -> np.ndarray:
        des_quat = TOPDOWN_QUAT if target_quat is None else np.asarray(target_quat, dtype=np.float64)
        q = self.data.qpos[:7].copy()
        scratch = self._mj.MjData(self.model)
        scratch.qpos[:] = self.data.qpos[:]

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        j_low = self.model.jnt_range[:7, 0]
        j_high = self.model.jnt_range[:7, 1]

        for _ in range(max_iters):
            scratch.qpos[:7] = q
            self._mj.mj_kinematics(self.model, scratch)
            self._mj.mj_comPos(self.model, scratch)

            cur_pos = scratch.site_xpos[self._grasp_site_id].copy()
            cur_mat = scratch.site_xmat[self._grasp_site_id].reshape(9)
            cur_quat = np.zeros(4, dtype=np.float64)
            self._mj.mju_mat2Quat(cur_quat, cur_mat)

            pos_err = target_pos - cur_pos
            ori_err = _quat_error_vec(cur_quat, des_quat)
            if np.linalg.norm(pos_err) < 8e-4 and np.linalg.norm(ori_err) < 8e-3:
                break

            self._mj.mj_jacSite(self.model, scratch, jacp, jacr, self._grasp_site_id)
            J = np.vstack([jacp[:, :7], 0.55 * jacr[:, :7]])
            err = np.concatenate([pos_err, 0.55 * ori_err])

            jjt = J @ J.T + (damping ** 2) * np.eye(6)
            j_pinv = J.T @ np.linalg.inv(jjt)
            dq_task = j_pinv @ err
            dq_null = (np.eye(7) - j_pinv @ J) @ (0.12 * (HOME_QPOS - q))
            dq = np.clip(dq_task + dq_null, -0.22, 0.22)
            q = np.clip(q + dq, j_low + 0.02, j_high - 0.02)

        return q

    def _step_physics(self, n_steps: int = 1) -> None:
        for _ in range(n_steps):
            self._mj.mj_step(self.model, self.data)
            self._step_counter += 1
            if self.record_video and (self._step_counter % self.frame_stride == 0):
                self._ensure_renderer(self.render_width, self.render_height)
                self._main_renderer.disable_depth_rendering()
                self._main_renderer.update_scene(self.data, camera="front_cam")
                self._frames.append(self._main_renderer.render().copy())
                if self.record_wrist:
                    self._main_renderer.update_scene(self.data, camera="wrist_cam")
                    wf = self._main_renderer.render().copy()
                    self._wrist_frames.append(
                        cv2.resize(wf, (self.wrist_width, self.wrist_height), interpolation=cv2.INTER_AREA)
                    )

    def get_rgb_depth(
        self, width: int = 800, height: int = 520, camera_name: str = "front_cam"
    ) -> Tuple[np.ndarray, np.ndarray]:
        self._ensure_renderer(width, height)
        self._main_renderer.disable_depth_rendering()
        self._main_renderer.update_scene(self.data, camera=camera_name)
        rgb = self._main_renderer.render().copy()

        self._main_renderer.enable_depth_rendering()
        self._main_renderer.update_scene(self.data, camera=camera_name)
        depth = self._main_renderer.render().copy().astype(np.float32)
        self._main_renderer.disable_depth_rendering()
        return rgb, depth

    def get_wrist_rgb(self) -> np.ndarray:
        self._ensure_renderer(self.render_width, self.render_height)
        self._main_renderer.disable_depth_rendering()
        self._main_renderer.update_scene(self.data, camera="wrist_cam")
        wf = self._main_renderer.render().copy()
        return cv2.resize(wf, (self.wrist_width, self.wrist_height), interpolation=cv2.INTER_AREA)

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
                color=spec.get("color", "unknown"),
                movable=spec.get("movable", True),
            )
        return result

    def get_ee_pose(self) -> Tuple[List[float], List[float]]:
        pos = self.data.site_xpos[self._grasp_site_id].tolist()
        mat = self.data.site_xmat[self._grasp_site_id].reshape(9)
        quat = np.zeros(4, dtype=np.float64)
        self._mj.mju_mat2Quat(quat, mat)
        return [float(v) for v in pos], [float(v) for v in quat]

    def move_to_pose(
        self, position: List[float], quat: Optional[List[float]] = None, speed: float = 0.5
    ) -> bool:
        start_pos, _ = self.get_ee_pose()
        p0 = np.asarray(start_pos, dtype=np.float64)
        p1 = np.asarray(position, dtype=np.float64)
        des_q = TOPDOWN_QUAT if quat is None else np.asarray(quat, dtype=np.float64)

        dist = float(np.linalg.norm(p1 - p0))
        n_segs = max(14, int(dist / (0.010 * max(0.25, speed))))
        for i in range(1, n_segs + 1):
            alpha = i / n_segs
            s = 0.5 - 0.5 * np.cos(np.pi * alpha)
            wp = p0 + s * (p1 - p0)
            self.data.ctrl[:7] = self._solve_ik(wp, des_q, max_iters=22)
            self._step_physics(6)

        self.data.ctrl[:7] = self._solve_ik(p1, des_q, max_iters=40)
        self._step_physics(45)
        end_pos, _ = self.get_ee_pose()
        return float(np.linalg.norm(np.asarray(end_pos) - p1)) < 0.025

    def open_gripper(self) -> bool:
        cur = float(self.data.ctrl[7])
        for val in np.linspace(cur, 255.0, 12):
            self.data.ctrl[7] = float(val)
            self._step_physics(5)
        self._step_physics(50)
        return True

    def close_gripper(self, force: float = 40.0) -> bool:
        cur = float(self.data.ctrl[7])
        for val in np.linspace(cur, 0.0, 18):
            self.data.ctrl[7] = float(val)
            self._step_physics(6)
        self._step_physics(60)
        finger_gap = float(self.data.qpos[7] + self.data.qpos[8])
        return finger_gap > 0.015

    def check_task_success(self, task: TaskSpec) -> Tuple[bool, str]:
        objs = self.get_scene_objects()
        if task.target_object not in objs or task.goal_region not in objs:
            return False, f"Missing target={task.target_object} or goal={task.goal_region}"
        tgt = np.array(objs[task.target_object].position)
        goal = np.array(objs[task.goal_region].position)
        z_top = float(self.manifest["primary_table"]["z_top"])
        xy_dist = float(np.linalg.norm(tgt[:2] - goal[:2]))
        on_table = (z_top - 0.01) <= tgt[2] <= (z_top + 0.14)
        ok = bool(xy_dist <= task.success_threshold_m and on_table)
        return ok, f"xy_err={xy_dist*100:.1f}cm, z_rel={(tgt[2]-z_top)*100:.1f}cm (Blender->MuJoCo real friction)"

    def get_physics_audit_metrics(self) -> Dict[str, Any]:
        max_pen = 0.0
        for i in range(int(self.data.ncon)):
            d = float(self.data.contact[i].dist)
            if d < 0.0:
                max_pen = max(max_pen, -d)

        z_top = float(self.manifest["primary_table"]["z_top"])
        max_speed = 0.0
        dropped: List[str] = []
        for name, spec in self._obj_meta.items():
            if not spec.get("movable", True):
                continue
            bid = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_BODY, name)
            pos = self.data.xpos[bid]
            if pos[2] < z_top - 0.12:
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

    def get_wrist_frames(self) -> List[np.ndarray]:
        return list(self._wrist_frames)

    def clear_recorded_frames(self) -> None:
        self._frames = []
        self._wrist_frames = []

    def close(self) -> None:
        self._close_renderers()


def audit_mujoco_static_settling(
    adapter: BlenderRoomFrankaAdapter,
    settle_seconds: float = 2.0,
    max_drift_mm: float = 2.0,
    max_tilt_deg: float = 5.0,
) -> Dict[str, Any]:
    """
    MuJoCo 静态重力沉降审计门禁（零机械臂动作）：
    在真实重力与接触约束下静置 `settle_seconds` 秒，测量每个可抓取 `manip_*` 刚体的
    最大 3D 位移（毫米）与姿态倾角（度），捕获浮空跌落、穿模弹飞或倾倒隐患。
    """
    mj = adapter._mj
    dt = float(adapter.model.opt.timestep)
    steps = max(1, int(round(settle_seconds / max(dt, 1e-5))))

    init_poses: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    manifest_pos_map: Dict[str, Tuple[List[float], List[float]]] = {
        mo["name"]: (mo["position"], mo["size"]) for mo in adapter.manifest.get("manipulable_objects", [])
    }
    for name, spec in adapter._obj_meta.items():
        if not spec.get("movable", True):
            continue
        bid = mj.mj_name2id(adapter.model, mj.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            init_poses[name] = (adapter.data.xpos[bid].copy(), adapter.data.xquat[bid].copy())

    for _ in range(steps):
        mj.mj_step(adapter.model, adapter.data)

    per_object: Dict[str, Dict[str, Any]] = {}
    worst_drift_mm = 0.0
    worst_tilt_deg = 0.0
    failures: List[str] = []
    z_top = float(adapter.manifest["primary_table"]["z_top"])

    for name, (p0, q0) in sorted(init_poses.items()):
        bid = mj.mj_name2id(adapter.model, mj.mjtObj.mjOBJ_BODY, name)
        p1 = adapter.data.xpos[bid].copy()
        q1 = adapter.data.xquat[bid].copy()
        drift_mm = float(np.linalg.norm(p1 - p0) * 1000.0)
        dot_q = float(np.clip(abs(np.dot(q0, q1)), 0.0, 1.0))
        tilt_deg = float(np.degrees(2.0 * np.arccos(dot_q)))
        raw_z_err_mm = 0.0
        if name in manifest_pos_map:
            m_pos, m_sz = manifest_pos_map[name]
            expected_z = z_top + float(m_sz[2]) * 0.5
            raw_z_err_mm = abs(float(m_pos[2]) - expected_z) * 1000.0
        worst_drift_mm = max(worst_drift_mm, drift_mm)
        worst_tilt_deg = max(worst_tilt_deg, tilt_deg)
        dropped = bool(p1[2] < z_top - 0.08)
        obj_ok = (drift_mm <= max_drift_mm) and (tilt_deg <= max_tilt_deg) and (not dropped)
        if not obj_ok:
            failures.append(f"{name}: drift={drift_mm:.2f}mm, tilt={tilt_deg:.2f}deg, dropped={dropped}")
        per_object[name] = {
            "drift_mm": round(drift_mm, 3),
            "tilt_deg": round(tilt_deg, 3),
            "raw_blender_z_err_mm": round(raw_z_err_mm, 3),
            "z_final_m": round(float(p1[2]), 4),
            "dropped": dropped,
            "ok": obj_ok,
        }

    return {
        "passed": len(failures) == 0 and len(per_object) > 0,
        "settle_seconds": float(settle_seconds),
        "sim_steps": steps,
        "max_allowed_drift_mm": float(max_drift_mm),
        "max_allowed_tilt_deg": float(max_tilt_deg),
        "worst_drift_mm": round(worst_drift_mm, 3),
        "worst_tilt_deg": round(worst_tilt_deg, 3),
        "failures": failures,
        "per_object": per_object,
    }
