"""
真实 Blender-MCP (ahujasid/blender-mcp v2.9) 本地桥接客户端、AST 安全门禁、
BVHTree 3D 穿模/支撑审计器与基于真实 RGB-D 的 Z-Depth 残差评测闭环。

设计原则：
1. 直接加载安装在 Blender addons 目录下的官方 `blender_mcp_addon.py`，走标准 TCP JSON 协议。
2. 所有 LLM 生成的 `execute_code` 在发往 Blender 之前强制通过静态 AST 安全审计 (`audit_blender_code`)，
   并按序记录到可复现脚本日志，支持 Real2SimLab 风格的离线冻结复现。
3. 提供两大 Harness 核心质检工具：
   - `audit_scene_geometry`: 基于真实三角网格 BVHTree 检测跨物体组 3D 穿模/重叠、穿地、悬空与相机锁定状态；
   - `render_camera_and_depth_audit`: 快速渲染锁定传感器相机视角 RGB + 精确针孔 Z-Depth，
     并与真实传感器深度图逐像素计算厘米级深度误差与按物体归因的深度偏移反馈。
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .blender_runner import audit_blender_code, find_blender_executable


def _find_free_port(preferred: int = 9876) -> int:
    """优先尝试默认 blender-mcp 端口 9876，若被占用则自动分配空闲本地端口。"""
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError("Unable to bind a local TCP port for Blender-MCP.")


def _find_official_addon_path(blender_exe: Path) -> Path:
    """定位官方 ahujasid/blender-mcp 插件脚本位置。"""
    candidates = [
        blender_exe.parent / "4.2" / "scripts" / "addons" / "blender_mcp_addon.py",
        blender_exe.parent / "4.3" / "scripts" / "addons" / "blender_mcp_addon.py",
        Path(os.getenv("BLENDER_MCP_ADDON", "")) if os.getenv("BLENDER_MCP_ADDON") else Path("__none__"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "Official blender_mcp_addon.py not found under Blender addons directory. "
        f"Checked: {[str(c) for c in candidates if str(c) != '__none__']}"
    )


def _build_headless_mcp_host_script(addon_path: Path, host: str, port: int, enable_polyhaven: bool) -> str:
    """生成在 Blender --background 主线程运行官方 BlenderMCPServer 的启动脚本。"""
    addon_dir = str(addon_path.parent.resolve()).replace("\\", "/")
    addon_mod = addon_path.stem
    return f'''# Real2Sim Agent Harness — Headless Host for Official ahujasid/blender-mcp Addon
import bpy
import importlib
import socket
import sys
import threading
import time

ADDON_DIR = "{addon_dir}"
if ADDON_DIR not in sys.path:
    sys.path.insert(0, ADDON_DIR)

# 清空默认立方体/相机，从干净场景启动
bpy.ops.wm.read_factory_settings(use_empty=True)

mod = importlib.import_module("{addon_mod}")

# 在 headless 模式下强制暴露 Poly Haven 免费 CC0 资产能力（不依赖 GUI userpref）
_orig_addon_setting = mod.addon_setting
def _headless_addon_setting(name, default=None):
    if name == "use_polyhaven":
        return {str(bool(enable_polyhaven))}
    return _orig_addon_setting(name, default)

mod.addon_setting = _headless_addon_setting

server = mod.BlenderMCPServer(host="{host}", port={int(port)})
server.running = True
server.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.socket.bind((server.host, server.port))
server.socket.listen(8)
server.server_thread = threading.Thread(target=server._server_loop, args=(server.socket,), daemon=True)
server.server_thread.start()
bpy.types.Scene.blendermcp_server = server

print(f"[BLENDER_MCP_READY] host={{server.host}} port={{server.port}} protocol={{mod.ADDON_PROTOCOL_VERSION}} polyhaven={str(bool(enable_polyhaven))}", flush=True)

try:
    while server.running:
        server._drain_timer()
        time.sleep(0.015)
except KeyboardInterrupt:
    pass
finally:
    server.stop()
    print("[BLENDER_MCP_STOPPED]", flush=True)
'''


class BlenderMCPClient:
    """
    面向官方 ahujasid/blender-mcp TCP 协议的 Python 客户端与 Real2Sim Harness 审计封装。
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 9876, timeout: float = 180.0):
        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)
        self.tool_trace: List[Dict[str, Any]] = []
        self.executed_code_steps: List[Dict[str, Any]] = []
        self._locked_camera_meta: Optional[Dict[str, Any]] = None

    def send_raw_command(self, cmd_type: str, params: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None) -> Dict[str, Any]:
        """发送一条原始 blender-mcp JSON 指令并读取完整 JSON 响应。"""
        payload = {"type": cmd_type, "params": params or {}}
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout or self.timeout)
        try:
            sock.connect((self.host, self.port))
            sock.sendall(data)
            chunks: List[bytes] = []
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                raw = b"".join(chunks)
                try:
                    return json.loads(raw.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
            if not chunks:
                return {"status": "error", "message": "Empty response from Blender-MCP server"}
            return json.loads(b"".join(chunks).decode("utf-8"))
        finally:
            try:
                sock.close()
            except Exception:
                pass

    def _record_trace(self, tool_name: str, args: Dict[str, Any], result: Dict[str, Any], duration_s: float) -> None:
        summary = {
            "tool": tool_name,
            "duration_s": round(duration_s, 3),
            "status": result.get("status", "ok" if "error" not in result else "error"),
            "args_preview": {
                k: (f"<code {len(v)} chars>" if k == "code" and isinstance(v, str) else v)
                for k, v in args.items()
            },
        }
        self.tool_trace.append(summary)

    # ------------------------------------------------------------------
    # 官方 blender-mcp 标准工具封装
    # ------------------------------------------------------------------

    def ping(self) -> bool:
        resp = self.send_raw_command("ping", timeout=5.0)
        return resp.get("status") == "success" and bool((resp.get("result") or {}).get("pong"))

    def get_addon_info(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        resp = self.send_raw_command("get_addon_info", timeout=10.0)
        self._record_trace("get_addon_info", {}, resp, time.perf_counter() - t0)
        return resp

    def get_scene_info(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        resp = self.send_raw_command("get_scene_info", timeout=20.0)
        self._record_trace("get_scene_info", {}, resp, time.perf_counter() - t0)
        return resp

    def get_object_info(self, name: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        resp = self.send_raw_command("get_object_info", {"name": name}, timeout=20.0)
        self._record_trace("get_object_info", {"name": name}, resp, time.perf_counter() - t0)
        return resp

    def list_scene_items(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        resp = self.send_raw_command("list_scene_items", {}, timeout=20.0)
        self._record_trace("list_scene_items", {}, resp, time.perf_counter() - t0)
        return resp

    def search_polyhaven_assets(
        self,
        asset_type: str = "textures",
        query: str = "",
        category: Optional[str] = None,
        limit: int = 8,
    ) -> Dict[str, Any]:
        """通过官方 blender-mcp 在免费 CC0 Poly Haven 资产库搜索 PBR 材质/HDRI/模型。"""
        t0 = time.perf_counter()
        params: Dict[str, Any] = {"asset_type": asset_type, "limit": int(limit)}
        if query:
            params["query"] = query
        if category:
            params["category"] = category
        resp = self.send_raw_command("search_polyhaven_assets", params, timeout=45.0)
        self._record_trace("search_polyhaven_assets", params, resp, time.perf_counter() - t0)
        return resp

    def download_polyhaven_asset(
        self,
        asset_id: str,
        asset_type: str = "textures",
        resolution: str = "1k",
        file_format: Optional[str] = None,
    ) -> Dict[str, Any]:
        """下载并导入 Poly Haven CC0 资产到当前 Blender 场景。"""
        t0 = time.perf_counter()
        params: Dict[str, Any] = {
            "asset_id": asset_id,
            "asset_type": asset_type,
            "resolution": resolution,
        }
        if file_format:
            params["file_format"] = file_format
        resp = self.send_raw_command("download_polyhaven_asset", params, timeout=180.0)
        self._record_trace("download_polyhaven_asset", params, resp, time.perf_counter() - t0)
        if resp.get("status") == "success":
            self.executed_code_steps.append(
                {"kind": "polyhaven_download", "params": params, "result_summary": str(resp.get("result", ""))[:300]}
            )
        return resp

    def set_texture(self, object_name: str, texture_id: str, uv_scale: float = 1.0) -> Dict[str, Any]:
        """为目标物体自动补齐立方体 UV 投影并套用已下载的 Poly Haven PBR 材质。"""
        t0 = time.perf_counter()
        # 先确保程序化网格具有合理的物理尺度 UV，防止 PBR 贴图拉伸模糊
        uv_code = f'''
import bpy, bmesh
obj = bpy.data.objects.get({object_name!r})
if obj and obj.type == 'MESH' and obj.data:
    me = obj.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    bm = bmesh.new()
    bm.from_mesh(me)
    uv_layer = bm.loops.layers.uv.verify()
    s = float({float(uv_scale)})
    mw = obj.matrix_world
    for f in bm.faces:
        n = (mw.to_3x3() @ f.normal).normalized()
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            co = mw @ loop.vert.co
            if az >= ax and az >= ay:
                loop[uv_layer].uv = (co.x * s, co.y * s)
            elif ax >= ay:
                loop[uv_layer].uv = (co.y * s, co.z * s)
            else:
                loop[uv_layer].uv = (co.x * s, co.z * s)
    bm.to_mesh(me)
    bm.free()
    me.update()
'''
        self.send_raw_command("execute_code", {"code": uv_code}, timeout=30.0)
        resp = self.send_raw_command("set_texture", {"object_name": object_name, "texture_id": texture_id}, timeout=45.0)
        self._record_trace("set_texture", {"object_name": object_name, "texture_id": texture_id, "uv_scale": uv_scale}, resp, time.perf_counter() - t0)
        if resp.get("status") == "success":
            self.executed_code_steps.append(
                {"kind": "polyhaven_set_texture", "object_name": object_name, "texture_id": texture_id, "uv_scale": uv_scale}
            )
        return resp

    def import_and_fit_polyhaven_model(
        self,
        asset_id: str,
        target_group_name: str,
        target_center_m: List[float],
        target_size_m: List[float],
        yaw_deg: float = 0.0,
        resolution: str = "1k",
    ) -> Dict[str, Any]:
        """
        下载官方 Poly Haven CC0 3D 模型并按目标 LiDAR 3D 包围盒自动去层级、等比/安全缩放、
        底面归零贴地与规范命名 (`<target_group_name>__part_i`)。
        """
        t0 = time.perf_counter()
        before_resp = self.execute_code(
            'import bpy, json; print("__NAMES__" + json.dumps([o.name for o in bpy.context.scene.objects]))',
            step_label="harness_pre_import_names",
            trusted_harness=True,
        )
        before_names = set(self._extract_tagged_json(before_resp, "__NAMES__") or [])
        dl = self.download_polyhaven_asset(asset_id=asset_id, asset_type="models", resolution=resolution)
        if dl.get("status") != "success":
            return {"status": "error", "stage": "download", "detail": dl}

        fit_code = f'''
import bpy, json, math
from mathutils import Vector, Euler

BEFORE = set({list(before_names)!r})
GRP = {target_group_name!r}
TGT_CTR = Vector({[float(v) for v in target_center_m]!r})
TGT_SZ = Vector({[max(0.02, float(v)) for v in target_size_m]!r})
YAW_RAD = math.radians({float(yaw_deg)})

scene = bpy.context.scene
bpy.context.view_layer.update()
new_objs = [o for o in scene.objects if o.name not in BEFORE]
new_meshes = [o for o in new_objs if o.type == 'MESH' and o.data and len(o.data.polygons) > 0]
if not new_meshes:
    print("__FIT_JSON__" + json.dumps({{"ok": False, "error": "No mesh objects were imported from Poly Haven model."}}))
else:
    # 解除父子层级并保留世界变换，删除空壳 Empty
    for o in new_meshes:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    for o in new_objs:
        if o.type != 'MESH':
            try:
                bpy.data.objects.remove(o, do_unlink=True)
            except Exception:
                pass
    bpy.context.view_layer.update()

    # 计算组合世界包围盒
    pts = [o.matrix_world @ Vector(b) for o in new_meshes for b in o.bound_box]
    bmin = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    bmax = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    cur_sz = Vector((max(1e-4, bmax.x - bmin.x), max(1e-4, bmax.y - bmin.y), max(1e-4, bmax.z - bmin.z)))
    cur_ctr_xy = Vector((0.5 * (bmin.x + bmax.x), 0.5 * (bmin.y + bmax.y), bmin.z))

    # 优先以高度及水平最大边计算稳健等比缩放，避免模型被压扁失真
    s_z = TGT_SZ.z / cur_sz.z
    s_xy = max(TGT_SZ.x, TGT_SZ.y) / max(cur_sz.x, cur_sz.y)
    uni_s = 0.5 * (s_z + s_xy)
    tgt_z_min = TGT_CTR.z - 0.5 * TGT_SZ.z

    # 用临时 pivot 做等比缩放 + 偏航 + 底面对齐
    rot_m = Euler((0.0, 0.0, YAW_RAD), 'XYZ').to_matrix().to_4x4()
    for idx, o in enumerate(new_meshes):
        # 平移到底部中心原点 -> 等比缩放 -> 偏航旋转 -> 平移到目标位置
        o.matrix_world.translation -= cur_ctr_xy
        o.location = (rot_m @ (o.location * uni_s)) + Vector((TGT_CTR.x, TGT_CTR.y, tgt_z_min))
        o.rotation_euler.rotate_axis('Z', YAW_RAD)
        o.scale = o.scale * uni_s
        o.name = f"{{GRP}}__part_{{idx}}" if not GRP.lower().startswith("manip_") else (GRP if len(new_meshes) == 1 else f"{{GRP}}_tmp_{{idx}}")

    # 若目标为 manip_* 单刚体，自动合并为单一网格
    if GRP.lower().startswith("manip_") and len(new_meshes) > 1:
        bpy.ops.object.select_all(action='DESELECT')
        for o in new_meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = new_meshes[0]
        bpy.ops.object.join()
        bpy.context.active_object.name = GRP
        new_meshes = [bpy.context.active_object]

    bpy.context.view_layer.update()
    pts2 = [o.matrix_world @ Vector(b) for o in new_meshes for b in o.bound_box]
    nbmin = [round(min(p[i] for p in pts2), 4) for i in range(3)]
    nbmax = [round(max(p[i] for p in pts2), 4) for i in range(3)]
    print("__FIT_JSON__" + json.dumps({{"ok": True, "group": GRP, "mesh_count": len(new_meshes), "bmin_m": nbmin, "bmax_m": nbmax}}))
'''
        fit_resp = self.execute_code(fit_code, step_label=f"harness_fit_polyhaven_{target_group_name}", trusted_harness=True)
        parsed = self._extract_tagged_json(fit_resp, "__FIT_JSON__") or {"ok": False, "raw": str(fit_resp)}
        self._record_trace("import_and_fit_polyhaven_model", {"asset_id": asset_id, "group": target_group_name}, parsed, time.perf_counter() - t0)
        return parsed

    def save_checkpoint(self, ckpt_path: Path) -> Dict[str, Any]:
        """快速保存当前 Blender 场景快照 (.blend)，用于 Harness 指标退化自动回滚。"""
        ckpt_path = Path(ckpt_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        cp = str(ckpt_path.resolve()).replace("\\", "/")
        resp = self.execute_code(
            f'import bpy, json; bpy.ops.wm.save_as_mainfile(filepath="{cp}"); print("__CKPT__" + json.dumps({{"ok": True, "path": "{cp}"}}))',
            step_label=f"harness_save_ckpt_{ckpt_path.stem}",
            trusted_harness=True,
        )
        return self._extract_tagged_json(resp, "__CKPT__") or {"ok": False, "raw": str(resp)}

    def rollback_checkpoint(self, ckpt_path: Path) -> Dict[str, Any]:
        """将当前 live Blender 会话无损回滚到指定历史最优 `.blend` 快照。"""
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.exists():
            return {"ok": False, "error": f"Checkpoint does not exist: {ckpt_path}"}
        cp = str(ckpt_path.resolve()).replace("\\", "/")
        resp = self.execute_code(
            f'import bpy, json; bpy.ops.wm.open_mainfile(filepath="{cp}"); bpy.context.view_layer.update(); print("__RB__" + json.dumps({{"ok": True, "restored": "{cp}", "objects": len(bpy.context.scene.objects)}}))',
            step_label=f"harness_rollback_{ckpt_path.stem}",
            trusted_harness=True,
        )
        # 回滚后重新应用锁定相机 GPU 渲染参数（保留 RenderCam 校验元数据）
        if self._locked_camera_meta is not None:
            cam = self._locked_camera_meta
            self.execute_code(
                "import bpy; s=bpy.context.scene; s.render.engine='CYCLES'; s.render.use_persistent_data=True",
                step_label="harness_post_rollback_cycles",
                trusted_harness=True,
            )
        return self._extract_tagged_json(resp, "__RB__") or {"ok": False, "raw": str(resp)}

    def execute_code(self, code: str, step_label: str = "", trusted_harness: bool = False) -> Dict[str, Any]:
        """
        向 Blender-MCP 发送 `bpy` 代码执行。
        当 trusted_harness=False（默认，所有 LLM 工具调用）时，强制通过静态 AST 安全检查并记录可复现步骤。
        """
        t0 = time.perf_counter()
        if not trusted_harness:
            ok, errs = audit_blender_code(code)
            if not ok:
                blocked = {
                    "status": "blocked_by_ast_audit",
                    "ast_errors": errs,
                    "message": "Static AST security gate rejected unsafe code before reaching Blender.",
                }
                self._record_trace("execute_code", {"step_label": step_label, "code": code}, blocked, time.perf_counter() - t0)
                return blocked

        resp = self.send_raw_command("execute_code", {"code": code}, timeout=120.0)
        self._record_trace("execute_code", {"step_label": step_label, "code": code}, resp, time.perf_counter() - t0)
        if not trusted_harness and resp.get("status") == "success":
            self.executed_code_steps.append(
                {"kind": "execute_code", "step_label": step_label, "code": code}
            )
        return resp

    # ------------------------------------------------------------------
    # Harness 专属工具：锁定传感器相机、BVHTree 3D 穿模审计、Z-Depth 残差校验
    # ------------------------------------------------------------------

    def setup_locked_sensor_camera(
        self,
        cam_location: List[float],
        cam_rotation_matrix_3x3: List[List[float]],
        rgb_intrinsics: Dict[str, float],
        render_width: int = 640,
        render_height: int = 480,
    ) -> Dict[str, Any]:
        """
        按 RGB-D 传感器真实内参 (fx, fy, cx, cy) 与 RANSAC 地面/墙面对齐外参锁定 RenderCam，
        并配置 RTX 4060 Cycles OPTIX + OpenImageDenoise + AgX 色彩管理。
        """
        fx = float(rgb_intrinsics["fx"])
        cx = float(rgb_intrinsics["cx"])
        cy = float(rgb_intrinsics["cy"])
        sensor_w = 36.0
        lens_mm = fx * sensor_w / float(render_width)
        shift_x = -(cx - render_width * 0.5) / float(render_width)
        shift_y = (cy - render_height * 0.5) / float(render_width)

        self._locked_camera_meta = {
            "location": [float(v) for v in cam_location],
            "rotation_matrix_3x3": [[float(x) for x in row] for row in cam_rotation_matrix_3x3],
            "lens_mm": lens_mm,
            "shift_x": shift_x,
            "shift_y": shift_y,
            "render_width": int(render_width),
            "render_height": int(render_height),
        }

        code = f'''
import bpy, json, math
from mathutils import Matrix, Vector

scene = bpy.context.scene
# 若已有 RenderCam 则更新，否则新建
cam_obj = bpy.data.objects.get("RenderCam")
if cam_obj is None:
    cam_data = bpy.data.cameras.new("RenderCam")
    cam_obj = bpy.data.objects.new("RenderCam", cam_data)
    scene.collection.objects.link(cam_obj)
else:
    cam_data = cam_obj.data

cam_data.type = 'PERSP'
cam_data.sensor_fit = 'HORIZONTAL'
cam_data.sensor_width = {sensor_w}
cam_data.lens = {lens_mm:.6f}
cam_data.shift_x = {shift_x:.6f}
cam_data.shift_y = {shift_y:.6f}
cam_data.clip_start = 0.05
cam_data.clip_end = 50.0

R = Matrix({cam_rotation_matrix_3x3!r})
T = R.to_4x4()
T.translation = Vector({cam_location!r})
cam_obj.matrix_world = T
scene.camera = cam_obj

# 配置 Cycles GPU (RTX 4060 OPTIX -> CUDA -> CPU)
scene.render.engine = 'CYCLES'
scene.cycles.samples = 16
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.03
scene.cycles.use_denoising = True
try:
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
except Exception:
    pass
scene.cycles.max_bounces = 6
scene.cycles.diffuse_bounces = 3
scene.cycles.glossy_bounces = 3
scene.render.use_persistent_data = True

gpu_backend = "CPU"
try:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for backend in ('OPTIX', 'CUDA'):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type != 'CPU']
            if gpus:
                for d in prefs.devices:
                    d.use = (d.type != 'CPU')
                scene.cycles.device = 'GPU'
                gpu_backend = backend
                break
        except Exception:
            continue
except Exception:
    scene.cycles.device = 'CPU'

try:
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Base Contrast'
except Exception:
    scene.view_settings.view_transform = 'Filmic'
scene.view_settings.exposure = 0.0

scene.render.resolution_x = {int(render_width)}
scene.render.resolution_y = {int(render_height)}
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'

if scene.world is None:
    world = bpy.data.worlds.new("IndoorWorld")
    scene.world = world
scene.world.use_nodes = True
bg = scene.world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.72, 0.72, 0.70, 1.0)
    bg.inputs[1].default_value = 0.25

bpy.context.view_layer.update()
print(json.dumps({{"gpu_backend": gpu_backend, "lens_mm": round(cam_data.lens, 3), "cam_loc": [round(v, 4) for v in cam_obj.matrix_world.translation]}}))
'''
        resp = self.execute_code(code, step_label="harness_setup_locked_camera", trusted_harness=True)
        return resp

    def audit_scene_geometry(self, contact_tol_m: float = 0.015) -> Dict[str, Any]:
        """
        核心物理结构门禁：
        1. 使用 Blender `BVHTree.FromBMesh` 做世界坐标系精确三角网格相交检测（跨独立物体组），
           既能精准抓出两张桌子重叠、椅背插穿桌面、桌面物体互相穿插，又不会误报合法藏在桌底且有空气间隙的椅子！
        2. 检测穿地 (`z_min < -0.015m`) 与无支撑悬空 (`z_min > 0.025m`)；
        3. 检测 `RenderCam` 是否被非法篡改。
        """
        t0 = time.perf_counter()
        expected_cam = self._locked_camera_meta
        code = f'''
import bpy, bmesh, json, math
from mathutils import Vector
from mathutils.bvhtree import BVHTree

CONTACT_TOL = {float(contact_tol_m)}
EXPECTED_CAM = {expected_cam!r}

scene = bpy.context.scene
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()

def get_group(obj):
    # 优先沿 parent 链溯源至顶层装配根；否则取 `__` 前缀作为逻辑物体组名
    cur = obj
    while cur.parent is not None:
        cur = cur.parent
    name = cur.name
    if "__" in name:
        return name.split("__", 1)[0]
    return name

def is_arch(group_name):
    gl = group_name.lower()
    return any(k in gl for k in ("floor", "wall", "ceiling", "baseboard", "door", "window", "partition", "glass", "room_shell"))

def is_wall_mounted(group_name):
    gl = group_name.lower()
    return any(k in gl for k in ("tv", "monitor", "screen", "clock", "art", "frame", "poster", "cable", "wire", "whiteboard", "partition", "glass", "door", "light", "lamp_ceiling"))

def must_touch_floor(group_name):
    gl = group_name.lower()
    if gl.startswith("manip_") or is_arch(group_name) or is_wall_mounted(group_name):
        return False
    return any(k in gl for k in ("chair", "table", "desk", "trash", "bin", "cabinet", "sofa", "stool", "shelf", "rack", "couch", "bed"))

meshes = [o for o in scene.objects if o.type == 'MESH' and not o.hide_render and o.data and len(o.data.polygons) > 0]

# 构建每个物体的世界坐标 AABB、精确 BVHTree 与表面采样点（用于组内结构连通性审计）
obj_info = []
group_bounds = {{}}
group_items = {{}}
for o in meshes:
    eval_obj = o.evaluated_get(depsgraph)
    corners = [o.matrix_world @ Vector(b) for b in o.bound_box]
    bmin = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    bmax = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    grp = get_group(o)
    bm = bmesh.new()
    bm.from_object(eval_obj, depsgraph)
    bmesh.ops.transform(bm, matrix=o.matrix_world, verts=bm.verts)
    bvh = BVHTree.FromBMesh(bm, epsilon=0.0005)
    # 采样世界坐标顶点与面心（上限 240 点）用于毫秒级精确表面间距测算
    raw_pts = [v.co.copy() for v in bm.verts] + [f.calc_center_median().copy() for f in bm.faces]
    step_p = max(1, len(raw_pts) // 240)
    sample_pts = raw_pts[::step_p] if raw_pts else [(bmin + bmax) * 0.5]
    bm.free()
    item = {{"obj": o, "name": o.name, "group": grp, "bmin": bmin, "bmax": bmax, "bvh": bvh, "pts": sample_pts}}
    obj_info.append(item)
    group_items.setdefault(grp, []).append(item)
    if grp not in group_bounds:
        group_bounds[grp] = [bmin.copy(), bmax.copy(), [o.name]]
    else:
        gbmin, gbmax, names = group_bounds[grp]
        gbmin.x = min(gbmin.x, bmin.x); gbmin.y = min(gbmin.y, bmin.y); gbmin.z = min(gbmin.z, bmin.z)
        gbmax.x = max(gbmax.x, bmax.x); gbmax.y = max(gbmax.y, bmax.y); gbmax.z = max(gbmax.z, bmax.z)
        names.append(o.name)

# 1. 精确跨组 BVHTree 3D 穿模检测
collisions = []
seen_group_pairs = set()
for i in range(len(obj_info)):
    a = obj_info[i]
    for j in range(i + 1, len(obj_info)):
        b = obj_info[j]
        if a["group"] == b["group"]:
            continue
        # 同为建筑外壳组件（如墙面与踢脚线/玻璃隔断嵌合）豁免
        if is_arch(a["group"]) and is_arch(b["group"]):
            continue
        # 快速 AABB 剪枝
        ox = min(a["bmax"].x, b["bmax"].x) - max(a["bmin"].x, b["bmin"].x)
        oy = min(a["bmax"].y, b["bmax"].y) - max(a["bmin"].y, b["bmin"].y)
        oz = min(a["bmax"].z, b["bmax"].z) - max(a["bmin"].z, b["bmin"].z)
        if ox <= 0.004 or oy <= 0.004 or oz <= 0.004:
            continue
        min_pen = min(ox, oy, oz)
        # 允许合法表面轻接触（例如桌面物体压在桌面或椅脚落在地毯 <= CONTACT_TOL）
        if min_pen <= CONTACT_TOL:
            continue
        # 允许壁挂显示器紧贴墙面（沿墙法线最小穿透 <= 3cm）
        if (is_arch(a["group"]) and is_wall_mounted(b["group"])) or (is_arch(b["group"]) and is_wall_mounted(a["group"])):
            if min_pen <= 0.035:
                continue
        # 精确三角网格 BVHTree 相交验证
        ov = a["bvh"].overlap(b["bvh"])
        if len(ov) >= 2:
            gpair = tuple(sorted([a["group"], b["group"]]))
            if gpair in seen_group_pairs:
                continue
            seen_group_pairs.add(gpair)
            ca = (a["bmin"] + a["bmax"]) * 0.5
            cb = (b["bmin"] + b["bmax"]) * 0.5
            collisions.append({{
                "group_a": a["group"],
                "group_b": b["group"],
                "part_a": a["name"],
                "part_b": b["name"],
                "tri_overlap_pairs": len(ov),
                "aabb_overlap_cm": [round(ox * 100, 1), round(oy * 100, 1), round(oz * 100, 1)],
                "min_penetration_cm": round(min_pen * 100, 1),
                "delta_center_m": [round(cb.x - ca.x, 3), round(cb.y - ca.y, 3), round(cb.z - ca.z, 3)],
            }})

# 2. 穿地与悬空审计（按逻辑组聚合）
below_floor = []
floating = []
group_summaries = {{}}
for grp, (bmin, bmax, parts) in sorted(group_bounds.items()):
    sz = bmax - bmin
    ctr = (bmin + bmax) * 0.5
    group_summaries[grp] = {{
        "parts": len(parts),
        "center_m": [round(ctr.x, 3), round(ctr.y, 3), round(ctr.z, 3)],
        "size_m": [round(sz.x, 3), round(sz.y, 3), round(sz.z, 3)],
        "z_min_m": round(bmin.z, 4),
        "z_max_m": round(bmax.z, 4),
    }}
    if is_arch(grp):
        continue
    if bmin.z < -0.02:
        below_floor.append({{"group": grp, "z_min_m": round(bmin.z, 4)}})
    elif bmin.z > 0.025 and not is_wall_mounted(grp):
        # 落地家具铁律：椅子、桌子、垃圾桶等必须直接触地 (Z=0)，严禁“骑在垃圾桶上”蒙混过关！
        if must_touch_floor(grp):
            floating.append({{
                "group": grp,
                "z_min_m": round(bmin.z, 4),
                "reason": "FLOOR_STANDING_FURNITURE_MUST_TOUCH_Z0 (cannot rest on another furniture item!)",
            }})
            continue
        # 非落地小物体（如 manip_* 桌摆）允许稳妥落在主桌面等支撑体顶面上
        supported = False
        for ogrp, (obmin, obmax, _) in group_bounds.items():
            if ogrp == grp:
                continue
            if abs(bmin.z - obmax.z) <= 0.025:
                xy_ox = min(bmax.x, obmax.x) - max(bmin.x, obmin.x)
                xy_oy = min(bmax.y, obmax.y) - max(bmin.y, obmin.y)
                if xy_ox > 0.01 and xy_oy > 0.01:
                    supported = True
                    break
        if not supported:
            floating.append({{"group": grp, "z_min_m": round(bmin.z, 4)}})

# 3. 组内 3D 结构连通性图审计（硬门禁：严禁扶手、椅背板条、桌腿等部件悬空脱节！）
CONNECT_TOL = 0.012  # 1.2cm 最大接缝容差；正常家具拼接应物理相接或嵌合 5~15mm
disconnected_groups = []

def _aabb_gap(a, b):
    gx = max(0.0, max(a["bmin"].x - b["bmax"].x, b["bmin"].x - a["bmax"].x))
    gy = max(0.0, max(a["bmin"].y - b["bmax"].y, b["bmin"].y - a["bmax"].y))
    gz = max(0.0, max(a["bmin"].z - b["bmax"].z, b["bmin"].z - a["bmax"].z))
    return (gx * gx + gy * gy + gz * gz) ** 0.5

def _mesh_surface_dist(a, b, cap=CONNECT_TOL):
    # 若三角网格直接相交/嵌合，距离为 0（物理稳固拼接）
    if a["bvh"].overlap(b["bvh"]):
        return 0.0
    best = 999.0
    for p in a["pts"]:
        _, _, _, d = b["bvh"].find_nearest(p)
        if d is not None and d < best:
            best = d
            if best <= cap:
                return best
    for p in b["pts"]:
        _, _, _, d = a["bvh"].find_nearest(p)
        if d is not None and d < best:
            best = d
            if best <= cap:
                return best
    return best

for grp, items in sorted(group_items.items()):
    if is_arch(grp) or len(items) < 2:
        continue
    n_p = len(items)
    adj = [[] for _ in range(n_p)]
    for i in range(n_p):
        for j in range(i + 1, n_p):
            if _aabb_gap(items[i], items[j]) > CONNECT_TOL + 0.004:
                continue
            if _mesh_surface_dist(items[i], items[j], cap=CONNECT_TOL) <= CONNECT_TOL:
                adj[i].append(j)
                adj[j].append(i)
    # BFS 求连通分量
    seen = [False] * n_p
    comps = []
    for i in range(n_p):
        if seen[i]:
            continue
        q = [i]
        seen[i] = True
        comp = []
        while q:
            cur = q.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if not seen[nb]:
                    seen[nb] = True
                    q.append(nb)
        comps.append(comp)
    if len(comps) > 1:
        # 主体分量优先按“包含最低着地底面 + 零件数最多”排序
        comps.sort(key=lambda c: (-len(c), min(items[idx]["bmin"].z for idx in c)))
        main_comp = comps[0]
        detached_info = []
        for dc in comps[1:8]:
            best_gap = 999.0
            best_main_name = items[main_comp[0]]["name"]
            for di in dc:
                for mi in main_comp:
                    g_est = _aabb_gap(items[di], items[mi])
                    if g_est < best_gap:
                        # 精细计算网格表面真实空隙
                        d_real = _mesh_surface_dist(items[di], items[mi], cap=0.0)
                        if d_real < best_gap:
                            best_gap = d_real
                            best_main_name = items[mi]["name"]
            detached_info.append({{
                "parts": [items[idx]["name"] for idx in dc[:6]],
                "part_count": len(dc),
                "nearest_gap_cm": round(best_gap * 100.0, 2),
                "nearest_main_part": best_main_name,
            }})
        disconnected_groups.append({{
            "group": grp,
            "total_parts": n_p,
            "num_components": len(comps),
            "main_component_parts": len(main_comp),
            "detached_components": detached_info,
        }})

# 4. 锁定相机完整性检查
cam_ok = True
cam_error = None
if EXPECTED_CAM is not None:
    cam = scene.camera
    if cam is None:
        cam_ok = False
        cam_error = "No active scene camera"
    else:
        eloc = Vector(EXPECTED_CAM["location"])
        drift_m = (cam.matrix_world.translation - eloc).length
        lens_diff = abs(cam.data.lens - EXPECTED_CAM["lens_mm"])
        if drift_m > 0.005 or lens_diff > 0.2:
            cam_ok = False
            cam_error = f"Camera drifted: loc_err={{drift_m*100:.2f}}cm, lens_diff={{lens_diff:.2f}}mm"

out = {{
    "mesh_count": len(meshes),
    "group_count": len(group_bounds),
    "collision_count": len(collisions),
    "collisions": collisions,
    "below_floor_count": len(below_floor),
    "below_floor": below_floor,
    "floating_count": len(floating),
    "floating": floating,
    "disconnected_group_count": len(disconnected_groups),
    "disconnected_groups": disconnected_groups,
    "camera_locked_ok": cam_ok,
    "camera_error": cam_error,
    "passed": (
        len(collisions) == 0
        and len(below_floor) == 0
        and len(floating) == 0
        and len(disconnected_groups) == 0
        and cam_ok
    ),
    "groups": group_summaries,
}}
print("__AUDIT_JSON__" + json.dumps(out))
'''
        resp = self.execute_code(code, step_label="harness_audit_scene_geometry", trusted_harness=True)
        parsed = self._extract_tagged_json(resp, "__AUDIT_JSON__")
        self._record_trace("audit_scene_geometry", {}, {"status": "success" if parsed else "error"}, time.perf_counter() - t0)
        return parsed or {"passed": False, "error": str(resp)}

    def render_camera_and_depth_audit(
        self,
        real_rgb_path: Path,
        real_depth_mm_path: Path,
        depth_intrinsics: Dict[str, float],
        out_dir: Path,
        tag: str = "step",
        samples: int = 16,
        render_overview: bool = False,
    ) -> Dict[str, Any]:
        """
        渲染锁定相机 RGB + 精确针孔 Z-Depth（`scene.ray_cast`），并与真实传感器 RGB-D 逐像素对齐评测：
        - 计算 Depth MAE (cm)、Depth RMSE (cm)、<10cm 像素占比、RGB SSIM、3x3 空间误差格网、
          以及按 Blender 物体组归因的深度偏差（精确指出哪件家具偏远/偏近几厘米）。
        - 生成直观四联对比图：Real RGB | Sim RGB | Depth Residual Heatmap (|D_sim - D_real|) | Sim Depth。
        """
        t0 = time.perf_counter()
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        sim_rgb_path = out_dir / f"{tag}_sim_rgb.png"
        sim_depth_npy = out_dir / f"{tag}_sim_depth_m.npy"
        hit_map_json = out_dir / f"{tag}_hit_stats.json"
        overview_path = out_dir / f"{tag}_overview.png"

        real_depth_mm = cv2.imread(str(real_depth_mm_path), cv2.IMREAD_UNCHANGED)
        h_d, w_d = real_depth_mm.shape[:2]
        fx_d = float(depth_intrinsics["fx"])
        fy_d = float(depth_intrinsics["fy"])
        cx_d = float(depth_intrinsics["cx"])
        cy_d = float(depth_intrinsics["cy"])

        sim_rgb_posix = str(sim_rgb_path.resolve()).replace("\\", "/")
        sim_depth_posix = str(sim_depth_npy.resolve()).replace("\\", "/")
        hit_stats_posix = str(hit_map_json.resolve()).replace("\\", "/")
        overview_posix = str(overview_path.resolve()).replace("\\", "/")

        code = f'''
import bpy, json, math, struct
import numpy as np
from mathutils import Vector

scene = bpy.context.scene
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()

# 1. 渲染锁定相机 RGB
scene.cycles.samples = {int(samples)}
scene.render.filepath = "{sim_rgb_posix}"
bpy.ops.render.render(write_still=True)

# 2. 使用精确相机内参与 Blender BVH ray_cast 计算真针孔 Z-Depth（单位：米）
cam = scene.camera
cam_mw = cam.matrix_world.copy()
cam_inv = cam_mw.inverted()
cam_orig = cam_mw.translation.copy()
rot3 = cam_mw.to_3x3()

W_D, H_D = {int(w_d)}, {int(h_d)}
FX, FY, CX, CY = {fx_d}, {fy_d}, {cx_d}, {cy_d}

def get_group(obj):
    if obj is None:
        return "BACKGROUND_MISS"
    cur = obj
    while cur.parent is not None:
        cur = cur.parent
    return cur.name.split("__", 1)[0] if "__" in cur.name else cur.name

depth_m = np.zeros((H_D, W_D), dtype=np.float32)
group_ids = {{}}
group_names = []
gid_map = np.full((H_D, W_D), -1, dtype=np.int32)

for v in range(H_D):
    dy = -(v - CY) / FY
    for u in range(W_D):
        dx = (u - CX) / FX
        ray_dir = (rot3 @ Vector((dx, dy, -1.0))).normalized()
        hit, loc, normal, idx, obj, mat = scene.ray_cast(depsgraph, cam_orig, ray_dir, distance=25.0)
        if hit:
            p_cam = cam_inv @ loc
            z_val = -p_cam.z
            if z_val > 0.05:
                depth_m[v, u] = z_val
                g = get_group(obj)
                if g not in group_ids:
                    group_ids[g] = len(group_names)
                    group_names.append(g)
                gid_map[v, u] = group_ids[g]

np.save("{sim_depth_posix}", depth_m)
np.save("{sim_depth_posix}.gid.npy", gid_map)
with open("{hit_stats_posix}", "w", encoding="utf-8") as f:
    json.dump({{"group_names": group_names}}, f)

# 3. 可选渲染高空斜视总览图（临时隐藏吊顶避免遮挡俯拍视野，拍完立即恢复）
if {str(bool(render_overview))}:
    hidden_ceilings = []
    for o in scene.objects:
        if o.type == 'MESH' and any(k in o.name.lower() for k in ("ceiling", "roof")) and not o.hide_render:
            o.hide_render = True
            hidden_ceilings.append(o)
    meshes = [o for o in scene.objects if o.type == 'MESH' and not o.hide_render]
    if meshes:
        pts = [o.matrix_world @ Vector(b) for o in meshes for b in o.bound_box]
        cx_m = 0.5 * (min(p.x for p in pts) + max(p.x for p in pts))
        cy_m = 0.5 * (min(p.y for p in pts) + max(p.y for p in pts))
        cam_fwd = (rot3 @ Vector((0, 0, -1))).normalized()
        ov_cam_data = bpy.data.cameras.new("_OvCam")
        ov_cam_data.lens = 24.0
        ov_cam = bpy.data.objects.new("_OvCam", ov_cam_data)
        scene.collection.objects.link(ov_cam)
        target = Vector((cx_m, cy_m, 0.55))
        ov_pos = cam_orig - cam_fwd * 0.5 + Vector((0.0, 0.0, 1.35))
        ov_cam.location = ov_pos
        ov_cam.rotation_euler = (target - ov_pos).to_track_quat('-Z', 'Y').to_euler()
        orig_cam = scene.camera
        scene.camera = ov_cam
        scene.render.filepath = "{overview_posix}"
        bpy.ops.render.render(write_still=True)
        scene.camera = orig_cam
        bpy.data.objects.remove(ov_cam, do_unlink=True)
        bpy.data.cameras.remove(ov_cam_data, do_unlink=True)
    for o in hidden_ceilings:
        o.hide_render = False

print("__RENDER_DONE__")
'''
        resp = self.execute_code(code, step_label=f"harness_render_depth_{tag}", trusted_harness=True)
        if resp.get("status") != "success" or not sim_depth_npy.exists():
            return {"ok": False, "error": str(resp)}

        # 在宿主 Python 侧精确计算深度残差、按物体归因、RGB SSIM 及对比图
        real_rgb = cv2.imread(str(real_rgb_path))
        sim_rgb = cv2.imread(str(sim_rgb_path))
        real_d = real_depth_mm.astype(np.float32) / 1000.0
        sim_d = np.load(str(sim_depth_npy))
        gid_map = np.load(f"{sim_depth_npy}.gid.npy")
        group_names = json.loads(hit_map_json.read_text(encoding="utf-8"))["group_names"]

        valid_real = real_d > 0.1
        valid_sim = sim_d > 0.05
        valid_both = valid_real & valid_sim
        coverage_pct = float(valid_both.sum() / max(1, valid_real.sum()) * 100.0)

        # 未命中区域按 3.5m 缺失惩罚，确保模型不能靠“不建墙”刷低误差
        sim_d_penalized = np.where(valid_sim, sim_d, 4.5)
        diff_m = sim_d_penalized - real_d  # >0 表示仿真物体太远/缺失，<0 表示仿真物体太近/凸出
        abs_err_cm = np.abs(diff_m) * 100.0

        mae_all_cm = float(abs_err_cm[valid_real].mean()) if valid_real.any() else 999.0
        rmse_all_cm = float(np.sqrt((diff_m[valid_real] ** 2).mean()) * 100.0) if valid_real.any() else 999.0
        mae_hit_cm = float(abs_err_cm[valid_both].mean()) if valid_both.any() else 999.0
        within_10cm = float((abs_err_cm[valid_real] <= 10.0).mean() * 100.0) if valid_real.any() else 0.0
        within_20cm = float((abs_err_cm[valid_real] <= 20.0).mean() * 100.0) if valid_real.any() else 0.0

        # 3x3 空间九宫格深度偏差诊断
        row_names = ["top", "mid", "bot"]
        col_names = ["left", "center", "right"]
        grid_diag: Dict[str, Dict[str, float]] = {}
        for ri, rn in enumerate(row_names):
            r0, r1 = ri * h_d // 3, (ri + 1) * h_d // 3
            for ci, cn in enumerate(col_names):
                c0, c1 = ci * w_d // 3, (ci + 1) * w_d // 3
                m = valid_real[r0:r1, c0:c1]
                if m.any():
                    sub_diff = diff_m[r0:r1, c0:c1][m] * 100.0
                    grid_diag[f"{rn}_{cn}"] = {
                        "mae_cm": round(float(np.abs(sub_diff).mean()), 1),
                        "signed_bias_cm": round(float(np.median(sub_diff)), 1),
                        "hit_pct": round(float(valid_sim[r0:r1, c0:c1][m].mean() * 100.0), 1),
                    }

        # 按 Blender 物体组归因深度误差
        per_group_depth: Dict[str, Dict[str, float]] = {}
        for gid, gname in enumerate(group_names):
            gm = (gid_map == gid) & valid_real
            px = int(gm.sum())
            if px < 15:
                continue
            sub_diff = diff_m[gm] * 100.0
            per_group_depth[gname] = {
                "pixel_pct": round(float(px / max(1, valid_real.sum()) * 100.0), 2),
                "mae_cm": round(float(np.abs(sub_diff).mean()), 1),
                "signed_bias_cm": round(float(np.median(sub_diff)), 1),
                "sim_median_m": round(float(np.median(sim_d[gm])), 3),
                "real_median_m": round(float(np.median(real_d[gm])), 3),
            }

        # 计算真实 RGB SSIM（灰度简化版与彩色通道均值，绝不虚报）
        sim_rs = cv2.resize(sim_rgb, (real_rgb.shape[1], real_rgb.shape[0]), interpolation=cv2.INTER_AREA)
        rgb_ssim = _compute_ssim(real_rgb, sim_rs)

        # V2 宏观支撑面深度锁校验（墙面 / 地板 / 主桌面）：
        # 使用 4cm 滑动直方图主峰（Mode）代替朴素中位数，消除“椅子缺失/镂空导致背景地板中位数被拖偏 +38cm”的假报警，
        # 同时若实际墙面/地面/桌面整体真偏移（例如 +15cm），主峰也会精准落在 +15cm 照样拦截！
        def _dominant_plane_bias_cm(diffs_cm: np.ndarray) -> float:
            if len(diffs_cm) < 30:
                return float(np.median(diffs_cm))
            clipped = diffs_cm[(diffs_cm >= -200.0) & (diffs_cm <= 250.0)]
            if len(clipped) < 30:
                return float(np.median(diffs_cm))
            bins = np.arange(-200.0, 254.0, 4.0)
            hist, edges = np.histogram(clipped, bins=bins)
            best_i = int(np.argmax(hist))
            mode_center = 0.5 * (edges[best_i] + edges[best_i + 1])
            inliers = clipped[np.abs(clipped - mode_center) <= 6.0]
            if len(inliers) >= max(20, int(0.20 * len(clipped))):
                return float(np.median(inliers))
            return float(np.median(clipped))

        primary_planes_bias_cm: Dict[str, float] = {}
        for gid, gname in enumerate(group_names):
            gl = gname.lower()
            is_primary_plane = any(k in gl for k in ("wall_back", "wall_right", "wall_left", "floor", "table_main"))
            if not is_primary_plane:
                continue
            gm = (gid_map == gid) & valid_real
            px = int(gm.sum())
            px_pct = px / max(1, int(valid_real.sum())) * 100.0
            if px_pct >= 4.0:
                primary_planes_bias_cm[gname] = round(_dominant_plane_bias_cm(diff_m[gm] * 100.0), 2)
        primary_planes_max_abs_bias_cm = (
            max(abs(v) for v in primary_planes_bias_cm.values()) if primary_planes_bias_cm else 999.0
        )
        primary_planes_depth_ok = bool(primary_planes_bias_cm) and (primary_planes_max_abs_bias_cm <= 6.0)

        # V2 降噪版 3D 残差热点提示：仅报告“大块明显错位/漏建”（|diff|>0.25m 且面积>=2.0%），
        # 避免把镂空网椅边缘 2px 跳变切出 9 个碎框诱导大模型 Reward Hacking！
        residual_3d_hotspots: List[Dict[str, Any]] = []
        if self._locked_camera_meta is not None:
            cam_loc_w = np.array(self._locked_camera_meta["location"], dtype=np.float64)
            R_wb = np.array(self._locked_camera_meta["rotation_matrix_3x3"], dtype=np.float64)
            R_wc = R_wb @ np.diag([1.0, -1.0, -1.0])

            def _backproject_mask(mask_bool: np.ndarray, depth_map: np.ndarray) -> np.ndarray:
                ys, xs = np.where(mask_bool)
                zs = depth_map[ys, xs].astype(np.float64)
                xc = (xs - cx_d) * zs / fx_d
                yc = (ys - cy_d) * zs / fy_d
                p_cam = np.stack([xc, yc, zs], axis=-1)
                return (p_cam @ R_wc.T) + cam_loc_w

            min_major_px = max(120, int(valid_real.sum() * 0.02))

            # 1) MISSING_OBJECT_3D (real closer than sim by > 25cm, major region only)
            miss_bin = (valid_real & (diff_m > 0.25)).astype(np.uint8)
            miss_bin = cv2.morphologyEx(miss_bin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            n_m, lbl_m, st_m, _ = cv2.connectedComponentsWithStats(miss_bin, connectivity=8)
            miss_cands = []
            for cid in range(1, n_m):
                area = int(st_m[cid, cv2.CC_STAT_AREA])
                if area < min_major_px:
                    continue
                cm = lbl_m == cid
                pts_w = _backproject_mask(cm, real_d)
                bmin = np.percentile(pts_w, 5, axis=0)
                bmax = np.percentile(pts_w, 95, axis=0)
                ctr = 0.5 * (bmin + bmax)
                sz = np.maximum(bmax - bmin, 0.02)
                x0, y0, bw, bh = int(st_m[cid, cv2.CC_STAT_LEFT]), int(st_m[cid, cv2.CC_STAT_TOP]), int(st_m[cid, cv2.CC_STAT_WIDTH]), int(st_m[cid, cv2.CC_STAT_HEIGHT])
                miss_cands.append({
                    "kind": "MISSING_OBJECT_3D",
                    "area_pct": round(area / max(1, valid_real.sum()) * 100.0, 2),
                    "median_depth_gap_cm": round(float(np.median(diff_m[cm]) * 100.0), 1),
                    "world_center_m": [round(float(v), 3) for v in ctr],
                    "world_size_m": [round(float(v), 3) for v in sz],
                    "bbox_2d_depth": [x0, y0, x0 + bw, y0 + bh],
                    "hint": "Major unmodeled/misplaced region (ADVISORY — keep full realistic adult furniture scale, never shrink objects to fit a partial box!).",
                })
            miss_cands.sort(key=lambda x: x["area_pct"], reverse=True)
            residual_3d_hotspots.extend(miss_cands[:3])

            # 2) PHANTOM_OBJECT_3D (sim closer than real by > 25cm, major region only)
            phan_bin = (valid_both & (diff_m < -0.25)).astype(np.uint8)
            phan_bin = cv2.morphologyEx(phan_bin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            n_p, lbl_p, st_p, _ = cv2.connectedComponentsWithStats(phan_bin, connectivity=8)
            phan_cands = []
            for cid in range(1, n_p):
                area = int(st_p[cid, cv2.CC_STAT_AREA])
                if area < min_major_px:
                    continue
                cm = lbl_p == cid
                pts_w = _backproject_mask(cm, sim_d)
                bmin = np.percentile(pts_w, 5, axis=0)
                bmax = np.percentile(pts_w, 95, axis=0)
                ctr = 0.5 * (bmin + bmax)
                sz = np.maximum(bmax - bmin, 0.02)
                gids_hit = gid_map[cm]
                gids_hit = gids_hit[gids_hit >= 0]
                offender = "unknown"
                if len(gids_hit) > 0:
                    vals, cnts = np.unique(gids_hit, return_counts=True)
                    offender = group_names[int(vals[int(np.argmax(cnts))])]
                x0, y0, bw, bh = int(st_p[cid, cv2.CC_STAT_LEFT]), int(st_p[cid, cv2.CC_STAT_TOP]), int(st_p[cid, cv2.CC_STAT_WIDTH]), int(st_p[cid, cv2.CC_STAT_HEIGHT])
                phan_cands.append({
                    "kind": "PHANTOM_OBJECT_3D",
                    "offending_blender_group": offender,
                    "area_pct": round(area / max(1, valid_real.sum()) * 100.0, 2),
                    "median_protrusion_cm": round(float(np.median(-diff_m[cm]) * 100.0), 1),
                    "world_center_m": [round(float(v), 3) for v in ctr],
                    "world_size_m": [round(float(v), 3) for v in sz],
                    "bbox_2d_depth": [x0, y0, x0 + bw, y0 + bh],
                    "hint": f"Large region of '{offender}' sits closer than real LiDAR (ADVISORY — adjust yaw/XY only while keeping natural realistic proportions).",
                })
            phan_cands.sort(key=lambda x: x["area_pct"], reverse=True)
            residual_3d_hotspots.extend(phan_cands[:2])

        # V2 新增核心诊断 B：逐物体组 CIE LAB 光度/色温差 (彻底根治惨白过曝桌面/发灰地毯/色偏)
        h_r, w_r = real_rgb.shape[:2]
        real_lab = cv2.cvtColor(real_rgb, cv2.COLOR_BGR2LAB).astype(np.float64)
        sim_lab = cv2.cvtColor(sim_rs, cv2.COLOR_BGR2LAB).astype(np.float64)
        per_group_photometric: Dict[str, Dict[str, Any]] = {}
        for gid, gname in enumerate(group_names):
            gm_d = (gid_map == gid) & valid_real
            if int(gm_d.sum()) < 25:
                continue
            gm_r = cv2.resize(gm_d.astype(np.uint8), (w_r, h_r), interpolation=cv2.INTER_NEAREST) > 0
            if int(gm_r.sum()) < 60:
                continue
            r_bgr = np.median(real_rgb[gm_r], axis=0)
            s_bgr = np.median(sim_rs[gm_r], axis=0)
            r_L = float(np.median(real_lab[gm_r, 0]) * 100.0 / 255.0)
            s_L = float(np.median(sim_lab[gm_r, 0]) * 100.0 / 255.0)
            r_b = float(np.median(real_lab[gm_r, 2]) - 128.0)  # +b = 暖黄, -b = 冷蓝
            s_b = float(np.median(sim_lab[gm_r, 2]) - 128.0)
            dL = s_L - r_L
            db = s_b - r_b
            notes = []
            if dL > 12.0:
                notes.append(f"slightly_bright (+{dL:.0f} L*)")
            elif dL < -12.0:
                notes.append(f"slightly_dark ({dL:.0f} L*)")
            if db < -12.0:
                notes.append(f"slightly_cool ({db:.0f} b*; use natural warm PBR tone, NEVER neon orange!)")
            elif db > 12.0:
                notes.append(f"TOO_YELLOW/ORANGE (+{db:.0f} b*; reduce saturation toward natural oak!)")
            per_group_photometric[gname] = {
                "real_srgb": [int(r_bgr[2]), int(r_bgr[1]), int(r_bgr[0])],
                "sim_srgb": [int(s_bgr[2]), int(s_bgr[1]), int(s_bgr[0])],
                "real_L": round(r_L, 1),
                "sim_L": round(s_L, 1),
                "delta_L": round(dL, 1),
                "real_b_warmth": round(r_b, 1),
                "sim_b_warmth": round(s_b, 1),
                "delta_b": round(db, 1),
                "advice": "; ".join(notes) if notes else "COLOR_OK",
            }

        # 生成 2x2 可视化诊断看板（Real RGB / Sim RGB / Sim Depth / Depth Residual + 3D 热点框标注）
        d_min_v, d_max_v = 0.6, 3.8
        real_d_cm = cv2.applyColorMap((np.clip((real_d - d_min_v) / (d_max_v - d_min_v), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        sim_d_cm = cv2.applyColorMap((np.clip((sim_d - d_min_v) / (d_max_v - d_min_v), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        sim_d_cm[~valid_sim] = 0
        # 残差热力图：0cm 暗黑 -> 50cm+ 亮黄
        err_vis = np.clip(abs_err_cm / 50.0, 0.0, 1.0)
        err_cm = cv2.applyColorMap((err_vis * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        err_cm[~valid_real] = 0

        real_d_up = cv2.resize(real_d_cm, (w_r, h_r), interpolation=cv2.INTER_NEAREST)
        sim_d_up = cv2.resize(sim_d_cm, (w_r, h_r), interpolation=cv2.INTER_NEAREST)
        err_up = cv2.resize(err_cm, (w_r, h_r), interpolation=cv2.INTER_NEAREST)

        # 在残差热力图上叠加 MISSING (青框) / PHANTOM (洋红框) 3D 定位标签
        sx_r, sy_r = w_r / float(w_d), h_r / float(h_d)
        for hs in residual_3d_hotspots:
            bx0, by0, bx1, by1 = hs["bbox_2d_depth"]
            rx0, ry0, rx1, ry1 = int(bx0 * sx_r), int(by0 * sy_r), int(bx1 * sx_r), int(by1 * sy_r)
            is_miss = hs["kind"] == "MISSING_OBJECT_3D"
            col = (255, 255, 0) if is_miss else (255, 60, 255)
            cv2.rectangle(err_up, (rx0, ry0), (rx1, ry1), col, 2)
            tag_txt = (
                f"MISS ({hs['world_center_m'][0]:+.2f},{hs['world_center_m'][1]:+.2f})"
                if is_miss
                else f"PHANTOM:{hs['offending_blender_group']}"
            )
            cv2.putText(err_up, tag_txt, (rx0 + 2, max(42, ry0 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        def _label(img: np.ndarray, txt: str) -> np.ndarray:
            out = img.copy()
            cv2.rectangle(out, (0, 0), (w_r, 28), (15, 18, 22), -1)
            cv2.putText(out, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 248, 255), 1, cv2.LINE_AA)
            return out

        top_row = np.hstack([
            _label(real_rgb, "Real RGB-D Sensor (ARKitScenes)"),
            _label(sim_rs, f"Blender Cycles Sim (SSIM={rgb_ssim:.3f})"),
        ])
        bot_row = np.hstack([
            _label(sim_d_up, f"Sim Raycast Z-Depth (cov={coverage_pct:.1f}%)"),
            _label(err_up, f"Depth Residual |Sim-Real| (MAE={mae_all_cm:.1f}cm, <10cm={within_10cm:.1f}%)"),
        ])
        board = np.vstack([top_row, bot_row])
        diag_path = out_dir / f"{tag}_diagnostic_2x2.png"
        cv2.imwrite(str(diag_path), board)

        # 清理中间临时 .gid.npy 保持目录整洁
        try:
            Path(f"{sim_depth_npy}.gid.npy").unlink(missing_ok=True)
            hit_map_json.unlink(missing_ok=True)
        except Exception:
            pass

        result = {
            "ok": True,
            "tag": tag,
            "sim_rgb_path": str(sim_rgb_path),
            "diagnostic_2x2_path": str(diag_path),
            "overview_path": str(overview_path) if render_overview and overview_path.exists() else None,
            "depth_coverage_pct": round(coverage_pct, 2),
            "depth_mae_cm": round(mae_all_cm, 2),
            "depth_mae_hit_only_cm": round(mae_hit_cm, 2),
            "depth_rmse_cm": round(rmse_all_cm, 2),
            "depth_within_10cm_pct": round(within_10cm, 1),
            "depth_within_20cm_pct": round(within_20cm, 1),
            "rgb_ssim": round(rgb_ssim, 4),
            "primary_planes_bias_cm": primary_planes_bias_cm,
            "primary_planes_max_abs_bias_cm": round(primary_planes_max_abs_bias_cm, 2),
            "primary_planes_depth_ok": primary_planes_depth_ok,
            "grid_3x3_depth_diag": grid_diag,
            "per_group_depth_diag": per_group_depth,
            "residual_3d_hotspots": residual_3d_hotspots,
            "per_group_photometric_diag": per_group_photometric,
            "note": "Primary structural planes (wall/floor/table) <= 6cm lock room scale & orientation. Global MAE & hotspots are ADVISORY ONLY — prioritize physical realism (grounding, natural proportions, natural PBR wood texture) over chasing pixel-edge depth errors!",
        }
        self._record_trace("render_camera_and_depth_audit", {"tag": tag, "samples": samples}, {"status": "success"}, time.perf_counter() - t0)
        return result

    def save_and_export(self, blend_path: Path, usd_path: Optional[Path] = None) -> Dict[str, Any]:
        """打包外部材质纹理并保存 .blend 与 OpenUSD (.usda)。"""
        blend_path = Path(blend_path)
        blend_path.parent.mkdir(parents=True, exist_ok=True)
        bp = str(blend_path.resolve()).replace("\\", "/")
        up = str(Path(usd_path).resolve()).replace("\\", "/") if usd_path else ""
        code = f'''
import bpy, json
try:
    bpy.ops.file.pack_all()
except Exception:
    pass
bpy.ops.wm.save_as_mainfile(filepath="{bp}")
usd_ok = False
if "{up}":
    try:
        bpy.ops.wm.usd_export(filepath="{up}", selected_objects_only=False, export_materials=True)
        usd_ok = True
    except Exception as e:
        print("USD export warning:", e)
print("__SAVE_JSON__" + json.dumps({{"blend_path": "{bp}", "usd_path": "{up}" if usd_ok else None, "usd_ok": usd_ok}}))
'''
        resp = self.execute_code(code, step_label="harness_save_and_export", trusted_harness=True)
        return self._extract_tagged_json(resp, "__SAVE_JSON__") or {"ok": False, "raw": str(resp)}

    def write_frozen_repro_script(self, out_path: Path, header_comment: str = "") -> Path:
        """
        Real2SimLab 风格冻结脚本导出：把本次交互会话中经由 AST 审计通过的 LLM 代码步骤
        及 Poly Haven 资产调用完整冻结为独立可离线复现脚本元数据。
        """
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            '"""',
            "Frozen Reproducible Real2Sim Blender Reconstruction Artifact",
            header_comment or "Generated via live gpt-6.3-astra + official ahujasid/blender-mcp session.",
            '"""',
            "import bpy, bmesh, math, mathutils",
            "",
        ]
        for idx, step in enumerate(self.executed_code_steps, 1):
            kind = step.get("kind")
            if kind == "execute_code":
                lbl = step.get("step_label") or f"step_{idx}"
                lines.append(f"# === STEP {idx}: {lbl} ===")
                lines.append(step["code"])
                lines.append("")
            elif kind == "polyhaven_download":
                lines.append(f"# === STEP {idx}: Poly Haven Download {json.dumps(step['params'])} ===")
                lines.append("")
            elif kind == "polyhaven_set_texture":
                lines.append(f"# === STEP {idx}: Poly Haven Set Texture {step['object_name']} <- {step['texture_id']} ===")
                lines.append("")
        out_path.write_text("\n".join(lines), encoding="utf-8")
        return out_path

    @staticmethod
    def _extract_tagged_json(resp: Dict[str, Any], tag: str) -> Optional[Dict[str, Any]]:
        if resp.get("status") != "success":
            return None
        res = resp.get("result")
        text = ""
        if isinstance(res, dict):
            text = str(res.get("result") or res.get("output") or json.dumps(res))
        else:
            text = str(res or "")
        pos = text.rfind(tag)
        if pos < 0:
            return None
        payload = text[pos + len(tag):].strip()
        # 截取首行 JSON
        line = payload.splitlines()[0].strip()
        try:
            return json.loads(line)
        except Exception:
            return None


def _compute_ssim(img1_bgr: np.ndarray, img2_bgr: np.ndarray) -> float:
    """标准滑动高斯窗 SSIM（三通道均值，无任何加权美化）。"""
    a = img1_bgr.astype(np.float64)
    b = img2_bgr.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    vals = []
    for ch in range(3):
        x, y = a[:, :, ch], b[:, :, ch]
        mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
        mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
        sig_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x * mu_x
        sig_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y * mu_y
        sig_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_x * mu_y
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x2 + sig_y2 + c2)
        vals.append(float((num / np.maximum(den, 1e-8)).mean()))
    return float(np.mean(vals))


class BlenderMCPSession:
    """上下文管理器：自动拉起托管官方 blender-mcp 插件的 Blender 4.2 服务并在退出时安全清理。"""

    def __init__(self, port: Optional[int] = None, enable_polyhaven: bool = True, startup_timeout: float = 30.0):
        self.blender_exe = find_blender_executable()
        self.addon_path = _find_official_addon_path(self.blender_exe)
        self.host = "127.0.0.1"
        self.port = int(port) if port else _find_free_port(9876)
        self.enable_polyhaven = enable_polyhaven
        self.startup_timeout = startup_timeout
        self._proc: Optional[subprocess.Popen] = None
        self._script_path: Optional[Path] = None
        self._log_file = None
        self.client: Optional[BlenderMCPClient] = None

    def __enter__(self) -> BlenderMCPClient:
        tmp = tempfile.NamedTemporaryFile("w", suffix="_mcp_host.py", delete=False, encoding="utf-8")
        tmp.write(_build_headless_mcp_host_script(self.addon_path, self.host, self.port, self.enable_polyhaven))
        tmp.close()
        self._script_path = Path(tmp.name)

        log_path = self._script_path.with_suffix(".log")
        self._log_file = open(log_path, "w", encoding="utf-8")
        self._proc = subprocess.Popen(
            [str(self.blender_exe), "--background", "--factory-startup", "--python", str(self._script_path)],
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            cwd=str(self.blender_exe.parent),
        )

        client = BlenderMCPClient(host=self.host, port=self.port)
        deadline = time.time() + self.startup_timeout
        while time.time() < deadline:
            if self._proc.poll() is not None:
                self._log_file.flush()
                tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1500:]
                raise RuntimeError(f"Blender-MCP host exited prematurely (rc={self._proc.returncode}):\n{tail}")
            try:
                if client.ping():
                    self.client = client
                    return client
            except Exception:
                pass
            time.sleep(0.25)

        self.__exit__(None, None, None)
        raise TimeoutError(f"Timed out waiting for Blender-MCP server on {self.host}:{self.port}")

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._proc is not None:
            try:
                # 优雅请求退出循环
                if self.client is not None:
                    self.client.send_raw_command(
                        "execute_code",
                        {"code": "import bpy; bpy.types.Scene.blendermcp_server.running = False"},
                        timeout=3.0,
                    )
            except Exception:
                pass
            try:
                self._proc.wait(timeout=4.0)
            except Exception:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3.0)
                except Exception:
                    self._proc.kill()
            self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
        if self._script_path is not None:
            try:
                self._script_path.unlink(missing_ok=True)
                self._script_path.with_suffix(".log").unlink(missing_ok=True)
            except Exception:
                pass
            self._script_path = None
