"""
Real2Sim Agent Harness Studio — 本地零依赖可视化工作台后端服务。

提供能力：
1. 托管极简暗色 IDE 风格前端（`src/web/static/`），纯本地零 CDN 依赖；
2. 自动发现并解析仓库内所有 Real2Sim 运行目录（`outputs/runs/*` 与历史基线目录），返回：
   - 语义 3D 先验（`rgbd_geometry_prior.json`）与参考图 URL
   - 完整多轮工具调用、缓存命中、Checkpoint 与独立 Auditor 审查日志（`mcp_tool_trace.json`）
   - 客观评测记分卡（`scorecard.json`）与冻结代码（`frozen_scene_steps.py`）
   - 全部渲染图、2x2 深度残差诊断图、去吊顶俯视图及 1080p 演示视频安全代理访问
3. 支持在前端一键触发：
   - L0 / L1 / L2 测试金字塔（实时抓取 stdout 与单测通过数，零 API 费用）
   - 新建运行任务（支持 `$0 Mock 离线彩排` 或 `Live GPT-6.3-Astra` 路线 A 建图，写入不可变目录 `outputs/runs/<run_id>/`）
   - 中止当前后台任务
4. 安全边界：所有文件代理接口强制 `Path.resolve()` 沙箱校验，拒绝任何 `..` 路径穿越与 `.env` 读取！
"""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

from .provider_registry import ProviderRegistry, infer_model_capabilities, resolve_reasoning_request


STATIC_DIR = Path(__file__).resolve().parent / "static"


def _human_rel_time(ts: float) -> str:
    diff = max(0.0, time.time() - ts)
    if diff < 60:
        return "刚刚"
    if diff < 3600:
        return f"{int(diff // 60)}m 前"
    if diff < 86400:
        return f"{int(diff // 3600)}h 前"
    return f"{int(diff // 86400)}d 前"


def _safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _is_within_root(target: Path, allowed_roots: List[Path]) -> bool:
    try:
        resolved = target.resolve()
    except Exception:
        return False
    # 严禁暴露 .env、本地供应商密钥库或 .git
    low_name = resolved.name.lower()
    if low_name.startswith(".env") or low_name.startswith(".studio_providers") or ".git" in resolved.parts:
        return False
    for root in allowed_roots:
        try:
            resolved.relative_to(root.resolve())
            return True
        except ValueError:
            continue
    return False


class StudioState:
    """管理当前仓库运行记录、活跃后台构建/测试任务与只读资产索引。"""

    def __init__(self, repo_root: Path):
        self.repo_root = Path(repo_root).resolve()
        self.outputs_dir = self.repo_root / "outputs"
        self.data_dir = self.repo_root / "data"
        self.allowed_media_roots = [self.outputs_dir, self.data_dir]
        self.providers = ProviderRegistry(self.repo_root)

        self._lock = threading.Lock()
        self._active_job: Optional[Dict[str, Any]] = None
        self._active_proc: Optional[subprocess.Popen] = None
        self._job_log_lines: List[str] = []

        self._test_job: Optional[Dict[str, Any]] = None
        self._test_proc: Optional[subprocess.Popen] = None
        self._test_log_lines: List[str] = []

    def _python_exe(self) -> str:
        venv_py = self.repo_root / ".venv" / "Scripts" / "python.exe"
        if venv_py.is_file():
            return str(venv_py)
        return sys.executable

    def list_scenes(self) -> List[Dict[str, Any]]:
        scenes: List[Dict[str, Any]] = []
        rgbd_root = self.data_dir / "rgbd_scenes"
        if rgbd_root.is_dir():
            for d in sorted(rgbd_root.iterdir()):
                if not d.is_dir():
                    continue
                intr = _safe_read_json(d / "intrinsics.json")
                if not intr:
                    continue
                scenes.append(
                    {
                        "scene_id": d.name,
                        "path": str(d.relative_to(self.repo_root)).replace("\\", "/"),
                        "dataset": intr.get("dataset", "RGB-D"),
                        "frame_id": intr.get("frame_id", d.name),
                        "rgb_resolution": intr.get("rgb_resolution"),
                        "depth_resolution": intr.get("depth_resolution"),
                        "valid_depth_ratio": intr.get("valid_depth_ratio"),
                        "depth_range_m": intr.get("depth_range_m"),
                        "rgb_url": self.media_url(d / "rgb.png"),
                        "depth_vis_url": self.media_url(d / "depth_vis.png") if (d / "depth_vis.png").is_file() else None,
                    }
                )
        return scenes

    def media_url(self, file_path: Optional[Path]) -> Optional[str]:
        if file_path is None:
            return None
        p = Path(file_path)
        if not p.is_absolute():
            p = self.repo_root / p
        if not p.is_file() or not _is_within_root(p, self.allowed_media_roots):
            return None
        rel = p.resolve().relative_to(self.repo_root).as_posix()
        return f"/api/media/{rel}"

    def _discover_run_dirs(self) -> List[Tuple[str, Path, str]]:
        """发现所有规范运行目录与历史对照实验目录: [(run_id, path, tag)]。"""
        found: List[Tuple[str, Path, str]] = []
        runs_root = self.outputs_dir / "runs"
        if runs_root.is_dir():
            for d in sorted(runs_root.iterdir()):
                if d.is_dir() and not d.name.startswith("_"):
                    found.append((f"runs/{d.name}", d, "run"))
        for legacy_name in ("rgbd_mcp_route_a", "rgbd_mcp_v2", "rgbd_mcp_real2sim"):
            d = self.outputs_dir / legacy_name
            if d.is_dir():
                found.append((legacy_name, d, "archive"))
        return found

    def _summarize_run(self, run_id: str, run_dir: Path, kind: str) -> Dict[str, Any]:
        frozen = run_dir / "frozen_delivery"
        renders = run_dir / "renders"
        prior_dir = run_dir / "prior"
        scorecard = _safe_read_json(frozen / "scorecard.json")
        prior = _safe_read_json(prior_dir / "rgbd_geometry_prior.json")

        # 确定最新修改时间与状态
        mtimes = [run_dir.stat().st_mtime]
        for sub in (frozen / "scorecard.json", frozen / "mcp_tool_trace.json", prior_dir / "rgbd_geometry_prior.json"):
            if sub.is_file():
                mtimes.append(sub.stat().st_mtime)
        if renders.is_dir():
            for img in renders.glob("*.png"):
                mtimes.append(img.stat().st_mtime)
        latest_ts = max(mtimes)

        is_live = bool(self._active_job and self._active_job.get("run_id") == run_id and self._active_job.get("status") == "running")
        if is_live:
            status = "running"
        elif scorecard:
            if scorecard.get("agent_self_terminated_approved"):
                status = "approved"
            elif (scorecard.get("geometry_audit") or {}).get("passed"):
                status = "frozen"
            else:
                status = "needs_fix"
        elif renders.is_dir() and list(renders.glob("*_diagnostic_2x2.png")):
            status = "in_progress"
        elif prior:
            status = "prior_ready"
        else:
            status = "empty"

        rgbd_m = (scorecard or {}).get("rgbd_alignment_metrics") or {}
        geom_m = (scorecard or {}).get("geometry_audit") or {}
        return {
            "run_id": run_id,
            "display_name": run_id.replace("runs/", ""),
            "kind": kind,
            "status": status,
            "updated_ts": latest_ts,
            "updated_rel": _human_rel_time(latest_ts),
            "model": (scorecard or {}).get("model") or ("gpt-6.3-astra" if prior else "—"),
            "turns_used": (scorecard or {}).get("turns_used"),
            "depth_mae_cm": rgbd_m.get("depth_mae_cm"),
            "rgb_ssim": rgbd_m.get("rgb_ssim"),
            "coverage_pct": rgbd_m.get("depth_coverage_pct"),
            "collisions": geom_m.get("collision_count"),
            "cache_hit_rate_pct": (scorecard or {}).get("cache_hit_rate_pct"),
            "has_scorecard": scorecard is not None,
        }

    def list_runs(self) -> List[Dict[str, Any]]:
        items = [self._summarize_run(rid, rdir, kind) for rid, rdir, kind in self._discover_run_dirs()]
        items.sort(key=lambda x: (0 if x["status"] == "running" else 1, -x["updated_ts"]))
        return items

    def get_run_detail(self, run_id: str) -> Optional[Dict[str, Any]]:
        mapping = {rid: (rdir, kind) for rid, rdir, kind in self._discover_run_dirs()}
        if run_id not in mapping:
            return None
        run_dir, kind = mapping[run_id]
        summary = self._summarize_run(run_id, run_dir, kind)

        frozen = run_dir / "frozen_delivery"
        renders = run_dir / "renders"
        prior_dir = run_dir / "prior"
        ckpt_dir = run_dir / "checkpoints"

        prior = _safe_read_json(prior_dir / "rgbd_geometry_prior.json")
        scorecard = _safe_read_json(frozen / "scorecard.json")
        trace = _safe_read_json(frozen / "mcp_tool_trace.json")

        # 找到源 RGB-D 实拍路径
        src_scene = Path(prior["source_scene"]) if (prior and prior.get("source_scene")) else (self.data_dir / "rgbd_scenes" / "arkit_40753679_desk")
        if not src_scene.is_absolute():
            src_scene = self.repo_root / src_scene

        # 收集所有阶段渲染产物（按时间顺序）
        render_steps: List[Dict[str, Any]] = []
        if renders.is_dir():
            diag_files = sorted(renders.glob("*_diagnostic_2x2.png"), key=lambda p: p.stat().st_mtime)
            for dp in diag_files:
                tag = dp.name.replace("_diagnostic_2x2.png", "")
                sim_p = renders / f"{tag}_sim_rgb.png"
                ov_p = renders / f"{tag}_overview.png"
                render_steps.append(
                    {
                        "tag": tag,
                        "mtime": dp.stat().st_mtime,
                        "diagnostic_2x2_url": self.media_url(dp),
                        "sim_rgb_url": self.media_url(sim_p) if sim_p.is_file() else None,
                        "overview_url": self.media_url(ov_p) if ov_p.is_file() else None,
                    }
                )

        # 如果 frozen_delivery 里有终版图，作为最新主视觉图
        final_sim_url = None
        final_diag_url = None
        final_ov_url = None
        if scorecard and scorecard.get("artifacts"):
            arts = scorecard["artifacts"]
            final_sim_url = self.media_url(Path(arts["final_sim_rgb"])) if arts.get("final_sim_rgb") else None
            final_diag_url = self.media_url(Path(arts["final_diagnostic_2x2"])) if arts.get("final_diagnostic_2x2") else None
            final_ov_url = self.media_url(Path(arts["final_overview"])) if arts.get("final_overview") else None
        if not final_diag_url and render_steps:
            final_sim_url = render_steps[-1]["sim_rgb_url"]
            final_diag_url = render_steps[-1]["diagnostic_2x2_url"]
            final_ov_url = render_steps[-1]["overview_url"]

        # 读取冻结代码（优先 frozen_scene_steps.py）
        frozen_code = ""
        frozen_code_rel = ""
        for cand in (frozen / "frozen_scene_steps.py", frozen / "frozen_refinement_steps.py"):
            if cand.is_file():
                frozen_code = cand.read_text(encoding="utf-8", errors="ignore")
                frozen_code_rel = cand.relative_to(self.repo_root).as_posix()
                break

        # 收集 Checkpoint 列表
        ckpt_list = []
        if ckpt_dir.is_dir():
            for cp in sorted(ckpt_dir.glob("*.blend"), key=lambda p: p.stat().st_mtime):
                ckpt_list.append({"name": cp.name, "size_kb": round(cp.stat().st_size / 1024.0, 1), "mtime": cp.stat().st_mtime})

        # 发现可用演示视频
        videos: List[Dict[str, Any]] = []
        for vpath in sorted(self.outputs_dir.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)[:8]:
            videos.append(
                {
                    "name": vpath.name,
                    "rel_path": vpath.relative_to(self.repo_root).as_posix(),
                    "size_mb": round(vpath.stat().st_size / (1024 * 1024), 2),
                    "url": self.media_url(vpath),
                }
            )

        # 构造参考先验图 URL
        prior_imgs = {
            "real_rgb_url": self.media_url(src_scene / "rgb.png"),
            "real_depth_vis_url": self.media_url(src_scene / "depth_vis.png"),
            "semantic_overlay_url": self.media_url(prior_dir / "semantic_3d_overlay.png") or self.media_url(prior_dir / "sam_3d_overlay.png"),
            "lidar_topdown_url": self.media_url(prior_dir / "lidar_topdown_map.png"),
        }

        return {
            "summary": summary,
            "prior": prior,
            "prior_images": prior_imgs,
            "scorecard": scorecard,
            "trace": trace,
            "render_steps": render_steps,
            "latest_visuals": {
                "real_rgb_url": prior_imgs["real_rgb_url"],
                "sim_rgb_url": final_sim_url,
                "diagnostic_2x2_url": final_diag_url,
                "overview_url": final_ov_url,
            },
            "frozen_code": frozen_code,
            "frozen_code_path": frozen_code_rel,
            "checkpoints": ckpt_list,
            "videos": videos,
        }

    # ------------------------------------------------------------------
    # 在线测试金字塔执行器 (L0 / L1 / L2, $0)
    # ------------------------------------------------------------------
    def start_tests(self, suite: str = "pyramid") -> Dict[str, Any]:
        with self._lock:
            if self._test_proc is not None and self._test_proc.poll() is None:
                return {"ok": False, "error": "测试任务正在运行中，请稍候。"}
            if suite == "l0":
                cmd = [self._python_exe(), "-m", "pytest", "-v", "tests/test_v2_harness_pyramid.py", "-k", "test_l0_"]
            elif suite == "pyramid":
                cmd = [self._python_exe(), "-m", "pytest", "-v", "tests/test_v2_harness_pyramid.py"]
            else:
                cmd = [self._python_exe(), "-m", "pytest", "-v"]

            self._test_log_lines = [f"$ {' '.join(cmd)}"]
            self._test_job = {
                "suite": suite,
                "status": "running",
                "started_at": time.time(),
                "finished_at": None,
                "returncode": None,
                "cases": [],
            }
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            self._test_proc = proc

        def _reader() -> None:
            assert proc.stdout is not None
            case_re = re.compile(r"^(tests/[^\s]+::[^\s]+)\s+(PASSED|FAILED|SKIPPED|ERROR)")
            for line in proc.stdout:
                clean = line.rstrip("\r\n")
                with self._lock:
                    self._test_log_lines.append(clean)
                    if len(self._test_log_lines) > 600:
                        self._test_log_lines = self._test_log_lines[-600:]
                    m = case_re.match(clean.strip())
                    if m and self._test_job is not None:
                        self._test_job["cases"].append({"name": m.group(1), "result": m.group(2)})
            rc = proc.wait()
            with self._lock:
                if self._test_job is not None:
                    self._test_job["returncode"] = rc
                    self._test_job["status"] = "passed" if rc == 0 else "failed"
                    self._test_job["finished_at"] = time.time()

        threading.Thread(target=_reader, daemon=True).start()
        return {"ok": True, "suite": suite}

    def get_test_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "job": dict(self._test_job) if self._test_job else None,
                "logs": list(self._test_log_lines[-200:]),
            }

    # ------------------------------------------------------------------
    # 在线新建运行任务（Mock 离线彩排 / Live GPT 路线 A）
    # ------------------------------------------------------------------
    def start_run(
        self,
        scene_id: str = "arkit_40753679_desk",
        mode: str = "mock",
        run_name: str = "",
        reasoning_effort: Optional[str] = None,
        enable_polyhaven: bool = True,
        provider_id: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._active_proc is not None and self._active_proc.poll() is None:
                return {"ok": False, "error": "当前已有运行中的建图任务，请先停止或等待完成。"}

            scene_dir = self.data_dir / "rgbd_scenes" / scene_id
            if not scene_dir.is_dir():
                return {"ok": False, "error": f"RGB-D 场景不存在: {scene_id}"}

            rt_cfg = self.providers.resolve_runtime_config(
                provider_id=provider_id,
                model=model,
                reasoning_effort=reasoning_effort,
            )
            eff_model = rt_cfg["model"]
            eff_effort = rt_cfg["reasoning_effort"]

            if mode == "live" and not rt_cfg["api_key"] and "127.0.0.1" not in rt_cfg["base_url"] and "localhost" not in rt_cfg["base_url"]:
                return {"ok": False, "error": f"当前供应商「{rt_cfg['provider_name']}」尚未填写 API Key，请先在「模型与供应商」中配置。"}

            safe_name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", (run_name or "").strip()).strip("_")
            if not safe_name:
                safe_name = f"{'mock' if mode == 'mock' else 'route_a'}_{time.strftime('%H%M%S')}"
            out_dir = self.outputs_dir / "runs" / safe_name
            out_dir.mkdir(parents=True, exist_ok=True)

            # 自动复用已验证语义先验避免重复耗时
            prior_src = self.outputs_dir / "rgbd_mcp_route_a" / "prior"
            if prior_src.is_dir() and not (out_dir / "prior" / "rgbd_geometry_prior.json").is_file():
                (out_dir / "prior").mkdir(parents=True, exist_ok=True)
                for fn in ("rgbd_geometry_prior.json", "semantic_3d_overlay.png", "lidar_topdown_map.png"):
                    if (prior_src / fn).is_file():
                        shutil.copy2(prior_src / fn, out_dir / "prior" / fn)

            proc_env = os.environ.copy()
            if mode == "mock":
                # 零成本离线彩排：调用内置 L2 确定性彩排脚本写入真实 run 目录，同时演练所选思考强度映射
                inline = (
                    "import json, shutil\n"
                    "from pathlib import Path\n"
                    "from types import SimpleNamespace\n"
                    "from src.blender_sim.rgbd_mcp_agent import HarnessConfig, run_rgbd_mcp_real2sim\n"
                    f"out_dir = Path({str(out_dir)!r})\n"
                    f"scene_dir = Path({str(scene_dir)!r})\n"
                    "prior = json.loads((out_dir / 'prior' / 'rgbd_geometry_prior.json').read_text(encoding='utf-8'))\n"
                    "y_b, x_r, t_z = prior['walls'][0]['y_m'], prior['walls'][1]['x_m'], prior['primary_table']['surface_z_m']\n"
                    "def fc(cid, n, a): return SimpleNamespace(type='function_call', call_id=cid, name=n, arguments=json.dumps(a))\n"
                    "aud = {'n': 0}\n"
                    "def mock_aud(*_):\n"
                    "    aud['n'] += 1\n"
                    "    return {'approved': aud['n'] >= 2, 'visual_score_10': 8.8 if aud['n']>=2 else 6.8, 'critical_issues': [] if aud['n']>=2 else ['Light slightly bright'], 'required_fixes': [] if aud['n']>=2 else ['Tune area light to 130W']}\n"
                    "def mock_llm(turn, effort, msgs):\n"
                    "    if turn == 1:\n"
                    "        code = f'''import bpy\\ndef box(n,l,s): bpy.ops.mesh.primitive_cube_add(size=1.0,location=l,scale=s); bpy.context.active_object.name=n\\nbox(\"floor__main\",(0,-0.5,-0.02),(8,8,0.04))\\nbox(\"wall_back__main\",(0.3,{y_b}+0.05,1.3),(6,0.1,2.7))\\nbox(\"wall_right__main\",({x_r}+0.05,-0.5,1.3),(0.1,6,2.7))\\nbox(\"ceiling__slab\",(0,-0.5,2.55),(8,8,0.1))\\nbox(\"table_main__top\",(0,0,{t_z}-0.02),(1.08,1.08,0.04))\\nbox(\"table_main__leg_1\",(0,0,({t_z}-0.04)*0.5),(0.08,0.08,{t_z}-0.04))\\nbox(\"trash_bin__body\",(1.55,0.35,0.25),(0.3,0.2,0.5))\\nbox(\"chair_back_right__seat\",(1.55,0.35,0.65),(0.4,0.4,0.3))\\nbox(\"manip_cup\",(-0.05,0.0,{t_z}+0.06),(0.07,0.07,0.12))\\nbpy.ops.object.light_add(type=\"AREA\",location=(0,0,2.3)); bpy.context.active_object.data.energy=160.0\\n'''\n"
                    "        return {'input_tokens': 3200, 'cached_tokens': 0, 'output_tokens': 410, 'function_calls': [fc('m1','execute_blender_code',{'step_label':'stage1_initial_build','code':code}), fc('m2','finish_reconstruction',{'summary':'initial'})]}\n"
                    "    if turn == 2:\n"
                    "        code = f'''import bpy\\nbpy.data.objects[\"chair_back_right__seat\"].location=(1.05,0.20,0.15)\\nbpy.ops.mesh.primitive_cube_add(size=1.0,location=(0.20,0.10,{t_z}+0.05),scale=(0.06,0.06,0.10)); bpy.context.active_object.name=\"manip_sanitizer_bottle\"\\nbpy.context.view_layer.update()\\n'''\n"
                    "        return {'input_tokens': 4100, 'cached_tokens': 3080, 'output_tokens': 280, 'function_calls': [fc('m3','execute_blender_code',{'step_label':'stage2_fix_grounding_and_manip','code':code}), fc('m4','render_preview_and_depth_audit',{'tag':'stage2_grounded','samples':16,'render_overview':True}), fc('m5','finish_reconstruction',{'summary':'fixed grounding'})]}\n"
                    "    return {'input_tokens': 4600, 'cached_tokens': 3950, 'output_tokens': 190, 'function_calls': [fc('m6','execute_blender_code',{'step_label':'stage3_polish_light','code':'import bpy; [setattr(o.data,\"energy\",130.0) for o in bpy.context.scene.objects if o.type==\"LIGHT\"]'}), fc('m7','render_preview_and_depth_audit',{'tag':'stage3_polished','samples':16,'render_overview':True}), fc('m8','finish_reconstruction',{'summary':'approved sim-ready'})]}\n"
                    f"run_rgbd_mcp_real2sim(scene_dir=scene_dir, out_dir=out_dir, reasoning_effort={eff_effort!r}, config=HarnessConfig(max_turns_circuit_breaker=10, preview_samples=16, gate_check_samples=16, final_samples=24, enable_polyhaven=False, reasoning_effort={eff_effort!r}), llm_turn_fn=mock_llm, auditor_fn=mock_aud)\n"
                )
                cmd = [self._python_exe(), "-u", "-c", inline]
            else:
                # 注入活跃供应商的真实端点、密钥、模型与精确映射后的思考强度（仅存于子进程内存）
                proc_env["LLM_BASE_URL"] = rt_cfg["base_url"]
                proc_env["LLM_API_KEY"] = rt_cfg["api_key"]
                proc_env["LLM_MODEL"] = eff_model
                proc_env["LLM_REASONING_EFFORT"] = eff_effort
                cmd = [
                    self._python_exe(),
                    "-u",
                    "scripts/run_rgbd_mcp_real2sim.py",
                    "--scene-dir",
                    str(scene_dir),
                    "--out-dir",
                    str(out_dir),
                    "--model",
                    eff_model,
                    "--reasoning-effort",
                    eff_effort,
                ]
                if not enable_polyhaven:
                    cmd.append("--no-polyhaven")

            run_id = f"runs/{safe_name}"
            self._job_log_lines = [
                f"[STUDIO] Launching {mode.upper()} run -> {run_id}",
                f"[STUDIO] Provider={rt_cfg['provider_name']} | Model={eff_model} | Effort={eff_effort} | Wire={rt_cfg['wire_api']}",
            ]
            self._active_job = {
                "run_id": run_id,
                "mode": mode,
                "scene_id": scene_id,
                "provider_id": rt_cfg["provider_id"],
                "provider_name": rt_cfg["provider_name"],
                "model": eff_model,
                "reasoning_effort": eff_effort,
                "status": "running",
                "started_at": time.time(),
                "finished_at": None,
                "returncode": None,
            }
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                env=proc_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            self._active_proc = proc

        def _reader() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                clean = line.rstrip("\r\n")
                with self._lock:
                    self._job_log_lines.append(clean)
                    if len(self._job_log_lines) > 800:
                        self._job_log_lines = self._job_log_lines[-800:]
            rc = proc.wait()
            with self._lock:
                if self._active_job is not None:
                    self._active_job["returncode"] = rc
                    if self._active_job["status"] == "running":
                        self._active_job["status"] = "completed" if rc == 0 else "failed"
                    self._active_job["finished_at"] = time.time()

        threading.Thread(target=_reader, daemon=True).start()
        return {"ok": True, "run_id": run_id, "mode": mode}

    def stop_active_run(self) -> Dict[str, Any]:
        with self._lock:
            if self._active_proc is None or self._active_proc.poll() is not None:
                return {"ok": False, "error": "当前没有运行中的任务。"}
            try:
                self._active_proc.terminate()
            except Exception:
                pass
            if self._active_job is not None:
                self._active_job["status"] = "stopped"
                self._active_job["finished_at"] = time.time()
            self._job_log_lines.append("[STUDIO] Run terminated by user.")
            return {"ok": True}

    def get_active_job(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "job": dict(self._active_job) if self._active_job else None,
                "logs": list(self._job_log_lines[-250:]),
            }


def create_studio_handler(state: StudioState):
    class StudioRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # 保持控制台安静整洁
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, allow_range: bool = False) -> None:
            if not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            mime, _ = mimetypes.guess_type(str(path))
            ctype = mime or "application/octet-stream"
            if path.suffix.lower() == ".css":
                ctype = "text/css; charset=utf-8"
            elif path.suffix.lower() == ".js":
                ctype = "application/javascript; charset=utf-8"
            elif path.suffix.lower() == ".html":
                ctype = "text/html; charset=utf-8"

            size = path.stat().st_size
            range_hdr = self.headers.get("Range") if allow_range else None
            if range_hdr and range_hdr.startswith("bytes="):
                m = re.match(r"bytes=(\d+)-(\d*)", range_hdr)
                if m:
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                    end = min(end, size - 1)
                    if start <= end:
                        length = end - start + 1
                        self.send_response(HTTPStatus.PARTIAL_CONTENT)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                        self.send_header("Content-Length", str(length))
                        self.end_headers()
                        with open(path, "rb") as f:
                            f.seek(start)
                            self.wfile.write(f.read(length))
                        return

            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            if allow_range:
                self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path in ("/", "/index.html"):
                self._send_file(STATIC_DIR / "index.html")
                return
            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                target = STATIC_DIR / rel
                if not _is_within_root(target, [STATIC_DIR]):
                    self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                    return
                self._send_file(target)
                return
            if path == "/api/overview":
                self._send_json(
                    {
                        "repo_name": state.repo_root.name,
                        "runs": state.list_runs(),
                        "scenes": state.list_scenes(),
                        "active_job": state.get_active_job(),
                        "test_job": state.get_test_status(),
                        "provider_state": state.providers.get_public_state(),
                    }
                )
                return
            if path == "/api/providers":
                self._send_json(state.providers.get_public_state())
                return
            if path == "/api/model-capabilities":
                qs = parse_qs(parsed.query)
                mid = (qs.get("model") or [""])[0]
                wire = (qs.get("wire_api") or ["responses"])[0]
                eff = (qs.get("effort") or [None])[0]
                self._send_json(
                    {
                        "capabilities": infer_model_capabilities(mid, wire_api=wire),
                        "resolved": resolve_reasoning_request(mid, eff, wire_api=wire),
                    }
                )
                return
            if path == "/api/runs":
                self._send_json({"runs": state.list_runs()})
                return
            if path.startswith("/api/runs/"):
                run_id = path[len("/api/runs/"):].strip("/")
                detail = state.get_run_detail(run_id)
                if detail is None:
                    self._send_json({"error": f"Run not found: {run_id}"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json(detail)
                return
            if path == "/api/scenes":
                self._send_json({"scenes": state.list_scenes()})
                return
            if path == "/api/job":
                self._send_json(state.get_active_job())
                return
            if path == "/api/tests":
                self._send_json(state.get_test_status())
                return
            if path.startswith("/api/media/"):
                rel = path[len("/api/media/"):]
                # 显式拒绝任何包含 .. 或试图读取 .env 的请求
                if ".." in Path(rel).parts or rel.startswith("/"):
                    self.send_error(HTTPStatus.FORBIDDEN, "Path traversal blocked")
                    return
                target = state.repo_root / rel
                if not _is_within_root(target, state.allowed_media_roots):
                    self.send_error(HTTPStatus.FORBIDDEN, "Access outside allowed media roots blocked")
                    return
                self._send_file(target, allow_range=target.suffix.lower() == ".mp4")
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length).decode("utf-8", errors="ignore") if length > 0 else "{}"
            try:
                payload = json.loads(body) if body.strip() else {}
            except Exception:
                self._send_json({"ok": False, "error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/providers":
                res = state.providers.upsert_provider(payload, activate=bool(payload.get("activate", False)))
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/providers/select":
                res = state.providers.select_active(
                    provider_id=payload.get("provider_id"),
                    model=payload.get("model"),
                    reasoning_effort=payload.get("reasoning_effort"),
                )
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path.startswith("/api/providers/") and path.endswith("/test"):
                pid = path[len("/api/providers/"):-len("/test")].strip("/")
                res = state.providers.test_provider(pid)
                self._send_json(res, status=HTTPStatus.OK)
                return
            if path.startswith("/api/providers/") and path.endswith("/sync-env"):
                pid = path[len("/api/providers/"):-len("/sync-env")].strip("/")
                res = state.providers.sync_to_dotenv(pid)
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path.startswith("/api/providers/") and path.endswith("/delete"):
                pid = path[len("/api/providers/"):-len("/delete")].strip("/")
                res = state.providers.delete_provider(pid)
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/tests/run":
                suite = str(payload.get("suite", "pyramid"))
                self._send_json(state.start_tests(suite=suite))
                return
            if path == "/api/runs/start":
                res = state.start_run(
                    scene_id=str(payload.get("scene_id", "arkit_40753679_desk")),
                    mode=str(payload.get("mode", "mock")),
                    run_name=str(payload.get("run_name", "")),
                    reasoning_effort=payload.get("reasoning_effort"),
                    enable_polyhaven=bool(payload.get("enable_polyhaven", True)),
                    provider_id=payload.get("provider_id"),
                    model=payload.get("model"),
                )
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.CONFLICT)
                return
            if path == "/api/runs/stop":
                self._send_json(state.stop_active_run())
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    return StudioRequestHandler


def create_studio_server(repo_root: Path, host: str = "127.0.0.1", port: int = 8765) -> Tuple[ThreadingHTTPServer, StudioState]:
    state = StudioState(repo_root=repo_root)
    handler = create_studio_handler(state)
    server = ThreadingHTTPServer((host, int(port)), handler)
    return server, state
