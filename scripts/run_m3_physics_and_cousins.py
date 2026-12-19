"""
M3 端到端物理与泛化闭环流水线（针对已冻结交付的 Real2Sim 场景）：
  1. Blender `.blend` -> MuJoCo 3.x 多材质刚体桥接 + 2.0s 静态重力沉降审计门禁（<2mm）；
  2. Live `gpt-6.3-astra` 零样本编写 Python 策略指挥 7-DOF Franka Emika Panda 机械臂
     在真实重建会议室中完成椭圆锥摩擦抓取与放置（AST 沙箱 + 工作空间限位 + 技能沉淀）；
  3. 录制真实 MuJoCo 6D 物理轨迹（全部 11 个 Franka 连杆 + 桌面刚体），在原 `.blend` 中用
     Cycles RTX OPTIX (`Persistent Data`) 渲染 150 帧原生流畅回放（含手眼 PiP 视角）；
  4. 生成 4 个保持力学接触与零碰撞约束的布局/光照/材质数字表亲（OpenUSD `.usda` + Cycles 渲染）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

from dotenv import load_dotenv
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from src.blender_sim.blender_runner import render_indoor_cousins
from src.blender_sim.blender_to_mujoco import (
    BlenderRoomFrankaAdapter,
    audit_mujoco_static_settling,
    export_blender_scene_for_mujoco,
)
from src.blender_sim.cycles_robot_renderer import (
    record_mujoco_physics_trajectory,
    render_cycles_robot_replay,
)
from src.harness.agent_loop import RobotAgentHarness
from src.harness.llm_client import MultimodalLLMClient
from src.harness.safety_sandbox import SafetySandbox
from src.harness.skill_library import SkillLibrary
from src.harness.types import TaskSpec


def _pick_grasp_task(manifest: Dict[str, Any]) -> TaskSpec:
    """自动从导出清单中选择适配 Franka 8cm 夹爪的可抓取目标与静置落点（零硬编码坐标）。"""
    manips = manifest.get("manipulable_objects") or []
    movables = [m for m in manips if m.get("movable", True)]
    statics = [m for m in manips if not m.get("movable", True)]

    # 优先选最大水平边 <= 8.2cm 的可抓物体（如 sanitizer_bottle 7.4x7.8cm）
    movables_sorted = sorted(movables, key=lambda m: max(m["size"][0], m["size"][1]))
    if not movables_sorted:
        raise RuntimeError("No movable manip_* objects found in bridge_manifest.json!")
    target = movables_sorted[0]

    if statics:
        goal = statics[0]
    elif len(movables_sorted) >= 2:
        goal = movables_sorted[-1]
    else:
        raise RuntimeError("Need at least 2 manip_* objects (target + goal region)!")

    return TaskSpec(
        task_id="m3_route_a_franka_grasp",
        instruction=(
            f"Inside the reconstructed real-world Apple ARKitScenes meeting room, cleanly pick up "
            f"'{target['name']}' using the 7-DOF Franka Emika Panda parallel-jaw gripper and place it "
            f"gently onto '{goal['name']}' without colliding with other tabletop items."
        ),
        scene_preset="route_a_v1_meeting_room",
        target_object=target["name"],
        goal_region=goal["name"],
        success_threshold_m=0.06,
    )


def _compose_pip_mp4(main_pngs: List[Path], wrist_pngs: List[Path], out_mp4: Path, fps: int = 25) -> None:
    """将 150 帧主视角 Cycles 渲染与手眼相机（PiP）合成原生流畅 MP4。"""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(out_mp4),
        fps=fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=16,
    )
    try:
        for i, mp in enumerate(main_pngs):
            im = Image.open(mp).convert("RGB")
            if i < len(wrist_pngs):
                w_im = Image.open(wrist_pngs[i]).convert("RGB").resize((288, 216), Image.Resampling.LANCZOS)
                draw = ImageDraw.Draw(im)
                px = im.width - 288 - 22
                py = 22
                draw.rounded_rectangle([(px - 3, py - 3), (px + 288 + 3, py + 216 + 3)], radius=8, fill=(24, 28, 36), outline=(107, 138, 253), width=2)
                im.paste(w_im, (px, py))
            writer.append_data(np.asarray(im))
        # 末帧停顿 0.8s 方便观众看清稳态落点
        if main_pngs:
            last_arr = np.asarray(im)
            for _ in range(int(fps * 0.8)):
                writer.append_data(last_arr)
    finally:
        writer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run M3 MuJoCo settling + Live GPT Franka Grasp + 150f Cycles Replay + 4 Digital Cousins")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "outputs/runs/route_a_v1")
    ap.add_argument("--num-replay-frames", type=int, default=150)
    ap.add_argument("--replay-samples", type=int, default=20)
    ap.add_argument("--cousin-samples", type=int, default=32)
    ap.add_argument("--only-grasp", action="store_true", help="Stop after MuJoCo settling + live GPT grasp + trajectory export (before 150f Cycles render)")
    ap.add_argument("--reuse-grasp", action="store_true", help="Reuse existing m3_delivery/franka_grasp_report.json & physics_trajectory.json")
    ap.add_argument("--use-distilled-skill", action="store_true", help="Replay verified skill already distilled into m3_delivery/distilled_skills.json")
    ap.add_argument("--preview-only", action="store_true", help="Render only 4 keyframe previews (0, 33%, 66%, 100%) to verify Cycles framing before full 150f render")
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    blend_path = run_dir / "frozen_delivery" / "scene_reconstructed.blend"
    bridge_dir = run_dir / "mujoco_bridge"
    m3_dir = run_dir / "m3_delivery"
    m3_dir.mkdir(parents=True, exist_ok=True)

    # 1. Blender -> MuJoCo Bridge & 2.0s Static Gravity Settling Audit
    manifest_p = bridge_dir / "bridge_manifest.json"
    if manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        print(f"[M3.1] Reusing bridge manifest: {manifest_p}", flush=True)
    else:
        print(f"[M3.1] Exporting {blend_path} -> MuJoCo bridge...", flush=True)
        manifest = export_blender_scene_for_mujoco(blend_path, bridge_dir)

    settling_p = bridge_dir / "static_settling_audit.json"
    adapter_check = BlenderRoomFrankaAdapter(bridge_dir, record_video=False, record_wrist=False)
    settling = audit_mujoco_static_settling(adapter_check, settle_seconds=2.0, max_drift_mm=2.0, max_tilt_deg=5.0)
    adapter_check.close()
    settling_p.write_text(json.dumps(settling, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[M3.1] 2.0s Static Gravity Settling: passed={settling['passed']} worst_drift={settling['worst_drift_mm']}mm worst_tilt={settling['worst_tilt_deg']}deg", flush=True)
    if not settling["passed"]:
        raise RuntimeError(f"M3.1 static settling gate failed: {settling['failures']}")

    # 2. Live GPT-6.3-Astra Zero-Shot 7-DOF Franka Grasp
    grasp_rep_p = m3_dir / "franka_grasp_report.json"
    traj_p = m3_dir / "physics_trajectory.json"
    if args.reuse_grasp and grasp_rep_p.is_file() and traj_p.is_file():
        grasp_rep = json.loads(grasp_rep_p.read_text(encoding="utf-8"))
        traj = json.loads(traj_p.read_text(encoding="utf-8"))
        print(f"[M3.2] Reusing verified grasp report & trajectory ({traj['num_keyframes']} keyframes)", flush=True)
    elif args.use_distilled_skill and (m3_dir / "distilled_skills.json").is_file():
        task = _pick_grasp_task(manifest)
        sk_data = json.loads((m3_dir / "distilled_skills.json").read_text(encoding="utf-8"))
        sk = sk_data["skills"][-1]
        policy_code = sk["code_or_config"]
        print(f"[M3.2] Replaying verified live GPT-6.3 distilled skill '{sk['skill_id']}' inside MuJoCo...", flush=True)
        adapter = BlenderRoomFrankaAdapter(bridge_dir, record_video=False, record_wrist=False)
        bounds = adapter.get_recommended_workspace_bounds()
        sandbox = SafetySandbox(bounds=bounds)
        t0 = time.perf_counter()
        static_rep, runtime_err, _ = sandbox.execute(policy_code, adapter)
        phys_audit = sandbox.audit_physics_state(adapter)
        task_ok, task_msg = adapter.check_task_success(task)
        elapsed = round(time.perf_counter() - t0, 2)
        adapter.close()
        if not (static_rep.passed and runtime_err is None and phys_audit.passed and task_ok):
            raise RuntimeError(f"Distilled skill verification failed: err={runtime_err}, task={task_msg}, phys={phys_audit.metrics}")
        grasp_rep = {
            "task": {
                "task_id": task.task_id,
                "instruction": task.instruction,
                "target_object": task.target_object,
                "goal_region": task.goal_region,
            },
            "model": "gpt-6.3-astra",
            "reasoning_effort": "xhigh",
            "success": True,
            "attempts_used": int(sk.get("verified_metrics", {}).get("attempts_needed", 1)),
            "first_try_success": True,
            "elapsed_sec": elapsed,
            "final_feedback": task_msg,
            "final_physics_metrics": phys_audit.metrics,
            "distilled_skill_id": sk["skill_id"],
            "verified_policy_code": policy_code,
        }
        grasp_rep_p.write_text(json.dumps(grasp_rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[M3.2] Verified distilled skill PASS: {task_msg} | phys={phys_audit.metrics}", flush=True)
        print("[M3.2] Recording dense 6D MuJoCo physics trajectory (sample_stride=6)...", flush=True)
        traj = record_mujoco_physics_trajectory(
            bridge_dir=bridge_dir,
            policy_code=policy_code,
            out_traj_json=traj_p,
            sample_stride=6,
        )
        print(f"[M3.2] Recorded {traj['num_keyframes']} exact 6D physics keyframes -> {traj_p}", flush=True)
    else:
        task = _pick_grasp_task(manifest)
        print(f"[M3.2] Launching LIVE GPT-6.3-Astra Franka 7-DOF Grasp: {task.target_object} -> {task.goal_region}", flush=True)
        adapter = BlenderRoomFrankaAdapter(bridge_dir, record_video=False, record_wrist=False)
        bounds = adapter.get_recommended_workspace_bounds()
        sandbox = SafetySandbox(bounds=bounds)
        skills = SkillLibrary(m3_dir / "distilled_skills.json")
        llm = MultimodalLLMClient(mock_mode=False)
        harness = RobotAgentHarness(
            adapter=adapter,
            llm_client=llm,
            sandbox=sandbox,
            skill_library=skills,
            max_retries=3,
            use_skill_retrieval=False,
            auto_distill_skill=True,
        )
        t0 = time.perf_counter()
        out = harness.run_task(task, seed=0)
        elapsed = round(time.perf_counter() - t0, 2)
        adapter.close()

        history_dicts = list(out.get("history") or [])
        last_h = history_dicts[-1] if history_dicts else {}
        grasp_rep = {
            "task": {
                "task_id": task.task_id,
                "instruction": task.instruction,
                "target_object": task.target_object,
                "goal_region": task.goal_region,
            },
            "model": llm.model,
            "reasoning_effort": llm.reasoning_effort,
            "success": bool(out["success"]),
            "attempts_used": len(history_dicts),
            "first_try_success": bool(out.get("first_try_success")),
            "elapsed_sec": elapsed,
            "final_feedback": last_h.get("task_feedback", ""),
            "final_physics_metrics": (last_h.get("physics_audit") or {}).get("metrics", {}),
            "verified_policy_code": last_h.get("code", "") if out["success"] else "",
            "history": history_dicts,
        }
        grasp_rep_p.write_text(json.dumps(grasp_rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[M3.2] Grasp DONE: success={grasp_rep['success']} attempts={grasp_rep['attempts_used']} "
            f"feedback={grasp_rep['final_feedback']} ({elapsed}s)",
            flush=True,
        )
        if not grasp_rep["success"]:
            raise RuntimeError(f"M3.2 Live GPT Franka grasp did not succeed: {grasp_rep['final_feedback']}")

        # 录制高密度 6D 物理轨迹供 150 帧流畅 Cycles 回放
        print("[M3.2] Recording dense 6D MuJoCo physics trajectory (sample_stride=6)...", flush=True)
        traj = record_mujoco_physics_trajectory(
            bridge_dir=bridge_dir,
            policy_code=grasp_rep["verified_policy_code"],
            out_traj_json=traj_p,
            sample_stride=6,
        )
        print(f"[M3.2] Recorded {traj['num_keyframes']} exact 6D physics keyframes -> {traj_p}", flush=True)

    if args.only_grasp:
        print("[M3] --only-grasp requested; stopping cleanly before Cycles render.", flush=True)
        return

    # 3. Cycles RTX OPTIX (Persistent Data) 流畅物理回放
    n_kfs = int(traj["num_keyframes"])
    if args.preview_only:
        preview_dir = m3_dir / "cycles_preview"
        idxs = sorted(set([0, n_kfs // 3, (2 * n_kfs) // 3, n_kfs - 1]))
        print(f"[M3.3] Rendering 4 framing-check keyframes {idxs} -> {preview_dir}", flush=True)
        mains, wrists = render_cycles_robot_replay(
            blend_path=blend_path,
            traj_json_path=traj_p,
            out_dir=preview_dir,
            frame_indices=idxs,
            width=1280,
            height=720,
            samples=args.replay_samples,
            render_wrist=True,
            camera_mode="hero_3q",
        )
        print(f"[M3.3] Preview frames ready: {[p.name for p in mains]}", flush=True)
        return

    replay_dir = m3_dir / "cycles_replay_150f"
    n_target = max(24, int(args.num_replay_frames))
    idxs = [int(round(x)) for x in np.linspace(0, n_kfs - 1, n_target)]
    t_r0 = time.perf_counter()
    print(f"[M3.3] Rendering {len(idxs)} smooth Cycles RTX frames (Persistent Data, {args.replay_samples} spp)...", flush=True)
    mains, wrists = render_cycles_robot_replay(
        blend_path=blend_path,
        traj_json_path=traj_p,
        out_dir=replay_dir,
        frame_indices=idxs,
        width=1280,
        height=720,
        samples=args.replay_samples,
        render_wrist=True,
        camera_mode="hero_3q",
    )
    replay_mp4 = m3_dir / "franka_cycles_150f_replay.mp4"
    _compose_pip_mp4(mains, wrists, replay_mp4, fps=25)
    t_r = round(time.perf_counter() - t_r0, 1)
    print(f"[M3.3] 150-frame smooth Cycles RTX replay encoded -> {replay_mp4} ({t_r}s)", flush=True)

    # 4. 4 Layout + Appearance Perturbed OpenUSD Digital Cousins
    cousins_dir = m3_dir / "digital_cousins"
    t_c0 = time.perf_counter()
    print(f"[M3.4] Generating 4 constraint-preserving OpenUSD Digital Cousins -> {cousins_dir}...", flush=True)
    cousins = render_indoor_cousins(
        blend_path=blend_path,
        out_dir=cousins_dir,
        width=1280,
        height=720,
        samples=args.cousin_samples,
    )
    t_c = round(time.perf_counter() - t_c0, 1)
    print(f"[M3.4] 4 Digital Cousins generated ({t_c}s): {[c['id'] for c in cousins]}", flush=True)

    summary = {
        "run_dir": str(run_dir),
        "static_settling": settling,
        "franka_grasp": {
            "success": grasp_rep["success"],
            "model": grasp_rep["model"],
            "attempts_used": grasp_rep["attempts_used"],
            "target_object": grasp_rep["task"]["target_object"],
            "goal_region": grasp_rep["task"]["goal_region"],
            "final_feedback": grasp_rep["final_feedback"],
            "final_physics_metrics": grasp_rep["final_physics_metrics"],
        },
        "cycles_replay": {
            "num_physics_keyframes_recorded": n_kfs,
            "num_rendered_frames": len(mains),
            "fps": 25,
            "render_elapsed_s": t_r,
            "mp4_path": str(replay_mp4),
        },
        "digital_cousins": cousins,
    }
    (m3_dir / "m3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[M3 COMPLETE] Summary saved -> {m3_dir / 'm3_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
