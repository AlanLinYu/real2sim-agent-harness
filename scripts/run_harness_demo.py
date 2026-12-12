"""CLI entry point for running the Robot Agent Harness Creation-Audit Loop demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adapters import BUILTIN_TASKS, KinematicMockAdapter, MuJoCoTabletopAdapter
from src.harness import (
    MultimodalLLMClient,
    RobotAgentHarness,
    SafetySandbox,
    SkillLibrary,
    WorkspaceBounds,
)
from src.utils import annotate_frame, save_gif


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run Robot Agent Harness Demo")
    parser.add_argument(
        "--task",
        choices=list(BUILTIN_TASKS.keys()),
        default="pick_and_place",
        help="Manipulation task preset",
    )
    parser.add_argument(
        "--adapter",
        choices=["mujoco", "kinematic_mock"],
        default="mujoco",
        help="Underlying simulator adapter",
    )
    parser.add_argument(
        "--mock-llm",
        action="store_true",
        help="Run offline deterministic policy generator (zero API cost)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-gif", type=str, default="")
    parser.add_argument("--no-skill-retrieval", action="store_true")
    args = parser.parse_args()

    bounds = WorkspaceBounds.from_yaml(ROOT / "configs" / "workspace_bounds.yaml")
    sandbox = SafetySandbox(bounds=bounds)
    skills = SkillLibrary(ROOT / "skills" / "skill_registry.json")

    if args.adapter == "mujoco":
        adapter = MuJoCoTabletopAdapter(
            record_video=bool(args.save_gif),
            render_width=480,
            render_height=360,
            frame_stride=6,
        )
    else:
        adapter = KinematicMockAdapter()

    llm = MultimodalLLMClient(
        mock_mode=args.mock_llm,
        simulate_audit_recovery=True,
    )

    harness = RobotAgentHarness(
        adapter=adapter,
        llm_client=llm,
        sandbox=sandbox,
        skill_library=skills,
        max_retries=3,
        use_skill_retrieval=not args.no_skill_retrieval,
        auto_distill_skill=True,
    )

    task = BUILTIN_TASKS[args.task]
    print(f"[Harness] Running task='{task.scene_preset}' on adapter='{adapter.adapter_name}' (mock_llm={args.mock_llm})")
    report = harness.run_task(task, seed=args.seed)

    out_dir = ROOT / "outputs" / "harness"
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"trace_{task.scene_preset}_{adapter.adapter_name}.json"
    trace_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for step in report["history"]:
        status = "SUCCESS" if step["task_success"] else "INTERCEPTED/RETRY"
        print(
            f"  Attempt {step['attempt']}: {status} | static_audit={step['static_audit']['passed']} "
            f"| feedback={step['task_feedback']}"
        )

    if args.save_gif and args.adapter == "mujoco":
        raw_frames = adapter.get_recorded_frames()
        if raw_frames:
            # Downsample slightly for smooth, compact GitHub-friendly GIF
            stride = max(1, len(raw_frames) // 70)
            sampled = raw_frames[::stride] + [raw_frames[-1]] * 10
            banner = f"Robot Agent Harness | Task: {task.scene_preset} | Attempts: {report['attempts']}"
            badge = "VERIFIED" if report["success"] else "FAILED"
            annotated = [annotate_frame(f, banner, badge_text=badge, badge_ok=report["success"]) for f in sampled]
            gif_path = Path(args.save_gif)
            if not gif_path.is_absolute():
                gif_path = ROOT / gif_path
            save_gif(annotated, gif_path, fps=16)
            print(f"[Harness] Saved annotated demo GIF -> {gif_path} ({len(annotated)} frames)")

    adapter.close()
    print(f"[Harness] Final Success: {report['success']} | Trace -> {trace_path}")


if __name__ == "__main__":
    main()
