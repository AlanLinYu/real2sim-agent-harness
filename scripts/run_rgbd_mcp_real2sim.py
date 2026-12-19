"""
Real2Sim Agent Harness V2 CLI 入口：
真实 RGB-D -> 语义实例 3D 感知 (VLM+SAM+LiDAR) -> GPT-6.3-Astra × 官方 Blender-MCP 状态机
(3D 残差反投影 + CIE LAB 光度诊断 + BVHTree 穿模门禁 + Checkpoint 回滚 + 独立 VLM Auditor + GPT 自主终止)。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

from src.blender_sim.rgbd_mcp_agent import HarnessConfig, run_rgbd_mcp_real2sim


def main() -> None:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(description="Run zero-cheating Real2Sim Agent Harness V2 via official blender-mcp.")
    ap.add_argument("--scene-dir", type=Path, default=ROOT / "data/rgbd_scenes/arkit_40753679_desk")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/runs/route_a_v1")
    ap.add_argument("--circuit-breaker-turns", type=int, default=30, help="Silent host safety ceiling (never leaked to LLM prompt).")
    ap.add_argument("--model", type=str, default=None, help="Override LLM_MODEL (default from .env, e.g. gpt-6.3-astra)")
    ap.add_argument("--reasoning-effort", type=str, default=None, help="Override LLM_REASONING_EFFORT (default from .env, e.g. xhigh)")
    ap.add_argument("--target-plane-bias-cm", type=float, default=6.0, help="Max allowed median |signed_bias_cm| on primary wall/floor/table planes.")
    ap.add_argument("--target-coverage", type=float, default=99.5)
    ap.add_argument("--no-polyhaven", action="store_true")
    ap.add_argument("--resume-checkpoint", type=Path, default=None, help="Resume V2 loop cleanly from an existing verified .blend checkpoint")
    args = ap.parse_args()

    cfg = HarnessConfig(
        max_turns_circuit_breaker=args.circuit_breaker_turns,
        target_plane_bias_cm=args.target_plane_bias_cm,
        target_coverage_pct=args.target_coverage,
        enable_polyhaven=not args.no_polyhaven,
        reasoning_effort=args.reasoning_effort or HarnessConfig().reasoning_effort,
    )
    run_rgbd_mcp_real2sim(
        scene_dir=args.scene_dir,
        out_dir=args.out_dir,
        model_name=args.model,
        reasoning_effort=args.reasoning_effort,
        resume_checkpoint=args.resume_checkpoint,
        config=cfg,
    )


if __name__ == "__main__":
    main()
