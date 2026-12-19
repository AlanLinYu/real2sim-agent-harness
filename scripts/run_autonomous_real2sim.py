"""CLI entry point for Zero-Handholding Autonomous Real2Sim Reconstruction (`gpt-6.3-astra xhigh` × Blender 4.2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from src.blender_sim.autonomous_real2sim import run_autonomous_indoor_real2sim


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Zero-Handholding Autonomous Real2Sim Reconstruction")
    parser.add_argument(
        "--photo",
        type=str,
        default=str(ROOT / "data" / "indoor_scenes" / "nordic_living_room.jpg"),
        help="Input real indoor photograph",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "outputs" / "autonomous_real2sim"),
        help="Output directory for autonomous blueprint, modules, renders, and OpenUSD exports",
    )
    parser.add_argument("--critique-rounds", type=int, default=1, help="Number of autonomous visual self-critique rounds")
    parser.add_argument("--samples", type=int, default=56, help="Cycles OPTIX render samples")
    args = parser.parse_args()

    report = run_autonomous_indoor_real2sim(
        photo_path=Path(args.photo),
        out_dir=Path(args.out_dir),
        num_critique_rounds=args.critique_rounds,
        samples=args.samples,
    )
    last = report["iterations"][-1]
    print(
        "\n=== AUTONOMOUS ZERO-HANDHOLDING REAL2SIM COMPLETE ===\n",
        json.dumps(
            {
                "human_coordinates_in_prompt": report["human_coordinates_in_prompt"],
                "human_post_edits": report["human_post_edits"],
                "total_reasoning_tokens": report["total_reasoning_tokens"],
                "total_auto_repairs": report["total_auto_repairs"],
                "iterations": [
                    {
                        "iter": it["iteration"],
                        "ssim": it["metrics"]["ssim"],
                        "color_corr": it["metrics"]["color_corr"],
                        "spatial_grid": it["metrics"]["spatial_grid"],
                        "meshes": (it["audit"] or {}).get("num_meshes"),
                        "render": it["render_main"],
                    }
                    for it in report["iterations"]
                ],
                "final_blend": last["blend_path"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
