"""
One-command Real-World Video-to-Sim Demo (Google DeepMind Physics-IQ 4K Video + Meta SAM ViT-B CUDA).

Automatically downloads the public Physics-IQ `balls-collide` clip if missing, runs Meta SAM ViT-B
on GPU/CPU, calibrates MuJoCo elastic collision & rolling friction, exports OpenUSD (.usda),
and renders both the trajectory convergence figure and 3-panel comparison video.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.real2sim.real_video_sam_pipeline import DEFAULT_SAM_CKPT, RealVideoSAMPipeline


PHYSICS_IQ_URL = (
    "https://storage.googleapis.com/physics-iq-benchmark/full-videos/take-1/30FPS/"
    "0032_full-videos_30FPS_perspective-center_take-1_trimmed-balls-collide.mp4"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Real-World Physics-IQ Video -> SAM -> MuJoCo SysID")
    parser.add_argument(
        "--video",
        type=str,
        default=str(ROOT / "data" / "real_videos" / "physics_iq_balls_collide.mp4"),
    )
    parser.add_argument("--sam-checkpoint", type=str, default=str(DEFAULT_SAM_CKPT))
    args = parser.parse_args()

    vid_path = Path(args.video)
    if not vid_path.exists():
        vid_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[Download] Fetching public Google DeepMind Physics-IQ 4K clip -> {vid_path} ...")
        urllib.request.urlretrieve(PHYSICS_IQ_URL, vid_path)

    pipe = RealVideoSAMPipeline(sam_checkpoint=Path(args.sam_checkpoint))
    report, info = pipe.run_full_real_video_calibration(
        video_path=vid_path,
        out_dir=ROOT / "outputs" / "real2sim_physics_iq",
        assets_dir=ROOT / "assets",
    )
    rep_path = ROOT / "outputs" / "real2sim_physics_iq" / "real_video_sam_report.json"
    rep_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps(report.to_dict(), indent=2))
    print(f"[Done] 3-panel clip -> {info['mp4_path']}")


if __name__ == "__main__":
    main()
