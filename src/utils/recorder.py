"""Utility helpers for annotating and exporting simulation frames to GIF/MP4."""

from __future__ import annotations

from pathlib import Path
from typing import List
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw


def annotate_frame(frame: np.ndarray, banner_text: str, badge_text: str = "AUDIT PASS", badge_ok: bool = True) -> np.ndarray:
    """Add a clean dark HUD bar to simulation video frames for clear visual presentation."""
    img = Image.fromarray(frame.astype(np.uint8)).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, _ = img.size

    # Top translucent bar
    draw.rectangle([(0, 0), (w, 28)], fill=(15, 23, 42, 205))
    draw.text((10, 7), banner_text, fill=(248, 250, 252, 255))

    badge_color = (5, 150, 105, 235) if badge_ok else (220, 38, 38, 235)
    bw = max(86, len(badge_text) * 7 + 16)
    draw.rounded_rectangle([(w - bw - 8, 4), (w - 8, 24)], radius=4, fill=badge_color)
    draw.text((w - bw, 7), badge_text, fill=(255, 255, 255, 255))

    out = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(out)


def save_gif(frames: List[np.ndarray], out_path: str | Path, fps: int = 18) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("Cannot save GIF: frame buffer is empty.")
    duration_ms = int(1000 / max(1, fps))
    imageio.mimsave(out_path, frames, duration=duration_ms, loop=0)
    return out_path
