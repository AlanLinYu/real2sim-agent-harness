"""
Unified Evaluation Harness (inspired by Real2SimLab's Unified Scorecard).

Evaluates all tasks across multiple adapters (MuJoCo + KinematicMock) under two regimes:
  1. Cold-Start Creation-Audit Loop (no prior skills, tests safety interception & self-correction)
  2. Warm-Start Skill Reuse (retrieves distilled skills from SkillLibrary for 1st-try execution)

Outputs:
  - outputs/benchmark_scorecard.json
  - assets/benchmark_scorecard.png
  - Clean Markdown scorecard printed to stdout
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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


def run_suite(
    adapter_name: str,
    regime: str,
    skill_lib: SkillLibrary,
    bounds: WorkspaceBounds,
    seeds: List[int],
) -> Dict[str, Any]:
    adapter = MuJoCoTabletopAdapter(record_video=False) if adapter_name == "mujoco" else KinematicMockAdapter()
    use_skills = regime == "warm_skill_reuse"
    llm = MultimodalLLMClient(mock_mode=True, simulate_audit_recovery=True)
    harness = RobotAgentHarness(
        adapter=adapter,
        llm_client=llm,
        sandbox=SafetySandbox(bounds=bounds),
        skill_library=skill_lib,
        max_retries=3,
        use_skill_retrieval=use_skills,
        auto_distill_skill=True,
    )

    records = []
    for task in BUILTIN_TASKS.values():
        for seed in seeds:
            records.append(harness.run_task(task, seed=seed))
    adapter.close()

    total = len(records)
    first_try = sum(1 for r in records if r["first_try_success"])
    final_ok = sum(1 for r in records if r["success"])
    interceptions = sum(r["audit_interceptions"] for r in records)
    avg_attempts = float(np.mean([r["attempts"] for r in records]))
    skill_hits = sum(1 for r in records if r["used_skill"] is not None)

    return {
        "adapter": adapter_name,
        "regime": regime,
        "episodes": total,
        "first_try_rate_pct": round(100.0 * first_try / total, 1),
        "final_success_rate_pct": round(100.0 * final_ok / total, 1),
        "avg_attempts": round(avg_attempts, 2),
        "audit_interceptions": interceptions,
        "skill_reuse_hits": skill_hits,
    }


def save_scorecard_chart(rows: List[Dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [
        f"{r['adapter'].upper()}\n({'Cold-Start' if r['regime'] == 'cold_start' else 'Skill Reuse'})"
        for r in rows
    ]
    first_try = [r["first_try_rate_pct"] for r in rows]
    final_ok = [r["final_success_rate_pct"] for r in rows]
    attempts = [r["avg_attempts"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=150, facecolor="white")
    fig.suptitle(
        "Unified Evaluation Scorecard: Creation-Audit Self-Correction & Skill Reuse Across Adapters",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )

    x = np.arange(len(labels))
    w = 0.34
    ax1 = axes[0]
    b1 = ax1.bar(x - w / 2, first_try, width=w, color="#94A3B8", label="1st-Attempt Success (%)")
    b2 = ax1.bar(x + w / 2, final_ok, width=w, color="#2563EB", label="Final Success After Audit Loop (%)")
    ax1.set_ylim(0, 118)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_title("Zero-Shot vs. Post-Audit & Skill-Reuse Success", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8.2, loc="lower right")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax2 = axes[1]
    colors = ["#F59E0B", "#059669", "#F59E0B", "#059669"]
    b3 = ax2.bar(x, attempts, width=0.45, color=colors)
    ax2.set_ylim(0, max(attempts) + 0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Average Attempts per Task")
    ax2.set_title("Execution Efficiency (Lower is Better)", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.2f}x", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    bounds = WorkspaceBounds.from_yaml(ROOT / "configs" / "workspace_bounds.yaml")
    bench_skills_path = ROOT / "outputs" / "bench_skill_registry.json"
    if bench_skills_path.exists():
        bench_skills_path.unlink()
    skill_lib = SkillLibrary(bench_skills_path)

    seeds = [0, 1, 2]
    rows = [
        run_suite("mujoco", "cold_start", skill_lib, bounds, seeds),
        run_suite("mujoco", "warm_skill_reuse", skill_lib, bounds, seeds),
        run_suite("kinematic_mock", "cold_start", skill_lib, bounds, seeds),
        run_suite("kinematic_mock", "warm_skill_reuse", skill_lib, bounds, seeds),
    ]

    out_json = ROOT / "outputs" / "benchmark_scorecard.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    save_scorecard_chart(rows, ROOT / "assets" / "benchmark_scorecard.png")

    print("\n| Adapter | Regime | Episodes | 1st-Try Success | Final Success | Avg Attempts | Safety Interceptions | Skill Hits |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| `{r['adapter']}` | `{r['regime']}` | {r['episodes']} | "
            f"{r['first_try_rate_pct']}% | **{r['final_success_rate_pct']}%** | "
            f"{r['avg_attempts']} | {r['audit_interceptions']} | {r['skill_reuse_hits']} |"
        )


if __name__ == "__main__":
    main()
