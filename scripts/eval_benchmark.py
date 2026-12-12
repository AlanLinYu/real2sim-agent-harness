"""
Unified Evaluation Harness with Bootstrap 95% Confidence Intervals (Real2SimLab Style).

Evaluates 3 manipulation tasks x 5 random seeds across 2 adapters under Cold-Start vs. Warm Skill Reuse,
computing 1,000-resample Bootstrap 95% CIs for success rates and attempt efficiency.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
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


def bootstrap_ci(
    values: List[float], n_resamples: int = 1000, alpha: float = 0.05, seed: int = 42
) -> Tuple[float, float, float]:
    """Compute (mean, ci_low, ci_high) via non-parametric bootstrap resampling."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * alpha / 2.0))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return float(arr.mean()), lo, hi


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

    first_vals = [100.0 if r["first_try_success"] else 0.0 for r in records]
    final_vals = [100.0 if r["success"] else 0.0 for r in records]
    att_vals = [float(r["attempts"]) for r in records]

    f_mean, f_lo, f_hi = bootstrap_ci(first_vals)
    s_mean, s_lo, s_hi = bootstrap_ci(final_vals)
    a_mean, a_lo, a_hi = bootstrap_ci(att_vals)

    return {
        "adapter": adapter_name,
        "regime": regime,
        "episodes": len(records),
        "first_try_rate_pct": round(f_mean, 1),
        "first_try_ci95": [round(f_lo, 1), round(f_hi, 1)],
        "final_success_rate_pct": round(s_mean, 1),
        "final_success_ci95": [round(s_lo, 1), round(s_hi, 1)],
        "avg_attempts": round(a_mean, 2),
        "avg_attempts_ci95": [round(a_lo, 2), round(a_hi, 2)],
        "audit_interceptions": sum(r["audit_interceptions"] for r in records),
        "skill_reuse_hits": sum(1 for r in records if r["used_skill"] is not None),
    }


def save_scorecard_chart(rows: List[Dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [
        f"{r['adapter'].upper()}\n({'Cold-Start' if r['regime'] == 'cold_start' else 'Skill Reuse'})"
        for r in rows
    ]
    first_try = np.array([r["first_try_rate_pct"] for r in rows])
    first_err = np.array(
        [
            [max(0.0, r["first_try_rate_pct"] - r["first_try_ci95"][0]) for r in rows],
            [max(0.0, r["first_try_ci95"][1] - r["first_try_rate_pct"]) for r in rows],
        ]
    )
    final_ok = np.array([r["final_success_rate_pct"] for r in rows])
    attempts = np.array([r["avg_attempts"] for r in rows])
    att_err = np.array(
        [
            [max(0.0, r["avg_attempts"] - r["avg_attempts_ci95"][0]) for r in rows],
            [max(0.0, r["avg_attempts_ci95"][1] - r["avg_attempts"]) for r in rows],
        ]
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=150, facecolor="white")
    fig.suptitle(
        "Unified Evaluation Scorecard (15 Episodes/Regime, 1000-Resample Bootstrap 95% CI)",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )

    x = np.arange(len(labels))
    w = 0.34
    ax1 = axes[0]
    b1 = ax1.bar(
        x - w / 2,
        first_try,
        width=w,
        yerr=first_err,
        capsize=4,
        color="#94A3B8",
        label="1st-Attempt Success (% ± 95% CI)",
    )
    b2 = ax1.bar(
        x + w / 2,
        final_ok,
        width=w,
        color="#2563EB",
        label="Final Success After Audit Loop (%)",
    )
    ax1.set_ylim(0, 122)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_title("Zero-Shot vs. Post-Audit & Skill-Reuse Success", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8.0, loc="lower right")
    for bar, top_pad in zip(b1, first_err[1]):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + top_pad + 2.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax2 = axes[1]
    colors = ["#F59E0B", "#059669", "#F59E0B", "#059669"]
    b3 = ax2.bar(x, attempts, width=0.45, yerr=att_err, capsize=4, color=colors)
    ax2.set_ylim(0, max(attempts + att_err[1]) + 0.55)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Average Attempts per Task (± 95% CI)")
    ax2.set_title("Execution Efficiency (Lower is Better)", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    for bar, top_pad in zip(b3, att_err[1]):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + top_pad + 0.05, f"{h:.2f}x", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    bounds = WorkspaceBounds.from_yaml(ROOT / "configs" / "workspace_bounds.yaml")
    bench_skills_path = ROOT / "outputs" / "bench_skill_registry.json"
    if bench_skills_path.exists():
        bench_skills_path.unlink()
    skill_lib = SkillLibrary(bench_skills_path)

    seeds = [0, 1, 2, 3, 4]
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

    print("\n| Adapter | Regime | Episodes | 1st-Try (95% CI) | Final Success | Avg Attempts (95% CI) | Interceptions | Skill Hits |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| `{r['adapter']}` | `{r['regime']}` | {r['episodes']} | "
            f"{r['first_try_rate_pct']}% [{r['first_try_ci95'][0]}, {r['first_try_ci95'][1]}] | "
            f"**{r['final_success_rate_pct']}%** | "
            f"{r['avg_attempts']} [{r['avg_attempts_ci95'][0]}, {r['avg_attempts_ci95'][1]}] | "
            f"{r['audit_interceptions']} | {r['skill_reuse_hits']} |"
        )


if __name__ == "__main__":
    main()
