"""
Closed-Loop Physics Parameter Calibrator (System Identification for Real2Sim).

Aligns simulated object trajectories (position + velocity under known push impulse)
against real-world observations by optimizing mass, sliding friction, and damping.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize


@dataclass
class CalibrationReport:
    true_params: Dict[str, float]
    initial_params: Dict[str, float]
    calibrated_params: Dict[str, float]
    initial_rmse_m: float
    calibrated_rmse_m: float
    error_reduction_pct: float
    num_evaluations: int
    loss_history: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _build_slide_mjcf(mass: float, friction: float, damping: float) -> str:
    return f"""
<mujoco model="physics_sysid_slide">
  <option timestep="0.005" gravity="0 0 -9.81" viscosity="{damping:.5f}"/>
  <worldbody>
    <geom name="table" type="plane" size="3 3 0.1" friction="{friction:.5f} 0.005 0.001" solref="0.006 1"/>
    <body name="probe_block" pos="-0.20 0.0 0.03">
      <freejoint name="block_free"/>
      <geom name="block_geom" type="box" size="0.035 0.035 0.03" mass="{mass:.5f}" friction="{friction:.5f} 0.005 0.001"/>
    </body>
  </worldbody>
</mujoco>
"""


class PhysicsCalibrator:
    """Optimizes MuJoCo rigid-body physics parameters against a target real-world trajectory."""

    def __init__(
        self,
        push_force_x: float = 1.85,
        push_duration_sec: float = 0.35,
        rollout_duration_sec: float = 1.40,
    ):
        import mujoco

        self._mj = mujoco
        self.push_force_x = push_force_x
        self.push_duration_sec = push_duration_sec
        self.rollout_duration_sec = rollout_duration_sec

    def simulate_push_trajectory(
        self, mass: float, friction: float, damping: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run a MuJoCo push-and-glide rollout and return (times, x_positions, x_velocities)."""
        xml = _build_slide_mjcf(mass, friction, damping)
        model = self._mj.MjModel.from_xml_string(xml)
        data = self._mj.MjData(model)

        dt = float(model.opt.timestep)
        n_steps = int(self.rollout_duration_sec / dt)
        times = np.zeros(n_steps, dtype=np.float64)
        xs = np.zeros(n_steps, dtype=np.float64)
        vs = np.zeros(n_steps, dtype=np.float64)

        bid = self._mj.mj_name2id(model, self._mj.mjtObj.mjOBJ_BODY, "probe_block")
        # Brief settle on tabletop so Coulomb normal force N = m*g is fully established
        for _ in range(15):
            self._mj.mj_step(model, data)
        x0 = float(data.qpos[0])

        for i in range(n_steps):
            t = i * dt
            # Apply horizontal push force at CoM plus linear viscous drag
            fx = self.push_force_x if t < self.push_duration_sec else 0.0
            vx = float(data.qvel[0])
            data.xfrc_applied[bid, 0] = fx - damping * vx
            self._mj.mj_step(model, data)
            times[i] = t
            xs[i] = -0.20 + (float(data.qpos[0]) - x0)
            vs[i] = float(data.qvel[0])

        return times, xs, vs

    def calibrate(
        self,
        true_params: Dict[str, float],
        initial_guess: Dict[str, float],
        bounds: Dict[str, List[float]],
        noise_std_m: float = 0.0015,
        seed: int = 7,
    ) -> Tuple[CalibrationReport, Dict[str, np.ndarray]]:
        """Run Real-vs-Sim trajectory optimization and return report + trajectories for plotting."""
        rng = np.random.default_rng(seed)
        t_real, x_real_clean, v_real_clean = self.simulate_push_trajectory(
            true_params["mass"], true_params["friction"], true_params["damping"]
        )
        # Simulate realistic RGB-D / tracker measurement noise on the real trajectory
        x_real_obs = x_real_clean + rng.normal(0.0, noise_std_m, size=x_real_clean.shape)
        v_real_obs = v_real_clean + rng.normal(0.0, noise_std_m * 4.0, size=v_real_clean.shape)

        _, x_init, v_init = self.simulate_push_trajectory(
            initial_guess["mass"], initial_guess["friction"], initial_guess["damping"]
        )
        init_rmse = float(np.sqrt(np.mean((x_init - x_real_obs) ** 2)))

        loss_history: List[float] = []
        b_list = [
            tuple(bounds["mass"]),
            tuple(bounds["friction"]),
            tuple(bounds["damping"]),
        ]

        def objective(theta: np.ndarray) -> float:
            m = float(np.clip(theta[0], b_list[0][0], b_list[0][1]))
            mu = float(np.clip(theta[1], b_list[1][0], b_list[1][1]))
            c = float(np.clip(theta[2], b_list[2][0], b_list[2][1]))
            _, x_sim, v_sim = self.simulate_push_trajectory(m, mu, c)
            pos_rmse = float(np.sqrt(np.mean((x_sim - x_real_obs) ** 2)))
            vel_rmse = float(np.sqrt(np.mean((v_sim - v_real_obs) ** 2)))
            loss = pos_rmse + 0.15 * vel_rmse
            loss_history.append(pos_rmse)
            return loss

        x0 = np.array(
            [initial_guess["mass"], initial_guess["friction"], initial_guess["damping"]],
            dtype=np.float64,
        )
        # Stage 1: coarse 3x3 latin scan over (mass, friction) to escape static-sticking deadzone
        best_theta = x0.copy()
        best_val = objective(best_theta)
        for m_c in np.linspace(b_list[0][0] + 0.15, b_list[0][1] - 0.35, 3):
            for mu_c in np.linspace(b_list[1][0] + 0.08, b_list[1][1] - 0.30, 3):
                cand = np.array([m_c, mu_c, 0.12], dtype=np.float64)
                val = objective(cand)
                if val < best_val:
                    best_val = val
                    best_theta = cand

        # Stage 2: Nelder-Mead local refinement from best coarse candidate
        res = minimize(
            objective,
            x0=best_theta,
            method="Nelder-Mead",
            bounds=b_list,
            options={"maxiter": 140, "xatol": 1e-3, "fatol": 1e-4},
        )

        cal_params = {
            "mass": round(float(res.x[0]), 4),
            "friction": round(float(res.x[1]), 4),
            "damping": round(float(res.x[2]), 4),
        }
        _, x_cal, v_cal = self.simulate_push_trajectory(
            cal_params["mass"], cal_params["friction"], cal_params["damping"]
        )
        cal_rmse = float(np.sqrt(np.mean((x_cal - x_real_obs) ** 2)))
        reduction = max(0.0, (1.0 - cal_rmse / max(1e-8, init_rmse)) * 100.0)

        report = CalibrationReport(
            true_params=true_params,
            initial_params=initial_guess,
            calibrated_params=cal_params,
            initial_rmse_m=round(init_rmse, 5),
            calibrated_rmse_m=round(cal_rmse, 5),
            error_reduction_pct=round(reduction, 2),
            num_evaluations=len(loss_history),
            loss_history=[round(v, 5) for v in loss_history],
        )
        trajectories = {
            "time": t_real,
            "x_real": x_real_obs,
            "x_init": x_init,
            "x_cal": x_cal,
            "v_real": v_real_obs,
            "v_init": v_init,
            "v_cal": v_cal,
        }
        return report, trajectories

    @staticmethod
    def save_calibration_figure(
        report: CalibrationReport,
        trajectories: Dict[str, np.ndarray],
        out_path: str | Path,
    ) -> None:
        """Render a publication-grade 2-panel Sim-to-Real physics calibration figure."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=150, facecolor="white")
        fig.suptitle(
            f"Closed-Loop Real2Sim Physics Calibration (Trajectory RMSE Reduced by {report.error_reduction_pct:.1f}%)",
            fontsize=12.5,
            fontweight="bold",
            color="#0F172A",
            y=0.98,
        )

        t = trajectories["time"]
        ax = axes[0]
        ax.plot(t, trajectories["x_real"] * 100, color="#0F172A", lw=2.4, label="Real Observed Trajectory")
        ax.plot(
            t,
            trajectories["x_init"] * 100,
            color="#EF4444",
            lw=2.0,
            ls="--",
            label=f"Before Calibration (RMSE={report.initial_rmse_m*100:.2f} cm)",
        )
        ax.plot(
            t,
            trajectories["x_cal"] * 100,
            color="#2563EB",
            lw=2.2,
            ls="-.",
            label=f"After Calibration (RMSE={report.calibrated_rmse_m*100:.2f} cm)",
        )
        ax.axvspan(0, 0.35, color="#DBEAFE", alpha=0.35, label="Push Impulse Window")
        ax.set_xlabel("Time (s)", fontsize=9.5)
        ax.set_ylabel("Object Displacement X (cm)", fontsize=9.5)
        ax.set_title("Trajectory Alignment (Real vs. Sim)", fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.2, loc="lower right")

        ax2 = axes[1]
        best_so_far = np.minimum.accumulate(np.array(report.loss_history)) * 100.0
        iters = np.arange(1, len(best_so_far) + 1)
        ax2.plot(iters, best_so_far, color="#059669", lw=2.3, label="Best Trajectory RMSE (cm)")
        ax2.fill_between(iters, best_so_far, color="#10B981", alpha=0.14)
        ax2.set_xlabel("Simulator Rollout Evaluations", fontsize=9.5)
        ax2.set_ylabel("Position RMSE (cm)", fontsize=9.5)
        ax2.set_title("Optimization Convergence & Identified Parameters", fontsize=10.5, fontweight="bold")
        ax2.grid(True, alpha=0.25)

        param_box = (
            "Parameter   Init  →  Calib  (True)\n"
            f"Mass (kg):  {report.initial_params['mass']:.2f}  →  {report.calibrated_params['mass']:.2f}  ({report.true_params['mass']:.2f})\n"
            f"Friction:   {report.initial_params['friction']:.2f}  →  {report.calibrated_params['friction']:.2f}  ({report.true_params['friction']:.2f})\n"
            f"Damping:    {report.initial_params['damping']:.2f}  →  {report.calibrated_params['damping']:.2f}  ({report.true_params['damping']:.2f})"
        )
        ax2.text(
            0.97,
            0.94,
            param_box,
            transform=ax2.transAxes,
            ha="right",
            va="top",
            fontsize=8.3,
            family="monospace",
            bbox=dict(facecolor="#F8FAFC", edgecolor="#CBD5E1", boxstyle="round,pad=0.45"),
        )
        ax2.legend(fontsize=8.5, loc="lower left")

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
