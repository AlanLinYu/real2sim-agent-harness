"""
Safety Sandbox & Creation-Audit Engine (inspired by Gym-Anything's Creation-Audit Loop).

Provides three independent defense & verification layers:
1. Static AST Security Audit: blocks dangerous imports, IO, exec/eval, dunder access.
2. Runtime Safety Proxy: enforces 3D workspace bounding box & gripper force limits.
3. Physics Health Auditor: checks penetration, flying instability, and out-of-bounds drops.
"""

from __future__ import annotations

import ast
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import numpy as np
import yaml

from .base_adapter import BaseSimAdapter
from .types import AuditFinding, AuditReport, ObjectState


class SafetyViolationError(RuntimeError):
    """Raised when Agent-generated code attempts an unsafe physical or runtime action."""


@dataclass
class WorkspaceBounds:
    x_min: float = -0.35
    x_max: float = 0.35
    y_min: float = -0.30
    y_max: float = 0.30
    z_min: float = 0.025
    z_max: float = 0.45
    max_step_distance: float = 0.65
    max_gripper_force: float = 60.0
    max_code_lines: int = 120
    allowed_imports: Tuple[str, ...] = ("math", "numpy", "time")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "WorkspaceBounds":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        ws = data.get("workspace", {})
        sf = data.get("safety", {})
        return cls(
            x_min=float(ws.get("x_min", -0.35)),
            x_max=float(ws.get("x_max", 0.35)),
            y_min=float(ws.get("y_min", -0.30)),
            y_max=float(ws.get("y_max", 0.30)),
            z_min=float(ws.get("z_min", 0.025)),
            z_max=float(ws.get("z_max", 0.45)),
            max_step_distance=float(sf.get("max_step_distance", 0.65)),
            max_gripper_force=float(sf.get("max_gripper_force", 60.0)),
            max_code_lines=int(sf.get("max_code_lines", 120)),
            allowed_imports=tuple(sf.get("allowed_imports", ["math", "numpy", "time"])),
        )

    def check_point(self, pos: List[float]) -> Optional[str]:
        if len(pos) != 3:
            return f"Expected 3D position [x,y,z], got length {len(pos)}"
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
        if not all(math.isfinite(v) for v in (x, y, z)):
            return f"Non-finite coordinates detected: {pos}"
        if not (self.x_min <= x <= self.x_max):
            return f"X={x:.3f}m out of workspace bounds [{self.x_min}, {self.x_max}]"
        if not (self.y_min <= y <= self.y_max):
            return f"Y={y:.3f}m out of workspace bounds [{self.y_min}, {self.y_max}]"
        if not (self.z_min <= z <= self.z_max):
            return f"Z={z:.3f}m out of workspace bounds [{self.z_min}, {self.z_max}]"
        return None


FORBIDDEN_CALLS: Set[str] = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "input",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "breakpoint",
    "exit",
    "quit",
}


class SafeRobotProxy:
    """Thin runtime safety wrapper injected as `robot` inside the execution sandbox."""

    def __init__(self, adapter: BaseSimAdapter, bounds: WorkspaceBounds):
        self._adapter = adapter
        self._bounds = bounds
        self.action_log: List[Dict[str, Any]] = []

    def get_scene_objects(self) -> Dict[str, Dict[str, Any]]:
        objs: Dict[str, ObjectState] = self._adapter.get_scene_objects()
        return {k: v.to_dict() for k, v in objs.items()}

    def get_object_position(self, name: str) -> List[float]:
        objs = self._adapter.get_scene_objects()
        if name not in objs:
            raise KeyError(f"Unknown object '{name}'. Available: {list(objs.keys())}")
        return list(objs[name].position)

    def get_object_size(self, name: str) -> List[float]:
        objs = self._adapter.get_scene_objects()
        if name not in objs:
            raise KeyError(f"Unknown object '{name}'. Available: {list(objs.keys())}")
        return list(objs[name].size)

    def get_ee_pose(self) -> Tuple[List[float], List[float]]:
        return self._adapter.get_ee_pose()

    def move_to_pose(
        self,
        position: List[float],
        quat: Optional[List[float]] = None,
        speed: float = 0.5,
    ) -> bool:
        pos = [float(p) for p in position]
        err = self._bounds.check_point(pos)
        if err is not None:
            raise SafetyViolationError(f"WorkspaceBoundaryError: {err}")
        speed = max(0.1, min(1.0, float(speed)))
        ok = self._adapter.move_to_pose(pos, quat=quat, speed=speed)
        self.action_log.append({"action": "move_to_pose", "position": pos, "ok": ok})
        return ok

    def open_gripper(self) -> bool:
        ok = self._adapter.open_gripper()
        self.action_log.append({"action": "open_gripper", "ok": ok})
        return ok

    def close_gripper(self, force: float = 35.0) -> bool:
        force = float(force)
        if force < 0 or force > self._bounds.max_gripper_force:
            raise SafetyViolationError(
                f"GripperForceError: force={force}N exceeds limit [0, {self._bounds.max_gripper_force}]N"
            )
        ok = self._adapter.close_gripper(force=force)
        self.action_log.append({"action": "close_gripper", "force": force, "ok": ok})
        return ok


class SafetySandbox:
    """AST static code auditor + controlled execution harness + post-run physics auditor."""

    def __init__(self, bounds: Optional[WorkspaceBounds] = None):
        self.bounds = bounds or WorkspaceBounds()

    def audit_code_static(self, code: str) -> AuditReport:
        findings: List[AuditFinding] = []
        lines = code.strip().splitlines()
        if not lines:
            findings.append(
                AuditFinding("static_ast", "ERROR", "EMPTY_CODE", "Generated code is empty.")
            )
            return AuditReport(passed=False, findings=findings)

        if len(lines) > self.bounds.max_code_lines:
            findings.append(
                AuditFinding(
                    "static_ast",
                    "ERROR",
                    "CODE_TOO_LONG",
                    f"Code has {len(lines)} lines, exceeding limit {self.bounds.max_code_lines}.",
                )
            )

        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            findings.append(
                AuditFinding(
                    "static_ast",
                    "ERROR",
                    "SYNTAX_ERROR",
                    f"Line {exc.lineno}: {exc.msg}",
                )
            )
            return AuditReport(passed=False, findings=findings)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root not in self.bounds.allowed_imports:
                        findings.append(
                            AuditFinding(
                                "static_ast",
                                "ERROR",
                                "FORBIDDEN_IMPORT",
                                f"Import '{alias.name}' is not in whitelist {list(self.bounds.allowed_imports)}.",
                            )
                        )
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root not in self.bounds.allowed_imports:
                    findings.append(
                        AuditFinding(
                            "static_ast",
                            "ERROR",
                            "FORBIDDEN_IMPORT",
                            f"Import from '{node.module}' is not in whitelist {list(self.bounds.allowed_imports)}.",
                        )
                    )
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                    findings.append(
                        AuditFinding(
                            "static_ast",
                            "ERROR",
                            "FORBIDDEN_CALL",
                            f"Call to '{node.func.id}()' is blocked by safety sandbox.",
                        )
                    )
            elif isinstance(node, ast.Attribute):
                if node.attr.startswith("__") and node.attr.endswith("__"):
                    findings.append(
                        AuditFinding(
                            "static_ast",
                            "ERROR",
                            "DUNDER_ACCESS",
                            f"Dunder attribute access '{node.attr}' is prohibited.",
                        )
                    )

        passed = not any(f.severity == "ERROR" for f in findings)
        return AuditReport(
            passed=passed,
            findings=findings,
            metrics={"num_lines": len(lines), "ast_nodes": sum(1 for _ in ast.walk(tree))},
        )

    def audit_physics_state(self, adapter: BaseSimAdapter) -> AuditReport:
        """Gym-Anything style post-execution physical fidelity & stability audit."""
        metrics = adapter.get_physics_audit_metrics()
        findings: List[AuditFinding] = []

        max_pen = float(metrics.get("max_penetration_m", 0.0))
        if max_pen > 0.015:
            findings.append(
                AuditFinding(
                    "physics_audit",
                    "ERROR",
                    "EXCESSIVE_PENETRATION",
                    f"Severe inter-body penetration detected: {max_pen*1000:.1f}mm (> 15mm).",
                )
            )

        max_vel = float(metrics.get("max_object_speed_mps", 0.0))
        if max_vel > 2.5:
            findings.append(
                AuditFinding(
                    "physics_audit",
                    "ERROR",
                    "PHYSICS_INSTABILITY",
                    f"Object flying/instability detected: max speed {max_vel:.2f} m/s.",
                )
            )

        dropped = metrics.get("out_of_table_objects", [])
        if dropped:
            findings.append(
                AuditFinding(
                    "physics_audit",
                    "ERROR",
                    "OBJECT_DROPPED",
                    f"Objects fell off the workspace table: {dropped}",
                )
            )

        passed = not any(f.severity == "ERROR" for f in findings)
        return AuditReport(passed=passed, findings=findings, metrics=metrics)

    def execute(
        self,
        code: str,
        adapter: BaseSimAdapter,
        extra_helpers: Optional[Dict[str, Callable[..., Any]]] = None,
    ) -> Tuple[AuditReport, Optional[str], SafeRobotProxy]:
        """Run static AST audit, then execute in restricted globals with SafeRobotProxy."""
        static_report = self.audit_code_static(code)
        proxy = SafeRobotProxy(adapter, self.bounds)
        if not static_report.passed:
            return static_report, f"Blocked by static AST audit: {static_report.summary()}", proxy

        safe_builtins = {
            "abs": abs,
            "min": min,
            "max": max,
            "sum": sum,
            "len": len,
            "range": range,
            "enumerate": enumerate,
            "zip": zip,
            "sorted": sorted,
            "round": round,
            "float": float,
            "int": int,
            "str": str,
            "bool": bool,
            "list": list,
            "dict": dict,
            "tuple": tuple,
            "print": lambda *args, **kwargs: None,
        }

        def safe_import(name: str, *args: Any, **kwargs: Any) -> Any:
            root = name.split(".")[0]
            if root not in self.bounds.allowed_imports:
                raise SafetyViolationError(f"Blocked runtime import: {name}")
            return __import__(name, *args, **kwargs)

        safe_builtins["__import__"] = safe_import

        exec_globals: Dict[str, Any] = {
            "__builtins__": safe_builtins,
            "robot": proxy,
            "np": np,
            "math": math,
            "time": time,
        }
        if extra_helpers:
            exec_globals.update(extra_helpers)

        try:
            exec(compile(code, "<agent_policy>", "exec"), exec_globals, exec_globals)
            return static_report, None, proxy
        except Exception as exc:  # noqa: BLE001
            return static_report, f"{type(exc).__name__}: {exc}", proxy
