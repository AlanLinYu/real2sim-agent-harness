"""Core typed schemas for the Robot Agent Harness and Creation-Audit Loop."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class ObjectState:
    """Standardized 6D pose & geometric state of an object in simulation or real scene."""

    name: str
    position: List[float]  # [x, y, z] in meters
    quaternion: List[float]  # [w, x, y, z]
    size: List[float]  # full extents [dx, dy, dz] in meters
    color: str = "unknown"
    movable: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TaskSpec:
    """Formal task specification evaluated uniformly across adapters."""

    task_id: str
    instruction: str
    scene_preset: str
    target_object: str
    goal_region: str
    success_threshold_m: float = 0.055
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AuditFinding:
    """Single finding emitted by the static/runtime/physics auditor."""

    stage: str  # "static_ast" | "runtime_safety" | "physics_audit" | "task_eval"
    severity: str  # "ERROR" | "WARN" | "INFO"
    code: str
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AuditReport:
    """Structured report returned by the Creation-Audit Loop."""

    passed: bool
    findings: List[AuditFinding] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        if not self.findings:
            return "AUDIT PASSED (0 findings)"
        lines = [f"[{f.severity}][{f.stage}:{f.code}] {f.message}" for f in self.findings]
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "findings": [f.to_dict() for f in self.findings],
            "metrics": self.metrics,
        }


@dataclass
class ExecutionResult:
    """Outcome of a single generate -> audit -> execute iteration."""

    attempt: int
    reasoning: str
    code: str
    static_audit: AuditReport
    runtime_error: Optional[str] = None
    physics_audit: Optional[AuditReport] = None
    task_success: bool = False
    task_feedback: str = ""
    duration_sec: float = 0.0
    used_skill_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attempt": self.attempt,
            "reasoning": self.reasoning,
            "code": self.code,
            "static_audit": self.static_audit.to_dict(),
            "runtime_error": self.runtime_error,
            "physics_audit": self.physics_audit.to_dict() if self.physics_audit else None,
            "task_success": self.task_success,
            "task_feedback": self.task_feedback,
            "duration_sec": round(self.duration_sec, 4),
            "used_skill_id": self.used_skill_id,
        }


@dataclass
class SkillRecord:
    """Reusable verified code or Real2Sim pipeline skill persisted to disk."""

    skill_id: str
    name: str
    category: str  # "manipulation" | "real2sim"
    description: str
    tags: List[str]
    code_or_config: str
    verified_metrics: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
