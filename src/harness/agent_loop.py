"""Main Robot Agent Harness orchestrating Perception -> CodeGen -> Audit -> Execute -> Skill Distillation."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from .base_adapter import BaseSimAdapter
from .llm_client import MultimodalLLMClient
from .safety_sandbox import SafetySandbox
from .skill_library import SkillLibrary
from .types import ExecutionResult, TaskSpec


class RobotAgentHarness:
    """
    Adapter-agnostic Creation-Audit Harness for zero-shot robotic code control.

    Flow per task:
      1. Perceive current RGB-D & structured object poses from any BaseSimAdapter.
      2. Retrieve relevant verified skills from SkillLibrary (if enabled).
      3. Query MultimodalLLMClient to synthesize executable Python policy code.
      4. Run Static AST Security Audit -> Safe Sandboxed Execution -> Post-Run Physics Audit -> Task Eval.
      5. On failure, feed structured audit diagnostics back to the Agent for self-correction.
      6. On success, distill the verified policy into SkillLibrary for future zero-shot reuse.
    """

    def __init__(
        self,
        adapter: BaseSimAdapter,
        llm_client: MultimodalLLMClient,
        sandbox: Optional[SafetySandbox] = None,
        skill_library: Optional[SkillLibrary] = None,
        max_retries: int = 3,
        use_skill_retrieval: bool = True,
        auto_distill_skill: bool = True,
    ):
        self.adapter = adapter
        self.llm = llm_client
        self.sandbox = sandbox or SafetySandbox()
        self.skill_library = skill_library
        self.max_retries = max_retries
        self.use_skill_retrieval = use_skill_retrieval
        self.auto_distill_skill = auto_distill_skill

    def run_task(self, task: TaskSpec, seed: int = 0) -> Dict[str, Any]:
        history: List[ExecutionResult] = []
        previous_feedback: Optional[str] = None
        retrieved_skills = (
            self.skill_library.retrieve(
                f"{task.instruction} {task.scene_preset}",
                category="manipulation",
                top_k=2,
            )
            if (self.skill_library is not None and self.use_skill_retrieval)
            else []
        )

        final_success = False
        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            self.adapter.reset(scene_preset=task.scene_preset, seed=seed)
            self.adapter.clear_recorded_frames()

            rgb, _ = self.adapter.get_rgb_depth()
            wrist_rgb = (
                self.adapter.get_wrist_rgb()
                if hasattr(self.adapter, "get_wrist_rgb")
                else None
            )
            b = self.sandbox.bounds
            ws_desc = f"x in [{b.x_min}, {b.x_max}], y in [{b.y_min}, {b.y_max}], z in [{b.z_min}, {b.z_max}]"
            scene_objs = {k: v.to_dict() for k, v in self.adapter.get_scene_objects().items()}

            reasoning, code, used_skill_id = self.llm.generate_policy(
                task=task,
                scene_objects=scene_objs,
                rgb_frame=rgb,
                wrist_frame=wrist_rgb,
                workspace_desc=ws_desc,
                retrieved_skills=retrieved_skills,
                previous_feedback=previous_feedback,
                attempt=attempt,
            )

            static_audit, runtime_error, _proxy = self.sandbox.execute(code, self.adapter)
            physics_audit = self.sandbox.audit_physics_state(self.adapter)

            task_ok = False
            task_msg = ""
            if static_audit.passed and runtime_error is None:
                task_ok, task_msg = self.adapter.check_task_success(task)
            else:
                task_msg = runtime_error or static_audit.summary()

            overall_ok = bool(static_audit.passed and runtime_error is None and physics_audit.passed and task_ok)
            duration = time.perf_counter() - t0

            res = ExecutionResult(
                attempt=attempt,
                reasoning=reasoning,
                code=code,
                static_audit=static_audit,
                runtime_error=runtime_error,
                physics_audit=physics_audit,
                task_success=overall_ok,
                task_feedback=task_msg,
                duration_sec=duration,
                used_skill_id=used_skill_id,
            )
            history.append(res)

            if overall_ok:
                final_success = True
                if (
                    self.skill_library is not None
                    and self.auto_distill_skill
                    and used_skill_id is None
                ):
                    self.skill_library.register(
                        skill_id=f"manip_{task.scene_preset}",
                        name=f"Manipulation Skill: {task.scene_preset}",
                        category="manipulation",
                        description=task.instruction,
                        tags=[task.scene_preset, task.target_object, "manipulation", "verified"],
                        code_or_config=code,
                        verified_metrics={
                            "adapter": self.adapter.adapter_name,
                            "attempts_needed": attempt,
                            "physics_audit": physics_audit.metrics,
                        },
                    )
                break

            # Assemble structured feedback for the next Creation-Audit self-correction cycle
            fb_parts = []
            if not static_audit.passed:
                fb_parts.append(f"Static AST Audit Failed:\n{static_audit.summary()}")
            if runtime_error:
                fb_parts.append(f"Runtime Safety/Execution Error:\n{runtime_error}")
            if not physics_audit.passed:
                fb_parts.append(f"Physics Health Audit Failed:\n{physics_audit.summary()}")
            if not task_ok and not runtime_error:
                fb_parts.append(f"Task Evaluation Failed: {task_msg}")
            previous_feedback = "\n".join(fb_parts)

        return {
            "task_id": task.task_id,
            "scene_preset": task.scene_preset,
            "adapter": self.adapter.adapter_name,
            "success": final_success,
            "attempts": len(history),
            "first_try_success": bool(history and history[0].task_success),
            "audit_interceptions": sum(
                1 for r in history if (not r.static_audit.passed) or (r.runtime_error is not None)
            ),
            "used_skill": history[-1].used_skill_id if history else None,
            "history": [r.to_dict() for r in history],
        }
