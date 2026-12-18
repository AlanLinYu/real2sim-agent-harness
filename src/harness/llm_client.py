"""
Multimodal LLM Client (OpenAI-compatible) + Deterministic Offline Mock Policy Generator.

Supports any OpenAI-compatible VLM/MLLM (GPT-4o, GPT-5, GPT-6-Astra, Qwen-VL, Gemini, DeepSeek)
via `.env`, while also providing a rich `--mock-llm` mode that faithfully exercises
the Creation-Audit self-correction loop offline with zero API cost.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image

from .types import SkillRecord, TaskSpec


SYSTEM_PROMPT = """You are an expert Robotics Coding Agent inside a Creation-Audit Harness.
Your job is to write clean, safe Python code using ONLY the provided `robot` API to solve the tabletop manipulation task.

Available `robot` API:
- `robot.get_scene_objects() -> dict`  # {name: {"position": [x,y,z], "size": [dx,dy,dz], ...}}
- `robot.get_object_position(name: str) -> [x, y, z]`
- `robot.get_object_size(name: str) -> [dx, dy, dz]`
- `robot.get_ee_pose() -> (pos, quat)`
- `robot.move_to_pose(position: [x,y,z], quat=None, speed=0.5) -> bool`
- `robot.open_gripper() -> bool`
- `robot.close_gripper(force=35.0) -> bool`

Strict Safety Rules:
1. Keep all target positions strictly inside workspace bounds: x in [-0.35, 0.35], y in [-0.30, 0.30], z in [0.025, 0.45].
2. Only import `math`, `numpy`, or `time` if needed. Never access OS/files/eval/exec.
3. Always approach above an object (+0.12m Z), descend to object center Z, close_gripper(), lift to +0.16m Z, move above destination, descend cleanly, and open_gripper().
4. Output a single JSON object with keys `"reasoning"` (short plan) and `"python_code"` (executable Python script).
"""


def encode_rgb_base64(rgb: np.ndarray) -> str:
    img = Image.fromarray(rgb.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class MultimodalLLMClient:
    """Unified OpenAI-compatible VLM client with deterministic offline mock fallback."""

    def __init__(
        self,
        mock_mode: bool = True,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        simulate_audit_recovery: bool = True,
    ):
        self.mock_mode = mock_mode
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o")
        self.base_url = base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.simulate_audit_recovery = simulate_audit_recovery
        self._client = None

        if not self.mock_mode:
            if not self.api_key or self.api_key == "your_api_key_here":
                raise ValueError(
                    "LLM_API_KEY is not configured. Set it in .env or run with --mock-llm."
                )
            from openai import OpenAI

            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def generate_policy(
        self,
        task: TaskSpec,
        scene_objects: Dict[str, Any],
        rgb_frame: Optional[np.ndarray] = None,
        wrist_frame: Optional[np.ndarray] = None,
        workspace_desc: str = "x in [-0.35, 0.35], y in [-0.30, 0.30], z in [0.025, 0.45]",
        retrieved_skills: Optional[List[SkillRecord]] = None,
        previous_feedback: Optional[str] = None,
        attempt: int = 1,
    ) -> Tuple[str, str, Optional[str]]:
        """
        Return (reasoning, python_code, used_skill_id).
        """
        if self.mock_mode:
            return self._mock_generate_policy(
                task=task,
                scene_objects=scene_objects,
                retrieved_skills=retrieved_skills or [],
                previous_feedback=previous_feedback,
                attempt=attempt,
            )

        assert self._client is not None
        skill_ctx = ""
        if retrieved_skills:
            skill_ctx = "\n\nVerified Reusable Skills from SkillLibrary:\n"
            for sk in retrieved_skills:
                skill_ctx += f"- [{sk.skill_id}] {sk.description}\n```python\n{sk.code_or_config}\n```\n"

        user_text = (
            f"Task ID: {task.task_id}\n"
            f"Instruction: {task.instruction}\n"
            f"Target Object: {task.target_object}\n"
            f"Goal Region / Reference Object: {task.goal_region}\n"
            f"Active Workspace Safety Bounds: {workspace_desc}\n"
            f"Current Scene Objects JSON:\n{json.dumps(scene_objects, indent=2)}\n"
            f"{skill_ctx}"
        )
        if previous_feedback:
            user_text += (
                f"\n[CREATION-AUDIT FEEDBACK FROM ATTEMPT {attempt - 1}]\n"
                f"{previous_feedback}\n"
                f"Fix the bug/violation and regenerate complete executable Python code."
            )

        content: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
        if rgb_frame is not None:
            b64 = encode_rgb_base64(rgb_frame)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )
        if wrist_frame is not None:
            b64_w = encode_rgb_base64(wrist_frame)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64_w}"},
                }
            )

        sys_prompt = SYSTEM_PROMPT.replace(
            "x in [-0.35, 0.35], y in [-0.30, 0.30], z in [0.025, 0.45]",
            workspace_desc,
        )
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": content},
            ],
        )
        raw = resp.choices[0].message.content or ""
        reasoning, code = self._parse_response(raw)
        return reasoning, code, None

    @staticmethod
    def _parse_response(raw: str) -> Tuple[str, str]:
        text = raw.strip()
        try:
            # Extract JSON block if wrapped in markdown fence
            m = re.search(r"\{.*\}", text, re.S)
            if m:
                obj = json.loads(m.group(0))
                if "python_code" in obj:
                    return str(obj.get("reasoning", "")), str(obj["python_code"])
        except Exception:
            pass
        code_m = re.search(r"```python\s*(.*?)```", text, re.S)
        if code_m:
            return "Parsed Python block from MLLM response.", code_m.group(1).strip()
        return "Raw MLLM policy response.", text

    def _mock_generate_policy(
        self,
        task: TaskSpec,
        scene_objects: Dict[str, Any],
        retrieved_skills: List[SkillRecord],
        previous_feedback: Optional[str],
        attempt: int,
    ) -> Tuple[str, str, Optional[str]]:
        # If a matching verified skill exists for this exact task type, reuse it immediately!
        for sk in retrieved_skills:
            if task.scene_preset in sk.tags:
                return (
                    f"Retrieved verified skill '{sk.skill_id}' from SkillLibrary; zero-shot reuse on first attempt.",
                    sk.code_or_config,
                    sk.skill_id,
                )

        # Demonstrate Creation-Audit self-correction on attempt 1 when enabled
        if self.simulate_audit_recovery and attempt == 1 and previous_feedback is None:
            if task.scene_preset == "pick_and_place":
                bad_code = f"""# Attempt 1: intentionally probes below table safe Z to trigger SafetySandbox audit
tgt = robot.get_object_position("{task.target_object}")
robot.open_gripper()
robot.move_to_pose([tgt[0], tgt[1], 0.005], speed=0.6)
robot.close_gripper(force=35.0)
"""
                return (
                    "Attempt 1 (initial naive trajectory without workspace Z clearance guard).",
                    bad_code.strip(),
                    None,
                )
            elif task.scene_preset == "obstacle_clear":
                bad_code = """# Attempt 1: attempts forbidden os import caught by Static AST Auditor
import os
tgt = robot.get_object_position("red_cube")
robot.move_to_pose([tgt[0], tgt[1], 0.15])
"""
                return (
                    "Attempt 1 (contains non-whitelisted import caught by AST static audit).",
                    bad_code.strip(),
                    None,
                )

        # Clean, physically verified parametric policies (adapt dynamically to any scene coordinates & adapter!)
        is_franka = "franka" in task.task_id
        if task.scene_preset == "pick_and_place":
            grasp_z_min = "0.022" if is_franka else "0.032"
            place_z_expr = "max(0.036, goal[2] + tgt_size[2] * 0.60)" if is_franka else "max(0.045, goal[2] + tgt_size[2] * 0.55)"
            code = f"""# Verified zero-shot pick-and-place policy (adapter-agnostic)
tgt = robot.get_object_position("{task.target_object}")
goal = robot.get_object_position("{task.goal_region}")
tgt_size = robot.get_object_size("{task.target_object}")

grasp_z = max({grasp_z_min}, tgt[2])
place_z = {place_z_expr}

robot.open_gripper()
robot.move_to_pose([tgt[0], tgt[1], 0.17], speed=0.65)
robot.move_to_pose([tgt[0], tgt[1], grasp_z], speed=0.40)
robot.close_gripper(force=40.0)
robot.move_to_pose([tgt[0], tgt[1], 0.20], speed=0.50)
robot.move_to_pose([goal[0], goal[1], 0.20], speed=0.50)
robot.move_to_pose([goal[0], goal[1], place_z], speed=0.35)
robot.open_gripper()
robot.move_to_pose([goal[0], goal[1], 0.20], speed=0.65)
"""
            reason = (
                "Applied Creation-Audit feedback: clamped grasp Z inside workspace bounds and added safe lift/retreat waypoints."
                if previous_feedback
                else "Generated parametric pick-and-place trajectory using live object poses."
            )
            return reason, code.strip(), None

        if task.scene_preset == "stack_blocks":
            grasp_z_min = "0.022" if is_franka else "0.032"
            code = f"""# Verified zero-shot block stacking policy
top_pos = robot.get_object_position("{task.target_object}")
base_pos = robot.get_object_position("{task.goal_region}")
top_sz = robot.get_object_size("{task.target_object}")
base_sz = robot.get_object_size("{task.goal_region}")

grasp_z = max({grasp_z_min}, top_pos[2])
stack_z = base_pos[2] + base_sz[2] * 0.5 + top_sz[2] * 0.5 + 0.004

robot.open_gripper()
robot.move_to_pose([top_pos[0], top_pos[1], 0.18], speed=0.65)
robot.move_to_pose([top_pos[0], top_pos[1], grasp_z], speed=0.38)
robot.close_gripper(force=40.0)
robot.move_to_pose([top_pos[0], top_pos[1], 0.21], speed=0.50)
robot.move_to_pose([base_pos[0], base_pos[1], 0.21], speed=0.45)
robot.move_to_pose([base_pos[0], base_pos[1], stack_z], speed=0.25)
robot.open_gripper()
robot.move_to_pose([base_pos[0], base_pos[1], 0.22], speed=0.65)
"""
            return (
                "Computed vertical stack clearance from both bounding boxes for gentle frictional placement.",
                code.strip(),
                None,
            )

        # Multi-step obstacle clearing + pick-and-place
        drop_xy = "[0.22, -0.22]" if is_franka else "[-0.22, 0.16]"
        grasp_z_min = "0.022" if is_franka else "0.032"
        code = f"""# Verified multi-step reasoning policy: clear yellow obstacle first, then relocate target
obs = robot.get_object_position("yellow_obstacle")
tgt = robot.get_object_position("{task.target_object}")
goal = robot.get_object_position("{task.goal_region}")
tgt_sz = robot.get_object_size("{task.target_object}")

# Step 1: Move blocking obstacle out of the target corridor
robot.open_gripper()
robot.move_to_pose([obs[0], obs[1], 0.17], speed=0.65)
robot.move_to_pose([obs[0], obs[1], max({grasp_z_min}, obs[2])], speed=0.40)
robot.close_gripper(force=40.0)
robot.move_to_pose([obs[0], obs[1], 0.20], speed=0.55)
robot.move_to_pose([{drop_xy[1:-1]}, 0.20], speed=0.55)
robot.move_to_pose([{drop_xy[1:-1]}, 0.038], speed=0.38)
robot.open_gripper()
robot.move_to_pose([{drop_xy[1:-1]}, 0.20], speed=0.65)

# Step 2: Pick target cube and place onto green goal pad
robot.move_to_pose([tgt[0], tgt[1], 0.20], speed=0.65)
robot.move_to_pose([tgt[0], tgt[1], max({grasp_z_min}, tgt[2])], speed=0.40)
robot.close_gripper(force=40.0)
robot.move_to_pose([tgt[0], tgt[1], 0.20], speed=0.50)
robot.move_to_pose([goal[0], goal[1], 0.20], speed=0.50)
robot.move_to_pose([goal[0], goal[1], max(0.036, goal[2] + tgt_sz[2] * 0.60)], speed=0.35)
robot.open_gripper()
robot.move_to_pose([goal[0], goal[1], 0.20], speed=0.65)
"""
        reason = (
            "Removed forbidden import per AST audit; generated two-stage obstacle clearance + placement policy."
            if previous_feedback
            else "Generated two-stage obstacle clearance + placement policy."
        )
        return reason, code.strip(), None
