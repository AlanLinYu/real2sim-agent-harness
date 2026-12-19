"""
Real2Sim Studio — 模型供应商管理与思考强度能力映射引擎（参考 CC-Switch 与 OpenCode 架构）。

核心能力：
1. 模型思考强度（Reasoning Effort）统一能力推导与请求参数映射：
   - GPT-6.x / GPT-5.x / Astra / Codex -> 支持 none / low / medium / high / xhigh（精确映射到 Responses API `reasoning` 或 Chat Completions）
   - OpenAI o1 / o3 / o4 -> 支持 low / medium / high（自动将 xhigh 安全钳制到 high）
   - Claude 3.7 / 4.x -> 支持 off / low / medium / high / max（附带 thinking budget 映射）
   - Gemini 2.5 / 3.x -> 支持 minimal / low / medium / high
   - DeepSeek-R1 / QwQ 原生推理模型 -> `auto`（自动推理，不传非法 effort 字段）
   - 普通非推理模型（如 gpt-4o / deepseek-chat）-> `supports_reasoning=False`（禁用参数避免 API 400）
2. 本地多供应商配置中心（`.studio_providers.json`，已加入 `.gitignore`，严禁入库）：
   - 首次加载自动从 `.env` 导入当前配置作为默认活跃供应商；
   - 内置 8 套主流与中转预设（参考 CC-Switch / OpenCode）；
   - API Key 在所有对外响应中强制脱敏（仅返回 `api_key_masked` 与 `has_api_key`）；
   - 支持实时连通性检测、往返延迟（ms）测速与 `/models` 自动拉取；
   - 支持原子化一键同步至 `.env`（同步前自动备份 `.env.bak`）。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request
import uuid


# 思考强度统一中文展示标签
EFFORT_LABELS: Dict[str, Dict[str, str]] = {
    "none": {"label": "关闭思考", "short": "关闭", "desc": "不启用扩展思考，最快响应"},
    "off": {"label": "关闭思考", "short": "关闭", "desc": "关闭扩展思考预算"},
    "minimal": {"label": "极简思考", "short": "minimal", "desc": "极低推理开销"},
    "low": {"label": "轻度思考", "short": "low", "desc": "轻量推理，兼顾速度与成本"},
    "medium": {"label": "均衡思考", "short": "medium", "desc": "常规建模与代码修改推荐"},
    "high": {"label": "深度思考", "short": "high", "desc": "复杂几何/多步纠错推荐"},
    "xhigh": {"label": "极致思考 (xhigh)", "short": "xhigh", "desc": "最高推理深度，适合主建图与终审"},
    "max": {"label": "最高预算 (max)", "short": "max", "desc": "最大思考 Token 预算"},
    "auto": {"label": "原生自动推理", "short": "auto", "desc": "模型原生内置思考链，无需调节档位"},
}


# 内置供应商快速预设模板（参考 CC-Switch & OpenCode）
PROVIDER_PRESETS: List[Dict[str, Any]] = [
    {
        "preset_id": "openai_responses_relay",
        "name": "OpenAI 中转 / Astra (Responses)",
        "badge": "推荐 · 支持缓存",
        "base_url": "https://api.openai.com/v1",
        "wire_api": "responses",
        "requires_key": True,
        "models": ["gpt-6.3-astra", "gpt-5.4", "gpt-5.3-codex", "o3"],
        "default_model": "gpt-6.3-astra",
        "default_effort": "xhigh",
        "notes": "适配 GPT-6.3-Astra / GPT-5.x Responses API 流式工具调用与 Codex 风格前缀缓存",
    },
    {
        "preset_id": "openai_official",
        "name": "OpenAI 官方",
        "badge": "Official",
        "base_url": "https://api.openai.com/v1",
        "wire_api": "responses",
        "requires_key": True,
        "models": ["gpt-5.4", "gpt-5.3-codex", "o3", "o4-mini", "gpt-4o"],
        "default_model": "gpt-5.4",
        "default_effort": "high",
        "notes": "OpenAI 官方端点，完整支持 Responses API 与多档 reasoning.effort",
    },
    {
        "preset_id": "openrouter",
        "name": "OpenRouter 聚合",
        "badge": "多模型聚合",
        "base_url": "https://openrouter.ai/api/v1",
        "wire_api": "chat_completions",
        "requires_key": True,
        "models": ["openai/gpt-5.4", "anthropic/claude-sonnet-4-5", "google/gemini-2.5-pro", "deepseek/deepseek-r1"],
        "default_model": "openai/gpt-5.4",
        "default_effort": "high",
        "notes": "一个 Key 切换 OpenAI / Claude / Gemini / DeepSeek 全部主流模型",
    },
    {
        "preset_id": "anthropic_compat",
        "name": "Anthropic / Claude 兼容",
        "badge": "Claude",
        "base_url": "https://api.anthropic.com/v1",
        "wire_api": "chat_completions",
        "requires_key": True,
        "models": ["claude-opus-4-6", "claude-sonnet-4-5", "claude-3-7-sonnet"],
        "default_model": "claude-sonnet-4-5",
        "default_effort": "high",
        "notes": "支持 Claude 4.x / 3.7 思考预算分级映射",
    },
    {
        "preset_id": "gemini_compat",
        "name": "Google Gemini (OpenAI 兼容)",
        "badge": "Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "wire_api": "chat_completions",
        "requires_key": True,
        "models": ["gemini-2.5-pro", "gemini-2.5-flash", "gemini-3-pro"],
        "default_model": "gemini-2.5-pro",
        "default_effort": "high",
        "notes": "Google AI Studio OpenAI 兼容网关，支持多模态视觉与思考档位",
    },
    {
        "preset_id": "deepseek",
        "name": "DeepSeek 官方",
        "badge": "国产推理",
        "base_url": "https://api.deepseek.com/v1",
        "wire_api": "chat_completions",
        "requires_key": True,
        "models": ["deepseek-reasoner", "deepseek-chat"],
        "default_model": "deepseek-reasoner",
        "default_effort": "auto",
        "notes": "DeepSeek R1 原生推理模型（自动跳过非法 effort 字段）",
    },
    {
        "preset_id": "dashscope",
        "name": "阿里云百炼 / Qwen",
        "badge": "DashScope",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "wire_api": "chat_completions",
        "requires_key": True,
        "models": ["qwen-vl-max", "qwq-plus", "qwen-max"],
        "default_model": "qwen-vl-max",
        "default_effort": "none",
        "notes": "通义千问多模态与 QwQ 推理端点",
    },
    {
        "preset_id": "ollama_local",
        "name": "本地 Ollama / vLLM",
        "badge": "本地免费",
        "base_url": "http://127.0.0.1:11434/v1",
        "wire_api": "chat_completions",
        "requires_key": False,
        "models": ["qwen2.5-vl:7b", "deepseek-r1:14b", "llama3.2-vision"],
        "default_model": "qwen2.5-vl:7b",
        "default_effort": "none",
        "notes": "局域网/本机开源模型推理，无需外部 API Key",
    },
]


def normalize_base_url(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    if not u:
        return "https://api.openai.com/v1"
    if not u.endswith("/v1") and "/v1/" not in u and not u.endswith("/openai"):
        return f"{u}/v1"
    return u


def mask_api_key(key: str) -> str:
    k = (key or "").strip()
    if not k:
        return ""
    if len(k) <= 8:
        return "•" * len(k)
    return f"{k[:5]}••••{k[-4:]}"


def infer_model_capabilities(model_id: str, wire_api: str = "responses") -> Dict[str, Any]:
    """
    参考 OpenCode 模型能力描述表，自动推导指定模型的思考强度档位、默认档位与参数映射策略。
    """
    raw = (model_id or "").strip()
    low = raw.lower()
    # 去掉 OpenRouter 前缀以便按模型家族匹配
    short = low.split("/", 1)[-1] if "/" in low else low

    # 1. GPT-6.x / Astra / GPT-5.x / Codex 系列
    if any(tok in short for tok in ("gpt-6", "astra", "gpt-5", "codex")):
        is_xhigh_native = any(tok in short for tok in ("gpt-6", "astra", "codex", "gpt-5.2", "gpt-5.3", "gpt-5.4", "pro"))
        levels = ["none", "low", "medium", "high", "xhigh"] if is_xhigh_native else ["none", "low", "medium", "high"]
        default_eff = "xhigh" if any(tok in short for tok in ("gpt-6", "astra", "codex")) else "high"
        return {
            "model_id": raw,
            "family": "openai_gpt5_6",
            "supports_reasoning": True,
            "supports_vision": True,
            "supports_prompt_cache": wire_api == "responses",
            "effort_levels": levels,
            "default_effort": default_eff,
            "effort_options": [
                {"value": lv, **EFFORT_LABELS.get(lv, {"label": lv, "short": lv, "desc": ""})}
                for lv in levels
            ],
            "param_hint": "Responses API `reasoning.effort`" if wire_api == "responses" else "Chat `reasoning_effort`",
        }

    # 2. OpenAI o1 / o3 / o4 系列
    if re.match(r"^o[134]($|[-_])", short):
        levels = ["low", "medium", "high"]
        return {
            "model_id": raw,
            "family": "openai_o",
            "supports_reasoning": True,
            "supports_vision": not short.startswith("o1-mini"),
            "supports_prompt_cache": wire_api == "responses",
            "effort_levels": levels,
            "default_effort": "high",
            "effort_options": [
                {"value": lv, **EFFORT_LABELS.get(lv, {"label": lv, "short": lv, "desc": ""})}
                for lv in levels
            ],
            "param_hint": "o-series `reasoning.effort` (low/medium/high)",
        }

    # 3. Claude 3.7 / 4.x 扩展思考系列
    if "claude" in short and any(tok in short for tok in ("3-7", "3.7", "4-", "4.", "opus-4", "sonnet-4", "haiku-4")):
        levels = ["off", "low", "medium", "high", "max"]
        return {
            "model_id": raw,
            "family": "claude_thinking",
            "supports_reasoning": True,
            "supports_vision": True,
            "supports_prompt_cache": True,
            "effort_levels": levels,
            "default_effort": "high",
            "effort_options": [
                {"value": lv, **EFFORT_LABELS.get(lv, {"label": lv, "short": lv, "desc": ""})}
                for lv in levels
            ],
            "param_hint": "Claude Thinking Budget (off / 2k / 8k / 16k / 32k)",
        }

    # 4. Gemini 2.5 / 3.x 思考系列
    if "gemini" in short and any(tok in short for tok in ("2.5", "2-5", "3-", "3.", "thinking")):
        levels = ["minimal", "low", "medium", "high"]
        return {
            "model_id": raw,
            "family": "gemini_thinking",
            "supports_reasoning": True,
            "supports_vision": True,
            "supports_prompt_cache": False,
            "effort_levels": levels,
            "default_effort": "high",
            "effort_options": [
                {"value": lv, **EFFORT_LABELS.get(lv, {"label": lv, "short": lv, "desc": ""})}
                for lv in levels
            ],
            "param_hint": "Gemini Thinking Level (minimal / low / medium / high)",
        }

    # 5. DeepSeek-R1 / Reasoner / QwQ 原生内置思考模型
    if any(tok in short for tok in ("reasoner", "deepseek-r1", "qwq", "r1:")):
        levels = ["auto"]
        return {
            "model_id": raw,
            "family": "native_reasoner",
            "supports_reasoning": True,
            "supports_vision": False,
            "supports_prompt_cache": False,
            "effort_levels": levels,
            "default_effort": "auto",
            "effort_options": [
                {"value": "auto", **EFFORT_LABELS["auto"]},
            ],
            "param_hint": "原生思考链（自动省略 effort 参数避免报错）",
        }

    # 6. 标准非思考模型（gpt-4o, deepseek-chat, qwen-vl-max 等）
    return {
        "model_id": raw,
        "family": "standard",
        "supports_reasoning": False,
        "supports_vision": any(tok in short for tok in ("4o", "4.1", "vl", "vision", "claude", "gemini")),
        "supports_prompt_cache": False,
        "effort_levels": [],
        "default_effort": "none",
        "effort_options": [],
        "param_hint": "标准模型（不支持思考强度调节，请求时自动省略 reasoning 字段）",
    }


def resolve_reasoning_request(
    model_id: str,
    requested_effort: Optional[str],
    wire_api: str = "responses",
    is_routine_turn: bool = False,
) -> Dict[str, Any]:
    """
    将用户/配置请求的思考强度精准映射为真实 API 调用参数，绝不传递非法档位、绝不反向篡改用户的低档设定！

    返回字典：
    - `effective_effort`: 规范化后的最终生效档位（如 "xhigh" / "medium" / "none" / "auto"）
    - `responses_reasoning`: 供 `cli.responses.stream(..., reasoning=...)` 使用的字典，或 `None`（省略参数）
    - `thinking_budget_tokens`: 供 Claude 兼容端点使用的思考预算 token 数，或 `None`
    - `clamped_from`: 若因模型能力上限发生了安全钳制（如 o3 请求 xhigh -> high），记录原值供日志透明展示
    """
    caps = infer_model_capabilities(model_id, wire_api=wire_api)
    if not caps["supports_reasoning"]:
        return {
            "effective_effort": "none",
            "responses_reasoning": None,
            "thinking_budget_tokens": None,
            "clamped_from": requested_effort if requested_effort not in (None, "", "none", "off") else None,
        }

    levels: List[str] = caps["effort_levels"]
    req = (requested_effort or caps["default_effort"]).strip().lower()
    clamped_from: Optional[str] = None

    if levels == ["auto"]:
        return {
            "effective_effort": "auto",
            "responses_reasoning": None,
            "thinking_budget_tokens": None,
            "clamped_from": None,
        }

    # 显式关闭思考
    if req in ("none", "off", "0", "false"):
        if "none" in levels or "off" in levels:
            eff = "none" if "none" in levels else "off"
            return {
                "effective_effort": eff,
                "responses_reasoning": None,
                "thinking_budget_tokens": 0 if caps["family"] == "claude_thinking" else None,
                "clamped_from": None,
            }
        # 强制思考模型（如 o3）不支持完全关闭 -> 钳制到最低档
        clamped_from = req
        req = levels[0]

    # 档位安全对齐（支持跨模型族自动降级/对齐）
    alias_map = {
        "max": "xhigh" if "xhigh" in levels else ("high" if "high" in levels else levels[-1]),
        "xhigh": "xhigh" if "xhigh" in levels else ("max" if "max" in levels else ("high" if "high" in levels else levels[-1])),
        "minimal": "minimal" if "minimal" in levels else ("low" if "low" in levels else levels[0]),
    }
    eff = req if req in levels else alias_map.get(req, caps["default_effort"])
    if eff != req:
        clamped_from = req

    # 仅当用户选择了最高档 xhigh 且处于纯常规中间查询轮时，温和降至 high 节省耗时；
    # 严禁像旧代码那样把用户手动选的 low/medium 强行拉高到 high！
    if is_routine_turn and eff == "xhigh" and "high" in levels:
        eff = "high"

    # 映射到具体 wire 参数
    budget_map = {"off": 0, "none": 0, "minimal": 1024, "low": 2048, "medium": 8192, "high": 16384, "xhigh": 24576, "max": 32768}
    thinking_budget = budget_map.get(eff) if caps["family"] == "claude_thinking" else None

    # OpenAI Responses API 标准 reasoning 对象
    api_eff = "high" if (eff == "max" and wire_api == "responses") else eff
    responses_reasoning = None if api_eff in ("none", "off", "auto") else {"effort": api_eff, "summary": "auto"}

    return {
        "effective_effort": eff,
        "responses_reasoning": responses_reasoning,
        "thinking_budget_tokens": thinking_budget,
        "clamped_from": clamped_from,
    }


def _read_dotenv_raw(env_path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not env_path.is_file():
        return out
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


class ProviderRegistry:
    """
    本地多供应商配置中心（`.studio_providers.json`）。
    - 绝不在 API 响应中回传明文 API Key；
    - 自动导入 `.env` 作为初始活跃供应商；
    - 支持 CRUD、切换活跃供应商/模型/思考强度、延迟测速、拉取 `/models` 及一键同步 `.env`。
    """

    def __init__(self, repo_root: Path):
        self.repo_root = Path(repo_root).resolve()
        self.store_path = self.repo_root / ".studio_providers.json"
        self.env_path = self.repo_root / ".env"
        self._data = self._load_or_bootstrap()

    def _load_or_bootstrap(self) -> Dict[str, Any]:
        if self.store_path.is_file():
            try:
                raw = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("providers"), list) and raw["providers"]:
                    return raw
            except Exception:
                pass

        # 首次启动：无感导入当前 .env 成为默认活跃供应商
        env_vals = _read_dotenv_raw(self.env_path)
        base_url = (env_vals.get("LLM_BASE_URL") or os.getenv("LLM_BASE_URL") or "https://api.openai.com/v1").strip()
        api_key = (env_vals.get("LLM_API_KEY") or os.getenv("LLM_API_KEY") or "").strip()
        model = (env_vals.get("LLM_MODEL") or os.getenv("LLM_MODEL") or "gpt-6.3-astra").strip()
        effort = (env_vals.get("LLM_REASONING_EFFORT") or os.getenv("LLM_REASONING_EFFORT") or "xhigh").strip()

        default_models = [model]
        for extra in ("gpt-6.3-astra", "gpt-5.4", "gpt-5.3-codex"):
            if extra not in default_models:
                default_models.append(extra)

        default_provider = {
            "id": "env_default",
            "name": "当前 .env 供应商",
            "preset_id": "openai_responses_relay",
            "base_url": base_url,
            "api_key": api_key,
            "wire_api": "responses",
            "models": default_models,
            "default_model": model,
            "default_effort": effort,
            "notes": "自动从本地 .env 导入，可在「模型与供应商」中自由新增、测速或一键切换",
            "last_test": None,
            "updated_at": time.time(),
        }
        data = {
            "version": 1,
            "active_provider_id": "env_default",
            "active_model": model,
            "active_effort": effort,
            "providers": [default_provider],
        }
        self._save(data)
        return data

    def _save(self, data: Optional[Dict[str, Any]] = None) -> None:
        payload = data if data is not None else self._data
        tmp = self.store_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.store_path)

    def _find_provider(self, provider_id: str) -> Optional[Dict[str, Any]]:
        for p in self._data.get("providers", []):
            if p.get("id") == provider_id:
                return p
        return None

    def _sanitize_provider(self, p: Dict[str, Any]) -> Dict[str, Any]:
        wire = p.get("wire_api") or "responses"
        models = list(p.get("models") or [])
        if p.get("default_model") and p["default_model"] not in models:
            models.insert(0, p["default_model"])
        model_caps = {m: infer_model_capabilities(m, wire_api=wire) for m in models}
        return {
            "id": p["id"],
            "name": p.get("name") or p["id"],
            "preset_id": p.get("preset_id") or "custom",
            "base_url": p.get("base_url") or "",
            "normalized_base_url": normalize_base_url(p.get("base_url") or ""),
            "has_api_key": bool((p.get("api_key") or "").strip()),
            "api_key_masked": mask_api_key(p.get("api_key") or ""),
            "wire_api": wire,
            "models": models,
            "model_capabilities": model_caps,
            "default_model": p.get("default_model") or (models[0] if models else ""),
            "default_effort": p.get("default_effort") or "high",
            "notes": p.get("notes") or "",
            "last_test": p.get("last_test"),
            "updated_at": p.get("updated_at"),
        }

    def get_public_state(self) -> Dict[str, Any]:
        providers = [self._sanitize_provider(p) for p in self._data.get("providers", [])]
        active_pid = self._data.get("active_provider_id")
        active_p = next((p for p in providers if p["id"] == active_pid), providers[0] if providers else None)
        active_model = self._data.get("active_model") or (active_p["default_model"] if active_p else "gpt-6.3-astra")
        active_wire = active_p["wire_api"] if active_p else "responses"
        active_caps = infer_model_capabilities(active_model, wire_api=active_wire)
        resolved = resolve_reasoning_request(active_model, self._data.get("active_effort"), wire_api=active_wire)

        return {
            "active_provider_id": active_p["id"] if active_p else None,
            "active_model": active_model,
            "active_effort": resolved["effective_effort"],
            "active_capabilities": active_caps,
            "active_reasoning_preview": resolved,
            "providers": providers,
            "presets": PROVIDER_PRESETS,
            "effort_labels": EFFORT_LABELS,
        }

    def resolve_runtime_config(
        self,
        provider_id: Optional[str] = None,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
    ) -> Dict[str, Any]:
        """仅供后端内部启动子进程时解析真实密钥与最终映射参数（不暴露到 HTTP）。"""
        pid = provider_id or self._data.get("active_provider_id")
        p = self._find_provider(pid) if pid else None
        if p is None and self._data.get("providers"):
            p = self._data["providers"][0]
        if p is None:
            raise ValueError("尚未配置任何模型供应商。")

        chosen_model = (model or self._data.get("active_model") or p.get("default_model") or "gpt-6.3-astra").strip()
        wire = p.get("wire_api") or "responses"
        resolved = resolve_reasoning_request(chosen_model, reasoning_effort or self._data.get("active_effort") or p.get("default_effort"), wire_api=wire)
        return {
            "provider_id": p["id"],
            "provider_name": p.get("name") or p["id"],
            "base_url": normalize_base_url(p.get("base_url") or ""),
            "raw_base_url": (p.get("base_url") or "").strip(),
            "api_key": (p.get("api_key") or "").strip(),
            "wire_api": wire,
            "model": chosen_model,
            "reasoning_effort": resolved["effective_effort"],
            "resolved_reasoning": resolved,
        }

    def upsert_provider(self, payload: Dict[str, Any], activate: bool = False) -> Dict[str, Any]:
        pid = (payload.get("id") or "").strip()
        existing = self._find_provider(pid) if pid else None

        name = (payload.get("name") or "").strip()
        if not name:
            return {"ok": False, "error": "供应商名称不能为空"}
        base_url = (payload.get("base_url") or "").strip()
        if not base_url:
            return {"ok": False, "error": "Base URL 不能为空"}
        if not (base_url.startswith("http://") or base_url.startswith("https://")):
            return {"ok": False, "error": "Base URL 必须以 http:// 或 https:// 开头"}

        wire_api = str(payload.get("wire_api") or "responses").strip().lower()
        if wire_api not in ("responses", "chat_completions"):
            wire_api = "responses"

        raw_models = payload.get("models")
        if isinstance(raw_models, str):
            models = [m.strip() for m in re.split(r"[,\n;]+", raw_models) if m.strip()]
        elif isinstance(raw_models, list):
            models = [str(m).strip() for m in raw_models if str(m).strip()]
        else:
            models = []
        # 去重保序
        dedup_models: List[str] = []
        for m in models:
            if m not in dedup_models:
                dedup_models.append(m)

        default_model = (payload.get("default_model") or (dedup_models[0] if dedup_models else "")).strip()
        if default_model and default_model not in dedup_models:
            dedup_models.insert(0, default_model)
        if not dedup_models:
            return {"ok": False, "error": "请至少添加一个模型 ID（例如 gpt-6.3-astra 或 gpt-5.4）"}

        # 密钥：编辑已有供应商时，若留空则保留原密钥
        incoming_key = payload.get("api_key")
        if incoming_key is not None and str(incoming_key).strip():
            api_key = str(incoming_key).strip()
        elif existing is not None:
            api_key = existing.get("api_key") or ""
        else:
            api_key = ""

        caps = infer_model_capabilities(default_model, wire_api=wire_api)
        resolved_eff = resolve_reasoning_request(default_model, payload.get("default_effort") or caps["default_effort"], wire_api=wire_api)

        record = {
            "id": existing["id"] if existing else f"prov_{uuid.uuid4().hex[:8]}",
            "name": name,
            "preset_id": (payload.get("preset_id") or (existing.get("preset_id") if existing else "custom")).strip(),
            "base_url": base_url,
            "api_key": api_key,
            "wire_api": wire_api,
            "models": dedup_models,
            "default_model": default_model,
            "default_effort": resolved_eff["effective_effort"],
            "notes": (payload.get("notes") or "").strip(),
            "last_test": existing.get("last_test") if existing else None,
            "updated_at": time.time(),
        }

        if existing is not None:
            idx = self._data["providers"].index(existing)
            self._data["providers"][idx] = record
        else:
            self._data["providers"].append(record)

        if activate or len(self._data["providers"]) == 1:
            self._data["active_provider_id"] = record["id"]
            self._data["active_model"] = record["default_model"]
            self._data["active_effort"] = record["default_effort"]
        elif self._data.get("active_provider_id") == record["id"]:
            # 若当前修改的就是活跃供应商，保证活跃模型仍在列表中
            if self._data.get("active_model") not in record["models"]:
                self._data["active_model"] = record["default_model"]
            eff_sync = resolve_reasoning_request(self._data["active_model"], self._data.get("active_effort"), wire_api=wire_api)
            self._data["active_effort"] = eff_sync["effective_effort"]

        self._save()
        return {"ok": True, "provider": self._sanitize_provider(record), "state": self.get_public_state()}

    def delete_provider(self, provider_id: str) -> Dict[str, Any]:
        providers = self._data.get("providers", [])
        if len(providers) <= 1:
            return {"ok": False, "error": "至少需保留 1 个模型供应商配置"}
        target = self._find_provider(provider_id)
        if target is None:
            return {"ok": False, "error": f"未找到供应商：{provider_id}"}
        providers.remove(target)
        if self._data.get("active_provider_id") == provider_id:
            nxt = providers[0]
            self._data["active_provider_id"] = nxt["id"]
            self._data["active_model"] = nxt.get("default_model") or (nxt["models"][0] if nxt.get("models") else "")
            self._data["active_effort"] = nxt.get("default_effort") or "high"
        self._save()
        return {"ok": True, "state": self.get_public_state()}

    def select_active(
        self,
        provider_id: Optional[str] = None,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
    ) -> Dict[str, Any]:
        pid = provider_id or self._data.get("active_provider_id")
        p = self._find_provider(pid) if pid else None
        if p is None:
            return {"ok": False, "error": f"供应商不存在：{pid}"}

        wire = p.get("wire_api") or "responses"
        chosen_model = (model or (self._data.get("active_model") if pid == self._data.get("active_provider_id") else p.get("default_model")) or p.get("default_model")).strip()
        if chosen_model and chosen_model not in p.get("models", []):
            p.setdefault("models", []).append(chosen_model)

        req_eff = reasoning_effort if reasoning_effort is not None else (
            self._data.get("active_effort") if (pid == self._data.get("active_provider_id") and chosen_model == self._data.get("active_model")) else None
        )
        resolved = resolve_reasoning_request(chosen_model, req_eff, wire_api=wire)

        self._data["active_provider_id"] = p["id"]
        self._data["active_model"] = chosen_model
        self._data["active_effort"] = resolved["effective_effort"]
        p["default_model"] = chosen_model
        p["default_effort"] = resolved["effective_effort"]
        self._save()
        return {"ok": True, "state": self.get_public_state()}

    def test_provider(self, provider_id: str, timeout_s: float = 12.0) -> Dict[str, Any]:
        """参考 CC-Switch：检测供应商连通性、测算往返延迟（ms）并尝试拉取 `/models` 列表。"""
        p = self._find_provider(provider_id)
        if p is None:
            return {"ok": False, "error": f"供应商不存在：{provider_id}"}

        base = normalize_base_url(p.get("base_url") or "")
        url = f"{base}/models"
        headers = {"Accept": "application/json", "User-Agent": "Real2Sim-Studio/1.0"}
        api_key = (p.get("api_key") or "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(url, headers=headers, method="GET")
        t0 = time.perf_counter()
        result: Dict[str, Any]
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                raw = resp.read().decode("utf-8", errors="ignore")
                discovered: List[str] = []
                try:
                    j = json.loads(raw)
                    items = j.get("data") if isinstance(j, dict) else (j if isinstance(j, list) else [])
                    for it in items:
                        if isinstance(it, dict) and it.get("id"):
                            discovered.append(str(it["id"]))
                        elif isinstance(it, str):
                            discovered.append(it)
                    discovered = sorted(set(discovered))[:120]
                except Exception:
                    pass
                result = {
                    "ok": True,
                    "http_status": resp.status,
                    "latency_ms": latency_ms,
                    "endpoint": url,
                    "discovered_models": discovered,
                    "model_count": len(discovered),
                    "checked_at": time.time(),
                    "message": f"连通正常 ({resp.status}) · {latency_ms}ms · 发现 {len(discovered)} 个模型",
                }
        except urllib.error.HTTPError as e:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            err_body = e.read().decode("utf-8", errors="ignore")[:220]
            # 某些中转站关闭了 GET /models 但返回 404/405 说明网络与域名可达，如实报告状态码
            result = {
                "ok": False,
                "http_status": e.code,
                "latency_ms": latency_ms,
                "endpoint": url,
                "discovered_models": [],
                "model_count": 0,
                "checked_at": time.time(),
                "message": f"HTTP {e.code} ({latency_ms}ms): {err_body or e.reason}",
            }
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            result = {
                "ok": False,
                "http_status": None,
                "latency_ms": latency_ms,
                "endpoint": url,
                "discovered_models": [],
                "model_count": 0,
                "checked_at": time.time(),
                "message": f"连接失败 ({latency_ms}ms): {exc}",
            }

        p["last_test"] = {k: v for k, v in result.items() if k != "discovered_models"}
        self._save()
        return {**result, "state": self.get_public_state()}

    def sync_to_dotenv(self, provider_id: str) -> Dict[str, Any]:
        """参考 CC-Switch：原子化将选中供应商同步写入 `.env`（先自动备份 `.env.bak`），使 CLI 脚本无缝生效。"""
        p = self._find_provider(provider_id)
        if p is None:
            return {"ok": False, "error": f"供应商不存在：{provider_id}"}

        updates = {
            "LLM_BASE_URL": (p.get("base_url") or "").strip(),
            "LLM_API_KEY": (p.get("api_key") or "").strip(),
            "LLM_MODEL": (p.get("default_model") or "").strip(),
            "LLM_REASONING_EFFORT": (p.get("default_effort") or "high").strip(),
        }
        if self.env_path.is_file():
            shutil.copy2(self.env_path, self.repo_root / ".env.bak")
            lines = self.env_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        else:
            lines = []

        seen = set()
        new_lines: List[str] = []
        for line in lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                k = stripped.split("=", 1)[0].strip()
                if k in updates:
                    new_lines.append(f"{k}={updates[k]}")
                    seen.add(k)
                    continue
            new_lines.append(line)
        for k, v in updates.items():
            if k not in seen:
                new_lines.append(f"{k}={v}")

        tmp = self.env_path.with_suffix(".tmp")
        tmp.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        tmp.replace(self.env_path)
        return {"ok": True, "message": f"已备份 .env.bak 并将「{p.get('name')}」同步写入 .env"}
