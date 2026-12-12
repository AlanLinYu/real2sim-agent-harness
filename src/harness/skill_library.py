"""Persistent Skill Library for distilling, storing, and retrieving verified Agent skills."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .types import SkillRecord


class SkillLibrary:
    """Stores verified Python manipulation policies & Real2Sim calibration configs as reusable Skills."""

    def __init__(self, store_path: str | Path = "skills/skill_registry.json"):
        self.store_path = Path(store_path)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self._skills: Dict[str, SkillRecord] = {}
        self.load()

    def load(self) -> None:
        if not self.store_path.exists():
            self._skills = {}
            return
        raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        self._skills = {
            item["skill_id"]: SkillRecord(**item) for item in raw.get("skills", [])
        }

    def save(self) -> None:
        payload = {
            "version": "1.0",
            "count": len(self._skills),
            "skills": [s.to_dict() for s in self._skills.values()],
        }
        self.store_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def register(
        self,
        skill_id: str,
        name: str,
        category: str,
        description: str,
        tags: List[str],
        code_or_config: str,
        verified_metrics: Optional[Dict[str, Any]] = None,
    ) -> SkillRecord:
        record = SkillRecord(
            skill_id=skill_id,
            name=name,
            category=category,
            description=description,
            tags=sorted(set(t.lower() for t in tags)),
            code_or_config=code_or_config,
            verified_metrics=verified_metrics or {},
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._skills[skill_id] = record
        self.save()
        return record

    def get(self, skill_id: str) -> Optional[SkillRecord]:
        return self._skills.get(skill_id)

    def list_all(self, category: Optional[str] = None) -> List[SkillRecord]:
        items = list(self._skills.values())
        if category:
            items = [s for s in items if s.category == category]
        return items

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        tokens = set(re.findall(r"[a-zA-Z0-9_]+", text.lower()))
        # Also include simple Chinese bigrams / characters for bilingual instructions
        cn_chars = re.findall(r"[\u4e00-\u9fff]", text)
        tokens.update(cn_chars)
        return tokens

    def retrieve(
        self, query: str, category: Optional[str] = None, top_k: int = 2
    ) -> List[SkillRecord]:
        q_tokens = self._tokenize(query)
        scored: List[tuple[float, SkillRecord]] = []
        for skill in self.list_all(category=category):
            s_tokens = self._tokenize(
                f"{skill.name} {skill.description} {' '.join(skill.tags)}"
            )
            overlap = len(q_tokens & s_tokens)
            if overlap > 0:
                score = overlap / max(1, len(q_tokens))
                scored.append((score, skill))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [s for _, s in scored[:top_k]]
