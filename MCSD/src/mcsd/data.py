from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Criterion:
    name: str
    description: str


@dataclass(frozen=True)
class MCSDExample:
    raw_prompt: str
    prompt: list[dict[str, str]]
    criteria: list[Criterion]


def _normalize_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    messages = item.get("prompt")
    if not messages:
        raw_prompt = str(item.get("raw_prompt", "")).strip()
        return [{"role": "user", "content": raw_prompt}]
    return messages


def _normalize_criteria(item: dict[str, Any]) -> list[Criterion]:
    criteria = item.get("criteria") or []
    return [
        Criterion(
            name=str(criterion.get("name", "")).strip() or "criterion",
            description=str(criterion.get("description", "")).strip(),
        )
        for criterion in criteria
    ]


def load_jsonl(path: str | Path, limit: int | None = None) -> list[MCSDExample]:
    examples: list[MCSDExample] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            messages = _normalize_messages(item)
            raw_prompt = str(item.get("raw_prompt") or messages[-1]["content"])
            examples.append(
                MCSDExample(
                    raw_prompt=raw_prompt,
                    prompt=messages,
                    criteria=_normalize_criteria(item),
                )
            )
            if limit is not None and len(examples) >= limit:
                break
    if not examples:
        raise ValueError(f"No examples found in {path}")
    return examples


def format_criteria(criteria: list[Criterion]) -> str:
    if not criteria:
        return "- overall_quality: Prefer answers that are useful, correct, coherent, and appropriately detailed."
    lines = []
    for criterion in criteria:
        lines.append(f"- {criterion.name}: {criterion.description}")
    return "\n".join(lines)


def format_messages_for_prompt(messages: list[dict[str, str]]) -> str:
    chunks = []
    for message in messages:
        role = message.get("role", "user").strip().title()
        content = message.get("content", "").strip()
        chunks.append(f"{role}:\n{content}")
    return "\n\n".join(chunks)
