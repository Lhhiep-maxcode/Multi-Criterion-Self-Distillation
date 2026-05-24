from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from openai import AsyncOpenAI, BadRequestError

from .config import MCSDConfig
from .data import Criterion
from .feedback import build_criterion_feedback_messages, criteria_or_default, merge_separate_feedback
from .generation import strip_thinking


def _with_no_think(messages: list[dict[str, str]], cfg: MCSDConfig) -> list[dict[str, str]]:
    if not cfg.disable_thinking:
        return messages
    patched = [dict(message) for message in messages]
    for message in reversed(patched):
        if message.get("role") == "user":
            message["content"] = f"{message.get('content', '')}\n\n/no_think"
            break
    return patched


def _chat_kwargs(messages: list[dict[str, str]], cfg: MCSDConfig, *, include_template_kwargs: bool = True) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": cfg.vllm_model or cfg.model_path,
        "messages": _with_no_think(messages, cfg),
        "max_tokens": cfg.feedback_new_tokens,
        "temperature": cfg.feedback_temperature,
        "top_p": cfg.top_p,
    }
    if cfg.disable_thinking and include_template_kwargs:
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return kwargs


async def _create_chat_completion(client: AsyncOpenAI, messages: list[dict[str, str]], cfg: MCSDConfig):
    kwargs = _chat_kwargs(messages, cfg, include_template_kwargs=True)
    try:
        return await client.chat.completions.create(**kwargs)
    except BadRequestError:
        if "extra_body" not in kwargs:
            raise
        retry_kwargs = _chat_kwargs(messages, cfg, include_template_kwargs=False)
        return await client.chat.completions.create(**retry_kwargs)


async def _generate_one_feedback(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    question_messages: list[dict[str, str]],
    criterion: Criterion,
    partial_answer: str,
    cfg: MCSDConfig,
) -> tuple[Criterion, str]:
    messages = build_criterion_feedback_messages(question_messages, criterion, partial_answer)
    async with semaphore:
        completion = await _create_chat_completion(client, messages, cfg)
    text = completion.choices[0].message.content or ""
    if cfg.strip_thinking_blocks:
        text = strip_thinking(text)
    return criterion, text


async def _generate_indexed_feedback(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    item_index: int,
    question_messages: list[dict[str, str]],
    criterion: Criterion,
    partial_answer: str,
    cfg: MCSDConfig,
) -> tuple[int, Criterion, str]:
    criterion, text = await _generate_one_feedback(
        client,
        semaphore,
        question_messages,
        criterion,
        partial_answer,
        cfg,
    )
    return item_index, criterion, text


async def generate_vllm_feedback(
    question_messages: list[dict[str, str]],
    criteria: list[Criterion],
    partial_answer: str,
    cfg: MCSDConfig,
) -> str:
    return (
        await generate_vllm_feedback_batch(
            [(question_messages, criteria, partial_answer)],
            cfg,
        )
    )[0]


async def generate_vllm_feedback_batch(
    items: Sequence[tuple[list[dict[str, str]], list[Criterion], str]],
    cfg: MCSDConfig,
) -> list[str]:
    if not items:
        return []

    semaphore = asyncio.Semaphore(max(1, cfg.feedback_concurrency))
    client = AsyncOpenAI(
        base_url=cfg.vllm_base_url.rstrip("/"),
        api_key=cfg.vllm_api_key,
        timeout=cfg.vllm_timeout,
    )
    async with client:
        tasks = [
            _generate_indexed_feedback(
                client,
                semaphore,
                item_index,
                question_messages,
                criterion,
                partial_answer,
                cfg,
            )
            for item_index, (question_messages, criteria, partial_answer) in enumerate(items)
            for criterion in criteria_or_default(criteria)
        ]
        indexed_parts = await asyncio.gather(*tasks)

    parts_by_item: list[list[tuple[Criterion, str]]] = [[] for _ in items]
    for item_index, criterion, text in indexed_parts:
        parts_by_item[item_index].append((criterion, text))
    return [merge_separate_feedback(parts) for parts in parts_by_item]
