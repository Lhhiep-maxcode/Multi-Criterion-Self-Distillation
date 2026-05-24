from __future__ import annotations

import re
from collections.abc import Sequence

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .config import MCSDConfig

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def _model_device(model: PreTrainedModel) -> torch.device:
    device = getattr(model, "device", None)
    if device is not None:
        return torch.device(device)
    return next(model.parameters()).device


def strip_thinking(text: str) -> str:
    text = _THINK_BLOCK_RE.sub("", text)
    text = text.replace("<think>", "").replace("</think>", "")
    return text.strip()


def prompt_ids(
    tokenizer: PreTrainedTokenizerBase,
    messages: Sequence[dict[str, str]],
    cfg: MCSDConfig,
    *,
    max_prompt_tokens: int | None = None,
    continue_final_message: bool = False,
) -> list[int]:
    messages = list(messages)
    if continue_final_message and (not messages or messages[-1].get("role") != "assistant"):
        raise ValueError("continue_final_message=True requires a final assistant message.")
    if continue_final_message and not messages[-1].get("content", "").strip():
        messages = messages[:-1]
        continue_final_message = False

    chat_template_kwargs = {
        "tokenize": False,
        "add_generation_prompt": not continue_final_message,
        "enable_thinking": not cfg.disable_thinking,
    }
    if continue_final_message:
        chat_template_kwargs["continue_final_message"] = True

    text = tokenizer.apply_chat_template(messages, **chat_template_kwargs)

    ids = tokenizer(text, add_special_tokens=False).input_ids
    limit = max_prompt_tokens or cfg.max_prompt_tokens
    if limit > 0 and len(ids) > limit:
        ids = ids[-limit:]
    return ids


def _generation_kwargs(cfg: MCSDConfig, tokenizer: PreTrainedTokenizerBase, temperature: float | None) -> dict:
    actual_temperature = temperature if temperature is not None else cfg.temperature
    do_sample = cfg.do_sample and actual_temperature > 0
    kwargs = {
        "do_sample": do_sample,
        "top_p": cfg.top_p,
        "repetition_penalty": cfg.repetition_penalty,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        kwargs["temperature"] = actual_temperature
    return kwargs


def _left_pad_batch(
    batch_ids: list[list[int]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for ids in batch_ids)
    input_ids = torch.full((len(batch_ids), max_len), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros_like(input_ids)
    for row, ids in enumerate(batch_ids):
        length = len(ids)
        input_ids[row, -length:] = torch.tensor(ids, dtype=torch.long, device=device)
        attention_mask[row, -length:] = 1
    return input_ids, attention_mask


@torch.no_grad()
def generate_from_messages(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    messages: Sequence[dict[str, str]],
    cfg: MCSDConfig,
    *,
    max_new_tokens: int,
    temperature: float | None = None,
    max_prompt_tokens: int | None = None,
    continue_final_message: bool = False,
) -> str:
    model.eval()
    ids = prompt_ids(
        tokenizer,
        messages,
        cfg,
        max_prompt_tokens=max_prompt_tokens,
        continue_final_message=continue_final_message,
    )
    input_ids = torch.tensor([ids], dtype=torch.long, device=_model_device(model))
    attention_mask = torch.ones_like(input_ids)
    outputs = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        **_generation_kwargs(cfg, tokenizer, temperature),
    )
    new_tokens = outputs[0, input_ids.shape[1] :]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    if cfg.strip_thinking_blocks:
        text = strip_thinking(text)
    return text


@torch.no_grad()
def generate_batch_from_messages(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    batch_messages: Sequence[Sequence[dict[str, str]]],
    cfg: MCSDConfig,
    *,
    max_new_tokens: int,
    temperature: float | None = None,
    max_prompt_tokens: int | None = None,
    continue_final_message: bool = False,
) -> list[str]:
    if not batch_messages:
        return []

    model.eval()
    device = _model_device(model)
    pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    batch_ids = [
        prompt_ids(
            tokenizer,
            messages,
            cfg,
            max_prompt_tokens=max_prompt_tokens,
            continue_final_message=continue_final_message,
        )
        for messages in batch_messages
    ]
    # input_ids shape = (batch_size, max_prompt_length)
    # attention_mask shape = (batch_size, max_prompt_length)
    input_ids, attention_mask = _left_pad_batch(batch_ids, pad_token_id, device)
    outputs = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        **_generation_kwargs(cfg, tokenizer, temperature),
    )

    texts = []
    for row in range(outputs.shape[0]):
        new_tokens = outputs[row, input_ids.shape[1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        if cfg.strip_thinking_blocks:
            text = strip_thinking(text)
        texts.append(text)
    return texts


def encode_text(tokenizer: PreTrainedTokenizerBase, text: str, *, add_eos: bool = False) -> list[int]:
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if add_eos and tokenizer.eos_token_id is not None:
        ids = ids + [tokenizer.eos_token_id]
    return ids
