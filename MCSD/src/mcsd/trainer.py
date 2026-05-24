from __future__ import annotations

from copy import deepcopy
import math
import random
import asyncio
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from .config import MCSDConfig
from .data import MCSDExample, load_jsonl
from .feedback import (
    build_criterion_feedback_messages,
    build_guided_continuation_messages,
    criteria_or_default,
    merge_separate_feedback,
)
from .generation import encode_text, generate_batch_from_messages, generate_from_messages, prompt_ids
from .vllm_client import generate_vllm_feedback, generate_vllm_feedback_batch


@dataclass
class Trajectory:
    example: MCSDExample
    partial_answer: str
    feedback: str
    guided_continuation: str


@dataclass
class LossItem:
    student_input: list[int]
    teacher_input: list[int]
    target_ids: list[int]
    student_target_start: int
    teacher_target_start: int


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _torch_dtype(cfg: MCSDConfig) -> torch.dtype | str:
    if cfg.dtype == "auto":
        return "auto"
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[cfg.dtype]


def _inner_model(model):
    return getattr(model, "module", model)


def _enable_gradient_checkpointing(model, cfg: MCSDConfig) -> None:
    target = _inner_model(model)
    kwargs = {"use_reentrant": cfg.gradient_checkpointing_use_reentrant}
    try:
        target.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
    except TypeError:
        target.gradient_checkpointing_enable()


@contextmanager
def _disable_checkpointing_for_inference(model, cfg: MCSDConfig):
    target = _inner_model(model)
    can_toggle = hasattr(target, "gradient_checkpointing_disable") and hasattr(target, "gradient_checkpointing_enable")
    should_toggle = cfg.gradient_checkpointing and can_toggle
    if should_toggle:
        target.gradient_checkpointing_disable()
    try:
        yield
    finally:
        if should_toggle:
            _enable_gradient_checkpointing(target, cfg)


def load_model_and_tokenizer(cfg: MCSDConfig, accelerator: Accelerator):
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = None
    device_map = None
    if cfg.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if cfg.bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        device_map = {"": accelerator.local_process_index}

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_path,
        trust_remote_code=cfg.trust_remote_code,
        torch_dtype=_torch_dtype(cfg),
        quantization_config=quantization_config,
        device_map=device_map,
    )

    if cfg.gradient_checkpointing:
        model.config.use_cache = False

    if cfg.use_lora:
        try:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        except ImportError as exc:
            raise ImportError("Install peft to use LoRA, or set use_lora=false in the config.") from exc
        if cfg.load_in_4bit:
            model = prepare_model_for_kbit_training(model)
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(cfg.lora_target_modules),
        )
        model = get_peft_model(model, lora_cfg)
        if cfg.gradient_checkpointing:
            model.enable_input_require_grads()
        if accelerator.is_main_process:
            model.print_trainable_parameters()

    if cfg.gradient_checkpointing:
        _enable_gradient_checkpointing(model, cfg)

    return model, tokenizer


def _collate(examples: list[MCSDExample]) -> list[MCSDExample]:
    return examples


def _cycle(loader: Iterable[list[MCSDExample]]):
    while True:
        for batch in loader:
            yield batch


def _chunks(items: list, size: int):
    size = max(1, size)
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _run_async(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    raise RuntimeError("Cannot run async vLLM feedback from inside an already-running event loop.")


def make_partial_answer(model, tokenizer, example: MCSDExample, cfg: MCSDConfig) -> str:
    return generate_from_messages(
        model,
        tokenizer,
        example.prompt,
        cfg,
        max_new_tokens=cfg.partial_new_tokens,
        temperature=cfg.temperature,
        max_prompt_tokens=cfg.max_prompt_tokens,
    )


def make_local_separate_feedback(model, tokenizer, example: MCSDExample, partial: str, cfg: MCSDConfig) -> str:
    parts = []
    for criterion in criteria_or_default(example.criteria):
        feedback_messages = build_criterion_feedback_messages(example.prompt, criterion, partial)
        feedback = generate_from_messages(
            model,
            tokenizer,
            feedback_messages,
            cfg,
            max_new_tokens=cfg.feedback_new_tokens,
            temperature=cfg.feedback_temperature,
            max_prompt_tokens=cfg.max_feedback_prompt_tokens,
        )
        parts.append((criterion, feedback))
    return merge_separate_feedback(parts)


def make_local_batch_feedback(
    model,
    tokenizer,
    records: list[tuple[MCSDExample, str]],
    cfg: MCSDConfig,
) -> list[str]:
    if not records:
        return []

    prompt_records = []
    for record_index, (example, partial) in enumerate(records):
        for criterion in criteria_or_default(example.criteria):
            messages = build_criterion_feedback_messages(example.prompt, criterion, partial)
            prompt_records.append((record_index, criterion, messages))

    parts_by_record: list[list[tuple]] = [[] for _ in records]
    for chunk in _chunks(prompt_records, cfg.generation_batch_size):
        texts = generate_batch_from_messages(
            model,
            tokenizer,
            [messages for _, _, messages in chunk],
            cfg,
            max_new_tokens=cfg.feedback_new_tokens,
            temperature=cfg.feedback_temperature,
            max_prompt_tokens=cfg.max_feedback_prompt_tokens,
        )
        for (record_index, criterion, _), text in zip(chunk, texts):
            parts_by_record[record_index].append((criterion, text))

    return [merge_separate_feedback(parts) for parts in parts_by_record]


def make_feedback(model, tokenizer, example: MCSDExample, partial: str, cfg: MCSDConfig) -> str:
    if cfg.feedback_backend == "vllm":
        return _run_async(generate_vllm_feedback(example.prompt, example.criteria, partial, cfg))
    return make_local_separate_feedback(model, tokenizer, example, partial, cfg)


def make_batch_feedback(
    model,
    tokenizer,
    records: list[tuple[MCSDExample, str]],
    cfg: MCSDConfig,
) -> list[str]:
    if cfg.feedback_backend == "vllm":
        items = [(example.prompt, example.criteria, partial) for example, partial in records]
        return _run_async(generate_vllm_feedback_batch(items, cfg))
    return make_local_batch_feedback(model, tokenizer, records, cfg)


def _strip_continuation_overlap(partial: str, continuation: str, max_overlap_chars: int = 800) -> str:
    if not partial or not continuation:
        return continuation

    leading_ws = continuation[: len(continuation) - len(continuation.lstrip())]
    candidate = continuation.lstrip()
    partial_tail = partial[-max_overlap_chars:]
    max_overlap = min(len(partial_tail), len(candidate))

    for overlap in range(max_overlap, 0, -1):
        if partial_tail[-overlap:] == candidate[:overlap]:
            return leading_ws + candidate[overlap:].lstrip()
    return continuation


def make_guided_continuation(model, tokenizer, example: MCSDExample, partial: str, feedback: str, cfg: MCSDConfig) -> str:
    guided_messages = build_guided_continuation_messages(example.prompt, example.criteria, partial, feedback, cfg)
    continuation = generate_from_messages(
        model,
        tokenizer,
        guided_messages,
        cfg,
        max_new_tokens=cfg.guided_new_tokens,
        temperature=cfg.guided_temperature,
        max_prompt_tokens=cfg.max_feedback_prompt_tokens,
        continue_final_message=True,
    )
    return _strip_continuation_overlap(partial, continuation)


def make_batch_guided_continuations(
    model,
    tokenizer,
    records: list[tuple[MCSDExample, str]],
    feedbacks: list[str],
    cfg: MCSDConfig,
) -> list[str]:
    messages = [
        build_guided_continuation_messages(example.prompt, example.criteria, partial, feedback, cfg)
        for (example, partial), feedback in zip(records, feedbacks)
    ]
    continuations = []
    for chunk in _chunks(messages, cfg.generation_batch_size):
        continuations.extend(
            generate_batch_from_messages(
                model,
                tokenizer,
                chunk,
                cfg,
                max_new_tokens=cfg.guided_new_tokens,
                temperature=cfg.guided_temperature,
                max_prompt_tokens=cfg.max_feedback_prompt_tokens,
                continue_final_message=True,
            )
        )
    return [
        # _strip_continuation_overlap(partial, continuation)
        continuation.strip()
        for (_, partial), continuation in zip(records, continuations)
    ]


def _segment_ends(token_count: int, cfg: MCSDConfig) -> list[int]:
    if token_count <= 0:
        return []
    ends = list(range(cfg.partial_new_words, token_count + 1, cfg.partial_new_words))
    if not ends or ends[-1] != token_count:
        ends.append(token_count)
    if cfg.max_segments_per_example > 0:
        ends = ends[: cfg.max_segments_per_example]
    return ends


def make_batch_trajectories(
    student_model,
    teacher_model,
    tokenizer,
    examples: list[MCSDExample],
    cfg: MCSDConfig,
) -> list[Trajectory]:
    if not examples:
        return []

    initial_full_texts = []
    for chunk in _chunks(examples, cfg.generation_batch_size):
        initial_full_texts.extend(
            generate_batch_from_messages(
                student_model,
                tokenizer,
                [example.prompt for example in chunk],
                cfg,
                max_new_tokens=cfg.initial_answer_new_tokens,
                temperature=cfg.temperature,
                max_prompt_tokens=cfg.max_prompt_tokens,
            )
        )

    partial_records: list[tuple[MCSDExample, str]] = []
    for example, initial_full in zip(examples, initial_full_texts):
        words = initial_full.split()
        for end in _segment_ends(len(words), cfg):
            partial = " ".join(words[:end])
            partial_records.append((example, partial))

    # [feedbacks_record_1, feedbacks_record_2, ...]
    feedbacks = make_batch_feedback(teacher_model, tokenizer, partial_records, cfg)
    continuations = make_batch_guided_continuations(teacher_model, tokenizer, partial_records, feedbacks, cfg)

    return [
        Trajectory(
            example=example,
            partial_answer=partial,
            feedback=feedback,
            guided_continuation=guided_continuation,
        )
        for (example, partial), feedback, guided_continuation in zip(partial_records, feedbacks, continuations)
    ]


def make_trajectory(student_model, teacher_model, tokenizer, example: MCSDExample, cfg: MCSDConfig) -> list[Trajectory]:
    return make_batch_trajectories(student_model, teacher_model, tokenizer, [example], cfg)


def _truncate_context(context_ids: list[int], target_ids: list[int], max_seq_length: int) -> list[int]:
    budget = max_seq_length - len(target_ids)
    if budget <= 0:
        return []
    if len(context_ids) > budget:
        return context_ids[-budget:]
    return context_ids


def _select_prediction_logits(logits: torch.Tensor, target_start: int, target_len: int) -> torch.Tensor:
    first_prediction_pos = max(target_start, 0)
    return logits[:, first_prediction_pos : first_prediction_pos + target_len, :]


def _right_pad_batch(
    batch_ids: list[list[int]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for ids in batch_ids)
    input_ids = torch.full((len(batch_ids), max_len), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros_like(input_ids)
    for row, ids in enumerate(batch_ids):
        length = len(ids)
        input_ids[row, :length] = torch.tensor(ids, dtype=torch.long, device=device)
        attention_mask[row, :length] = 1
    return input_ids, attention_mask


def _kl_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, cfg: MCSDConfig) -> torch.Tensor:
    temperature = cfg.kl_temperature
    if cfg.top_k_kl and cfg.top_k_kl > 0:
        k = min(cfg.top_k_kl, teacher_logits.shape[-1])
        teacher_top_logits, teacher_top_ids = torch.topk(teacher_logits, k=k, dim=-1)
        teacher_log_probs = F.log_softmax(teacher_top_logits / temperature, dim=-1)
        teacher_probs = teacher_log_probs.exp()
        student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
        student_top_log_probs = student_log_probs.gather(-1, teacher_top_ids)
        loss = (teacher_probs * (teacher_log_probs - student_top_log_probs)).sum(dim=-1).mean()
    else:
        teacher_logits = teacher_logits.reshape(-1, teacher_logits.shape[-1])
        student_logits = student_logits.reshape(-1, student_logits.shape[-1])
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
        student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
        loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
    return loss * (temperature**2)


def _prepare_loss_item(tokenizer, trajectory: Trajectory, cfg: MCSDConfig) -> LossItem | None:
    continuation = trajectory.guided_continuation.strip()
    if not continuation:
        return None

    partial_ids = encode_text(tokenizer, trajectory.partial_answer)
    continuation_ids = encode_text(tokenizer, continuation, add_eos=True)
    if len(continuation_ids) >= cfg.max_seq_length:
        continuation_ids = continuation_ids[: cfg.max_seq_length - 1]
    if len(continuation_ids) < cfg.min_guided_new_tokens:
        return None

    # return prompt as ids
    student_prompt_ids = prompt_ids(tokenizer, trajectory.example.prompt, cfg, max_prompt_tokens=cfg.max_prompt_tokens, continue_final_message=False)
    student_context = _truncate_context(student_prompt_ids + partial_ids, continuation_ids, cfg.max_seq_length)
    student_input = student_context + continuation_ids
    student_target_start = len(student_context) - 1

    guided_messages = build_guided_continuation_messages(
        trajectory.example.prompt,
        trajectory.example.criteria,
        trajectory.partial_answer,
        trajectory.feedback,
        cfg,
    )
    teacher_prompt_ids = prompt_ids(
        tokenizer,
        guided_messages,
        cfg,
        max_prompt_tokens=cfg.max_feedback_prompt_tokens,
        continue_final_message=True,
    )
    teacher_context = _truncate_context(teacher_prompt_ids, continuation_ids, cfg.max_seq_length)
    teacher_input = teacher_context + continuation_ids
    teacher_target_start = len(teacher_context) - 1

    return LossItem(
        student_input=student_input,
        teacher_input=teacher_input,
        target_ids=continuation_ids,
        student_target_start=student_target_start,
        teacher_target_start=teacher_target_start,
    )


def _loss_item_from_logits(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    target_ids: list[int],
    cfg: MCSDConfig,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    kl = _kl_loss(student_logits, teacher_logits, cfg)
    loss = cfg.kl_weight * kl
    ce = torch.zeros_like(kl)
    if cfg.ce_weight > 0:
        labels = torch.tensor(target_ids, dtype=torch.long, device=device)
        ce = F.cross_entropy(student_logits.reshape(-1, student_logits.shape[-1]), labels.reshape(-1))
        loss = loss + cfg.ce_weight * ce

    return loss, {
        "loss": float(loss.detach().cpu()),
        "kl": float(kl.detach().cpu()),
        "ce": float(ce.detach().cpu()),
        "tokens": float(len(target_ids)),
    }


def _trajectory_loss_chunk(
    student_model,
    teacher_model,
    items: list[LossItem],
    cfg: MCSDConfig,
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    student_ids, student_mask = _right_pad_batch([item.student_input for item in items], pad_token_id, device)
    teacher_ids, teacher_mask = _right_pad_batch([item.teacher_input for item in items], pad_token_id, device)

    with _disable_checkpointing_for_inference(teacher_model, cfg), torch.no_grad():
        teacher_outputs = teacher_model(input_ids=teacher_ids, attention_mask=teacher_mask)

    student_outputs = student_model(input_ids=student_ids, attention_mask=student_mask)

    losses = []
    metrics: dict[str, float] = {}
    for row, item in enumerate(items):
        target_len = len(item.target_ids)
        teacher_logits = _select_prediction_logits(
            teacher_outputs.logits[row : row + 1],
            item.teacher_target_start,
            target_len,
        ).detach()  # shape (1, target_len, vocab_size)
        student_logits = _select_prediction_logits(
            student_outputs.logits[row : row + 1],
            item.student_target_start,
            target_len,
        )   # shape (1, target_len, vocab_size)
        item_loss, item_metrics = _loss_item_from_logits(student_logits, teacher_logits, item.target_ids, cfg, device)
        losses.append(item_loss)
        for key, value in item_metrics.items():
            metrics[key] = metrics.get(key, 0.0) + value

    return torch.stack(losses).sum(), metrics


def trajectory_batch_loss(
    student_model,
    teacher_model,
    tokenizer,
    trajectories: list[Trajectory],
    cfg: MCSDConfig,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    items = []
    skipped = 0
    for trajectory in trajectories:
        item = _prepare_loss_item(tokenizer, trajectory, cfg)
        if item is None:
            skipped += 1
        else:
            items.append(item)

    if not trajectories:
        return torch.zeros((), device=device, requires_grad=True), {"skipped": 0.0}
    if not items:
        return torch.zeros((), device=device, requires_grad=True), {"skipped": float(skipped)}

    pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    total_loss = None
    metrics: dict[str, float] = {"skipped": float(skipped)}
    for chunk in _chunks(items, cfg.generation_batch_size):
        chunk_loss, chunk_metrics = _trajectory_loss_chunk(student_model, teacher_model, chunk, cfg, pad_token_id, device)
        total_loss = chunk_loss if total_loss is None else total_loss + chunk_loss
        for key, value in chunk_metrics.items():
            metrics[key] = metrics.get(key, 0.0) + value

    for key in metrics:
        if key != "skipped":
            metrics[key] = metrics[key] / len(items)

    return total_loss / len(items), metrics


def trajectory_loss(student_model, teacher_model, tokenizer, trajectory: Trajectory, cfg: MCSDConfig, device: torch.device) -> tuple[torch.Tensor, dict[str, float]]:
    return trajectory_batch_loss(student_model, teacher_model, tokenizer, [trajectory], cfg, device)


def save_checkpoint(accelerator: Accelerator, model, tokenizer, cfg: MCSDConfig, step: int) -> None:
    output_dir = Path(cfg.output_dir) / f"step-{step}"
    output_dir.mkdir(parents=True, exist_ok=True)
    unwrapped = accelerator.unwrap_model(model)
    if cfg.use_lora and hasattr(unwrapped, "save_pretrained"):
        unwrapped.save_pretrained(output_dir, is_main_process=accelerator.is_main_process)
    else:
        accelerator.save_model(unwrapped, output_dir)
    if accelerator.is_main_process:
        tokenizer.save_pretrained(output_dir)
        cfg.save(output_dir / "mcsd_config.json")
        
    accelerator.wait_for_everyone()


def _tensorboard_writer(cfg: MCSDConfig, accelerator: Accelerator):
    if not accelerator.is_main_process:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise ImportError("Install tensorboard to use TensorBoard logging: pip install tensorboard") from exc

    log_dir = cfg.tensorboard_log_dir or str(Path(cfg.output_dir) / "tensorboard")
    writer = SummaryWriter(log_dir=log_dir, flush_secs=cfg.tensorboard_flush_secs)
    config_json = json.dumps(cfg.to_dict(), indent=2)
    writer.add_text("config/json", f"```json\n{config_json}\n```", 0)
    return writer


def save_trajectory_jsonl(trajectory: Trajectory, path: str | Path, step: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    item = {
        "step": step,
        "raw_prompt": trajectory.example.raw_prompt,
        "prompt": trajectory.example.prompt,
        "criteria": [
            {
                "name": criterion.name,
                "description": criterion.description,
            }
            for criterion in trajectory.example.criteria
        ],
        "partial_answer": trajectory.partial_answer,
        "feedback": trajectory.feedback,
        "guided_continuation": trajectory.guided_continuation,
    }

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def train(cfg: MCSDConfig) -> None:
    mixed_precision = "bf16" if cfg.bf16 else "fp16" if cfg.fp16 else "no"
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        mixed_precision=mixed_precision,
    )
    set_seed(cfg.seed)

    examples = load_jsonl(cfg.train_path)
    loader = DataLoader(
        examples,
        batch_size=cfg.per_device_item_batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=_collate,
    )

    student_model, tokenizer = load_model_and_tokenizer(cfg, accelerator)
    teacher_model = deepcopy(student_model)
    trainable_params = [param for param in student_model.parameters() if param.requires_grad]
    optimizer = AdamW(trainable_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    total_optim_steps = cfg.max_steps
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=cfg.warmup_steps,
        num_training_steps=total_optim_steps,
    )
    student_model, teacher_model, optimizer, loader, scheduler = accelerator.prepare(student_model, teacher_model, optimizer, loader, scheduler)

    batch_iter = _cycle(loader)
    progress = tqdm(range(1, cfg.max_steps + 1), disable=not accelerator.is_main_process)
    running: dict[str, float] = {}
    running_trajectories = 0
    seen = 0
    writer = _tensorboard_writer(cfg, accelerator)

    for step in progress:
        batch = next(batch_iter)
        with accelerator.accumulate(student_model):
            unwrapped_student = accelerator.unwrap_model(student_model)
            unwrapped_teacher = accelerator.unwrap_model(teacher_model)
            trajectories = make_batch_trajectories(unwrapped_student, unwrapped_teacher, tokenizer, batch, cfg)
            if not trajectories:
                continue
            student_model.train()
            for trajectory in trajectories:
                if cfg.debug_print_trajectories and accelerator.is_main_process:
                    print(f"Example: {trajectory.example.raw_prompt}")
                    print(f"Partial answer:\n{trajectory.partial_answer}")
                    print(f"Feedback:\n{trajectory.feedback}")
                    print(f"Guided continuation:\n{trajectory.guided_continuation}")
                path = Path(cfg.output_dir) / f"trajectories_rank{accelerator.process_index}.jsonl"
                save_trajectory_jsonl(
                    trajectory,
                    path=path,
                    step=step,
                )

            loss, metrics = trajectory_batch_loss(student_model, teacher_model, tokenizer, trajectories, cfg, accelerator.device)
            accelerator.backward(loss)
            if accelerator.sync_gradients and cfg.max_grad_norm > 0:
                accelerator.clip_grad_norm_(student_model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        seen += len(batch)
        running_trajectories += len(trajectories)
        for key, value in metrics.items():
            running[key] = running.get(key, 0.0) + value
        if accelerator.is_main_process and step % cfg.logging_steps == 0:
            denom = max(1, running_trajectories)
            logged = {key: value / denom for key, value in running.items()}
            logged["lr"] = scheduler.get_last_lr()[0]
            logged["seen"] = seen
            logged["trajectories"] = running_trajectories
            progress.set_postfix({key: f"{value:.4g}" if isinstance(value, float) and math.isfinite(value) else value for key, value in logged.items()})
            if writer is not None:
                writer.add_scalar("train/loss", logged.get("loss", 0.0), step)
                writer.add_scalar("train/kl", logged.get("kl", 0.0), step)
                writer.add_scalar("train/ce", logged.get("ce", 0.0), step)
                writer.add_scalar("train/tokens_per_trajectory", logged.get("tokens", 0.0), step)
                writer.add_scalar("train/skipped_ratio", logged.get("skipped", 0.0), step)
                writer.add_scalar("train/lr", logged["lr"], step)
                writer.add_scalar("train/seen_examples", seen, step)
                writer.add_scalar("train/trajectories_per_log_window", running_trajectories, step)
            running = {}
            running_trajectories = 0

        if step % cfg.save_steps == 0:
            accelerator.wait_for_everyone()
            save_checkpoint(accelerator, student_model, tokenizer, cfg, step)

    accelerator.wait_for_everyone()
    save_checkpoint(accelerator, student_model, tokenizer, cfg, cfg.max_steps)
    if writer is not None:
        writer.flush()
        writer.close()
