from __future__ import annotations

from mcsd.config import MCSDConfig

from .data import Criterion, format_criteria, format_messages_for_prompt

DEFAULT_CRITERION = Criterion(
    name="overall_quality",
    description="Prefer answers that are useful, correct, coherent, and appropriately detailed.",
)


def criteria_or_default(criteria: list[Criterion]) -> list[Criterion]:
    return criteria or [DEFAULT_CRITERION]


def build_criterion_feedback_messages(
    question_messages: list[dict[str, str]],
    criterion: Criterion,
    partial_answer: str,
) -> list[dict[str, str]]:
    question = format_messages_for_prompt(question_messages)
    content = f"""Question:
{question}

Criterion:
- {criterion.name}: {criterion.description}

Current partial answer:
{partial_answer.strip() or "[empty]"}

Evaluate the partial answer only for the above criterion. Keep the feedback concise and do not write the final answer."""
    return [
        {
            "role": "system",
            "content": (
                "You are a strict single-criterion evaluator. Give actionable feedback only. "
            ),
        },
        {"role": "user", "content": content},
    ]


def merge_separate_feedback(feedback_parts: list[tuple[Criterion, str]]) -> str:
    blocks = []
    for criterion, feedback in feedback_parts:
        text = feedback.strip() or "(no feedback)"
        blocks.append(f"[{criterion.name}:]\n{text}")
    return "\n\n".join(blocks)


def build_guided_continuation_messages(
    question_messages: list[dict[str, str]],
    criteria: list[Criterion],
    partial_answer: str,
    feedback: str,
    cfg: MCSDConfig,
) -> list[dict[str, str]]:
    question = format_messages_for_prompt(question_messages)
    criteria_text = format_criteria(criteria)
    weights = ", ".join(
        f"{criterion.name}: {cfg.criterion_weight.get(criterion.name, 1.0)}"
        for criterion in criteria
    )
    content = f"""Question/conversation:
{question}

Criteria weights (Larger means more important, 0 means ignore):
{weights or "overall_quality: 1.0"}

Criteria:
{criteria_text}

Current partial answer:
{partial_answer.strip() or "[empty]"}

Evaluator feedback for current response:
{feedback.strip()}

Keep the current response as it is and use the feedback silently to improve the current response corresponding to the question. Do not mention the feedback, criteria, or evaluator."""
    return [
        {
            "role": "system",
            "content": (
                "You are the answer-writing model. Use the feedback to write a better answer."
            ),
        },
        {"role": "user", "content": content},
        {"role": "assistant", "content": partial_answer.strip() or ""},
    ]
