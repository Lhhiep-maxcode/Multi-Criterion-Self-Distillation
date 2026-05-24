# Multi-Criteria Self-Distillation via Multi-Feedback

This repo implements an on-policy version of your MCSD idea for open-ended prompts:

1. The current model answers the question for a short prefix.
2. The same model judges that partial answer against all criteria.
3. The same model uses the feedback as context to produce a guided continuation.
4. The unguided policy, conditioned only on the original question plus normal autoregressive answer prefix tokens, is trained with KL divergence toward the guided teacher distribution.

The code is set up for Qwen3-8B at `/workspace/storage-shared/models/Qwen3-8B` and disables thinking mode by passing `enable_thinking=False` through the tokenizer chat template. Generated text is also stripped of `<think>...</think>` blocks as a fallback.

Feedback is generated one criterion at a time. By default, criterion feedback uses the OpenAI Python client against an OpenAI-compatible vLLM server at `http://localhost:8000/v1`, and the requests for each criterion are sent concurrently.

## Install

```bash
pip install -r requirements.txt
pip install -e .
```

## Train

Start the vLLM feedback server, for example:

```bash
vllm serve /workspace/storage-shared/models/Qwen3-8B --host 0.0.0.0 --port 8000
```

Then train:

```bash
accelerate launch -m mcsd.train_on_policy --config config/on_policy.json
```

Open TensorBoard:

```bash
tensorboard --logdir outputs/mcsd-qwen3-8b/tensorboard
```

For a first smoke run, reduce `max_steps`, `partial_new_tokens`, `feedback_new_tokens`, and `guided_new_tokens` in `config/on_policy.json`.

## Main knobs

- `partial_new_tokens`: how much unguided answer prefix to generate before feedback.
- `initial_answer_new_tokens`: how many tokens to sample for the initial unguided answer before splitting into feedback segments.
- `max_segments_per_example`: max prefixes to critique per example. Set `0` to use every segment.
- `generation_batch_size`: number of prompts/guided prompts passed to `model.generate` together.
- `loss_batch_size`: number of trajectories passed through the teacher/student KL forward passes together.
- `feedback_new_tokens`: evaluator comment budget.
- `feedback_backend`: `vllm` for async served feedback, or `local` to use the training process model.
- `feedback_concurrency`: max concurrent vLLM feedback requests per training process.
- `vllm_base_url`: OpenAI-compatible vLLM endpoint.
- `guided_new_tokens`: teacher continuation budget.
- `tensorboard_log_dir`: TensorBoard directory. Empty means `<output_dir>/tensorboard`.
- `top_k_kl`: approximate KL over teacher top-k tokens. Set to `0` for full-vocabulary KL if memory allows.
- `ce_weight`: optional hard-token CE regularizer on the guided continuation.
- `use_lora`: trains LoRA adapters by default, which is much more practical for an 8B model.
