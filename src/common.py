"""Shared helpers for the llm-finetune-pipeline project."""

import random

import numpy as np
import torch

# Prompt templates. The pipeline defaults to a simple Alpaca-style
# template, which works with any causal LM (including GPT-2, which ships
# without a chat template). `chatml` is the ChatML format used by
# Qwen/Instruct-style models; use it when the base model was pretrained
# with those markers, so train and eval/inference format prompts the same
# way. NOTE: ChatML markers are plain text to a tokenizer that does not
# ship them as special tokens (e.g. GPT-2) -- they still round-trip, but
# the model has never seen them as turn boundaries, so prefer `alpaca`
# for such models.
PROMPT_TEMPLATE = """### Instruction:
{instruction}

### Response:
{response}"""

CHATML_END = "<|im_end|>"

PROMPT_TEMPLATES = ("alpaca", "chatml")


def build_prompt(instruction: str, input_text: str = "",
                 template: str = "alpaca") -> str:
    """Render the prompt prefix (everything before the assistant's response).

    `template` selects the format: "alpaca" (default) or "chatml".
    Raises ValueError for an unknown template name.
    """
    if template not in PROMPT_TEMPLATES:
        raise ValueError(
            f"unknown prompt template: {template!r} "
            f"(valid: {', '.join(PROMPT_TEMPLATES)})")
    instruction = instruction.strip()
    input_text = input_text.strip() if input_text else ""
    if template == "chatml":
        text = f"<|im_start|>user\n{instruction}"
        if input_text:
            text += f"\n\n{input_text}"
        text += f"\n{CHATML_END}\n<|im_start|>assistant\n"
        return text
    text = f"### Instruction:\n{instruction}"
    if input_text:
        text += f"\n\n### Input:\n{input_text}"
    text += "\n\n### Response:\n"
    return text


def format_full_text(instruction: str, input_text: str, response: str,
                     eos_token: str, template: str = "alpaca") -> str:
    """Render a complete training example: prompt + response + EOS.

    For ChatML the assistant turn is closed with `<|im_end|>`; the EOS
    token is appended after it unless it already is `<|im_end|>`
    (as with Qwen tokenizers, where the two coincide).
    """
    prompt = build_prompt(instruction, input_text, template=template)
    if template == "chatml":
        terminator = CHATML_END
        if eos_token != CHATML_END:
            terminator += eos_token
        return prompt + response.strip() + terminator
    return prompt + response.strip() + eos_token


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_target_modules(model_type: str) -> list:
    """Sensible LoRA target modules per architecture.

    Rule of thumb: adapt the attention projections and (for LLaMA-style
    models) the MLP projections. Adapting more modules increases capacity
    at the cost of more trainable parameters.
    """
    model_type = model_type.lower()
    if "gpt2" in model_type:
        # GPT-2 uses Conv1D layers named c_attn / c_proj / c_fc
        return ["c_attn", "c_proj"]
    if any(k in model_type for k in ("llama", "mistral", "qwen", "gemma", "phi")):
        return ["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]
    # Fallback: attention projections, the safest generic choice
    return ["q_proj", "v_proj"]


def ensure_pad_token(tokenizer):
    """GPT-style tokenizers often lack a pad token; reuse EOS so batching works."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def decode_generated(tokenizer, output_ids, prompt_length: int) -> str:
    """Decode only the newly generated tokens of a ``generate()`` output.

    Slice by token count, not by decoded character length: decoding the
    full sequence with ``skip_special_tokens=True`` drops markers such as
    ChatML's ``<|im_start|>``/``<|im_end|>`` (and any BOS) from the prompt
    text, so ``decoded[len(prompt):]`` would also eat the first characters
    of the reply whenever the prompt contains special tokens.
    """
    return tokenizer.decode(output_ids[prompt_length:],
                            skip_special_tokens=True).strip()


def maybe_init_wandb(args) -> bool:
    """Initialize Weights & Biases run tracking when ``--wandb-project`` is set.

    Returns True when W&B logging is active, in which case callers should
    pass ``report_to=["wandb"]`` to ``TrainingArguments``/``DPOConfig`` (which
    logs train loss, LR, etc. via the transformers W&B integration). Returns
    False when the flag is absent, and nothing is logged anywhere.

    wandb is imported lazily so it stays an optional dependency -- it is only
    required when the flag is used.
    """
    project = getattr(args, "wandb_project", None)
    if not project:
        return False
    try:
        import wandb
    except ImportError:
        raise SystemExit(
            "error: --wandb-project requires the wandb package "
            "(pip install wandb)")
    wandb.init(project=project,
               name=getattr(args, "wandb_run_name", None) or None,
               entity=getattr(args, "wandb_entity", None) or None,
               config=dict(vars(args)))
    return True


def make_collate_fn(tokenizer):
    """Batch collator that pads input_ids / attention_mask / labels.

    We intentionally do NOT use transformers' DataCollatorForLanguageModeling:
    in transformers>=5 it no longer pads a precomputed ``labels`` field and
    unconditionally overwrites it with ``input_ids`` when mlm=False, which
    destroys response-only loss masking. This collator pads labels with -100
    so padding never contributes to the loss.
    """
    pad_id = tokenizer.pad_token_id
    padding_side = tokenizer.padding_side or "right"

    def collate_fn(examples):
        max_len = max(len(e["input_ids"]) for e in examples)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for e in examples:
            pad_len = max_len - len(e["input_ids"])
            if padding_side == "right":
                batch["input_ids"].append(e["input_ids"] + [pad_id] * pad_len)
                batch["attention_mask"].append(e["attention_mask"] + [0] * pad_len)
                batch["labels"].append(e["labels"] + [-100] * pad_len)
            else:
                batch["input_ids"].append([pad_id] * pad_len + e["input_ids"])
                batch["attention_mask"].append([0] * pad_len + e["attention_mask"])
                batch["labels"].append([-100] * pad_len + e["labels"])
        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}

    return collate_fn


def make_tokenize_fn(tokenizer, max_len, template: str = "alpaca"):
    """Build a mapping function that tokenizes examples with response-only labels.

    Instruction tokens are masked with -100 so the loss is computed on the
    response only -- standard practice for instruction tuning.
    """

    def tokenize_fn(example):
        prompt = build_prompt(example["instruction"], example["input"],
                              template=template)
        full_text = format_full_text(example["instruction"], example["input"],
                                     example["response"], tokenizer.eos_token,
                                     template=template)

        # Tokenize prompt and full text consistently so the prompt is an exact
        # token prefix of the full sequence.
        prompt_ids = tokenizer(prompt, add_special_tokens=True,
                               truncation=True, max_length=max_len)["input_ids"]
        full = tokenizer(full_text, add_special_tokens=True,
                         truncation=True, max_length=max_len)

        n_prompt = min(len(prompt_ids), len(full["input_ids"]))
        labels = [-100] * n_prompt + full["input_ids"][n_prompt:]
        full["labels"] = labels
        return full

    return tokenize_fn
