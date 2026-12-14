"""Compare the base model against the LoRA-tuned model on the held-out set.

Metrics:
  1. Token-level loss / perplexity on held-out responses (response tokens only).
  2. Side-by-side generations for N prompts -> eval/results.md
  3. Optional LLM-as-judge win rate (--judge, needs JUDGE_API_KEY in .env).
  4. Optional ROUGE-1/2/L (--rouge) on the summarization subset of the
     held-out set, scored against the reference responses.

Usage:
    python src/evaluate.py --model-id gpt2 --adapter-dir outputs/smoke-test
    python src/evaluate.py --model-id gpt2 --adapter-dir outputs/smoke-test --judge
"""

import argparse
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_prompt, decode_generated, ensure_pad_token, make_tokenize_fn, set_seed  # noqa: E402
from rouge import mean_rouge, score_rouge, summarization_subset  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate base vs LoRA-tuned model")
    p.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--adapter-dir", default="outputs/qwen2.5-1.5b-lora")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--output-dir", default="eval")
    p.add_argument("--max-seq-length", type=int, default=1024)
    p.add_argument("--prompt-template", default="alpaca",
                   choices=["alpaca", "chatml"],
                   help="Prompt format for generation and held-out loss; "
                        "must match the template the adapter was trained "
                        "with (see training_config.json)")
    p.add_argument("--num-samples", type=int, default=8,
                   help="Prompts for side-by-side generation")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--judge", action="store_true",
                   help="Run LLM-as-judge pairwise comparison (needs .env)")
    p.add_argument("--judge-model", default=None,
                   help="Judge model name for --judge; overrides the "
                        "JUDGE_MODEL env var (default: gpt-4o-mini)")
    p.add_argument("--judge-local", action="store_true",
                   help="Judge with a locally loaded model instead of the "
                        "OpenAI-compatible API (no JUDGE_API_KEY needed; "
                        "reuses --model-id unless --judge-local-model is "
                        "given)")
    p.add_argument("--judge-local-model", default=None,
                   help="Local judge model id for --judge-local (default: "
                        "reuse --model-id)")
    p.add_argument("--rouge", action="store_true",
                   help="Score ROUGE-1/2/L of base vs tuned generations on "
                        "the summarization subset of the held-out set")
    return p.parse_args()


@torch.no_grad()
def heldout_loss(model, tokenizer, test_ds, max_len, template: str = "alpaca") -> tuple:
    """Mean NLL and perplexity over response tokens of the held-out set."""
    tokenize = make_tokenize_fn(tokenizer, max_len, template=template)
    total_nll, total_tokens = 0.0, 0
    model.eval()
    for ex in test_ds:
        tok = tokenize({"instruction": ex["instruction"],
                        "input": ex["input"], "response": ex["response"]})
        input_ids = torch.tensor([tok["input_ids"]])
        labels = torch.tensor([tok["labels"]])
        if next(model.parameters()).is_cuda:
            input_ids, labels = input_ids.cuda(), labels.cuda()
        out = model(input_ids=input_ids, labels=labels)
        n_tokens = (labels != -100).sum().item()
        if n_tokens > 0:
            total_nll += out.loss.item() * n_tokens
            total_tokens += n_tokens
    mean_nll = total_nll / max(total_tokens, 1)
    return mean_nll, math.exp(min(mean_nll, 20))


@torch.no_grad()
def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    prompt_length = inputs["input_ids"].shape[1]
    if next(model.parameters()).is_cuda:
        inputs = {k: v.cuda() for k, v in inputs.items()}
    out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                         do_sample=False, pad_token_id=tokenizer.pad_token_id)
    return decode_generated(tokenizer, out[0], prompt_length)


def judge_pairwise(client, judge_model: str, instruction: str,
                   resp_a: str, resp_b: str) -> str | None:
    """Ask the judge which response is better. Returns 'A', 'B', or None."""
    system = ("You are a fair evaluator. Compare two assistant responses to the "
              "same instruction and reply with ONLY the letter A or B for the "
              "better response (helpfulness, correctness, clarity).")
    user = (f"Instruction:\n{instruction}\n\nResponse A:\n{resp_a}\n\n"
            f"Response B:\n{resp_b}\n\nWhich is better? Reply with only A or B.")
    try:
        r = client.chat.completions.create(
            model=judge_model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            max_tokens=4, temperature=0,
        )
        verdict = r.choices[0].message.content.strip().upper()
        return verdict if verdict in ("A", "B") else None
    except Exception as e:  # noqa: BLE001 - judge is best-effort
        print(f"  [judge] call failed: {e}")
        return None


def resolve_judge_model(cli_value: str | None = None) -> str:
    """Which model the LLM judge uses: explicit --judge-model wins, then
    the JUDGE_MODEL env var, then the built-in default. Pure function so
    the precedence is unit-testable without touching the environment."""
    return cli_value or os.environ.get("JUDGE_MODEL", "gpt-4o-mini")


_JUDGE_INSTRUCTION = (
    "You are a fair evaluator. Compare two assistant responses to the same "
    "instruction and reply with ONLY the letter A or B for the better "
    "response (helpfulness, correctness, clarity)."
)


def build_judge_prompt(instruction: str, resp_a: str, resp_b: str) -> str:
    """Plain-text judge prompt: the instruction plus both responses.

    Same wording as the API judge's system+user messages, flattened into
    one completion prompt so a local model can judge without an API.
    Rendered through build_prompt() (alpaca/chatml) by the caller."""
    return (f"{_JUDGE_INSTRUCTION}\n\nInstruction:\n{instruction}\n\n"
            f"Response A:\n{resp_a}\n\nResponse B:\n{resp_b}\n\n"
            "Which is better? Reply with only A or B.")


_VERDICT_RE = re.compile(r"\b([AB])\b", re.IGNORECASE)


def parse_judge_verdict(text: str | None) -> str | None:
    """First standalone A/B token in generated text, or None.

    A local model answers in free text ("Response B is better because...")
    instead of a bare letter, so the verdict is the first standalone A or
    B -- "Both are good" has no standalone A/B and counts as no verdict.
    Pure function so the parsing is unit-testable without a model."""
    if not text:
        return None
    m = _VERDICT_RE.search(text)
    return m.group(1).upper() if m else None


def judge_pairwise_local(generate_fn, instruction: str,
                         resp_a: str, resp_b: str,
                         template: str = "alpaca") -> str | None:
    """Ask a local model which response is better. Returns 'A', 'B', or None.

    ``generate_fn`` maps a rendered prompt to generated text -- in main()
    it wraps ``generate(model, tokenizer, prompt, max_new_tokens)``; taking
    it as a parameter keeps this testable without loading a model."""
    prompt = build_prompt(build_judge_prompt(instruction, resp_a, resp_b),
                          template=template)
    try:
        return parse_judge_verdict(generate_fn(prompt))
    except Exception as e:  # noqa: BLE001 - judge is best-effort
        print(f"  [judge] local call failed: {e}")
        return None


def run_judge_with(samples: list, judge_fn) -> dict:
    """Double-ordered pairwise judging over ``samples``.

    ``judge_fn(instruction, resp_a, resp_b)`` returns 'A', 'B', or None.
    Each pair is judged in both orders; a win counts only when the judge
    agrees in both orderings (mitigates position bias). Shared by the API
    judge (run_judge) and the local-model judge (run_judge_local) so the
    counting logic cannot drift between backends."""
    wins = {"tuned": 0, "base": 0, "tie": 0}
    for s in samples:
        v1 = judge_fn(s["instruction"], s["tuned"], s["base"])
        v2 = judge_fn(s["instruction"], s["base"], s["tuned"])
        if v1 == "A" and v2 == "B":
            wins["tuned"] += 1
        elif v1 == "B" and v2 == "A":
            wins["base"] += 1
        else:
            wins["tie"] += 1
    return wins


def resolve_judge_local_model(cli_value: str | None = None,
                              model_id: str = "") -> str:
    """Which local model judges: explicit --judge-local-model wins, else
    reuse the model being evaluated (no second download). Pure function."""
    return cli_value or model_id


def run_judge_local(samples: list, model, tokenizer,
                    template: str = "alpaca") -> dict:
    """Win-rate judging with a locally loaded model (no API key).

    Generates a short (8-token) greedy verdict per ordering; the judge
    prompt is rendered with the same template the adapter was trained with
    so an instruction-tuned judge sees its native format."""
    return run_judge_with(
        samples,
        lambda i, a, b: judge_pairwise_local(
            lambda prompt: generate(model, tokenizer, prompt, 8),
            i, a, b, template=template),
    )


def run_judge(samples: list, judge_model: str) -> dict:
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    api_key = os.environ.get("JUDGE_API_KEY")
    if not api_key:
        raise SystemExit("JUDGE_API_KEY not set. Copy .env.example to .env first.")
    client = OpenAI(api_key=api_key,
                    base_url=os.environ.get("JUDGE_BASE_URL", "https://api.openai.com/v1"))

    return run_judge_with(
        samples,
        lambda i, a, b: judge_pairwise(client, judge_model, i, a, b),
    )


def md_escape(text: str, limit: int = 600) -> str:
    text = text.replace("|", "\\|").replace("\n", "<br>")
    return text[:limit] + ("…" if len(text) > limit else "")


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def most_repeated_sentence(text: str, min_count: int = 3) -> tuple | None:
    """Most-repeated sentence in ``text``, or None if no sentence repeats.

    Sentences are split on sentence-ending punctuation or newlines and
    compared case-insensitively with collapsed whitespace. Only counts
    ``min_count`` or more; a sentence that appears once or twice is normal
    prose, three-plus is the greedy-decoding loop this gallery flags.
    """
    counts: dict[str, int] = {}
    first_seen: dict[str, str] = {}
    for raw in _SENTENCE_SPLIT.split(text):
        sentence = " ".join(raw.split())
        if not sentence:
            continue
        key = sentence.lower()
        counts[key] = counts.get(key, 0) + 1
        first_seen.setdefault(key, sentence)
    best_key, best_count = None, 0
    for key, count in counts.items():
        if count >= min_count and count > best_count:
            best_key, best_count = key, count
    if best_key is None:
        return None
    return first_seen[best_key], best_count


def gallery_cell(text: str) -> str:
    """One-line summary of a generation for the gallery overview.

    Word count plus a repetition flag, e.g.
    ``38 words · repeats "I am sorry for the inconvenience." ×8``.
    The flag names the most visible failure mode of greedy decoding from
    a small model after a short run instead of hiding it.
    """
    words = len(text.split())
    rep = most_repeated_sentence(text)
    if rep is None:
        return f"{words} words"
    sentence, count = rep
    short = sentence if len(sentence) <= 40 else sentence[:37] + "…"
    return f"{words} words · repeats “{short}” ×{count}"


def build_gallery_table(samples: list) -> str:
    """At-a-glance overview of the sample generations for eval/results.md.

    Pure function (no model) so it is unit-testable. One row per sample:
    the instruction plus a one-line summary of each side's output. The
    full side-by-side outputs follow below; this table exists so a reader
    can see at a glance which samples actually differ and where greedy
    decoding looped, without wading through every long table first.
    """
    lines = [
        "> Gallery: one row per sample — word count plus a repetition flag "
        "(“repeats … ×N” means one sentence appears N times in the greedy "
        "continuation). Full side-by-side outputs follow below.",
        "",
        "| Sample | Instruction | Base | LoRA-tuned |",
        "|---|---|---|---|",
    ]
    for i, sample in enumerate(samples, 1):
        lines.append(
            f"| [{i}](#sample-{i}) | {md_escape(sample['instruction'], 60)} | "
            f"{md_escape(gallery_cell(sample['base']))} | "
            f"{md_escape(gallery_cell(sample['tuned']))} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_results_header(ts: str, model_id: str, adapter_dir: str,
                         base_nll: float, base_ppl: float,
                         tuned_nll: float, tuned_ppl: float) -> str:
    """Markdown header written at the top of eval/results.md.

    Pure function (no model/tokenizer) so it is unit-testable. The reading
    note matters because the file is a single-run snapshot: the perplexity
    table and the samples below all come from the model and adapter named
    in the header line, and the ROUGE table only appears when the run used
    ``--rouge`` -- a snapshot without it is not missing data.
    """
    return "\n".join([
        "# Evaluation Results",
        "",
        f"_Generated: {ts} · base model: `{model_id}` · adapter: `{adapter_dir}`_",
        "",
        "> How to read this report: one snapshot of a single eval run -- the "
        "perplexity table and the samples below all come from the model and "
        "adapter named above. Generations use greedy decoding, so repetition "
        "is expected from a small base model after a short run; the gallery "
        "table at the top of the sample section flags word counts and "
        "sentence repetition per sample. The ROUGE "
        "table appears only when this run used `--rouge`.",
        "",
        "## Held-out perplexity (response tokens only)",
        "",
        "| Model | Mean NLL | Perplexity |",
        "|-------|----------|------------|",
        f"| Base | {base_nll:.4f} | {base_ppl:.2f} |",
        f"| LoRA-tuned | {tuned_nll:.4f} | {tuned_ppl:.2f} |",
        "",
        "## Sample generations (greedy decoding)",
        "",
    ])


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = ensure_pad_token(AutoTokenizer.from_pretrained(args.model_id,
                                                               trust_remote_code=True))
    tokenizer.padding_side = "right"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    def load_base():
        return AutoModelForCausalLM.from_pretrained(
            args.model_id, trust_remote_code=True, dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None)

    # NOTE: the base and tuned models must be separate instances. Wrapping a
    # model with PeftModel mutates it in place, so evaluating "base" on the
    # same object after attaching the adapter would silently measure the
    # tuned model twice.
    base_model = load_base()
    tuned_model = PeftModel.from_pretrained(load_base(), args.adapter_dir)
    tuned_model = tuned_model.merge_and_unload()  # single model for fair timing
    base_model.eval()
    tuned_model.eval()
    print("Loaded base model and merged LoRA adapter for evaluation.")

    test_ds = load_from_disk(str(Path(args.data_dir) / "test"))
    print(f"Held-out set: {len(test_ds)} examples")

    # --- 1. Perplexity ---
    base_nll, base_ppl = heldout_loss(base_model, tokenizer, test_ds, args.max_seq_length,
                                      template=args.prompt_template)
    tuned_nll, tuned_ppl = heldout_loss(tuned_model, tokenizer, test_ds, args.max_seq_length,
                                        template=args.prompt_template)
    print(f"\nHeld-out NLL  | base: {base_nll:.4f} | tuned: {tuned_nll:.4f}")
    print(f"Held-out PPL  | base: {base_ppl:.2f} | tuned: {tuned_ppl:.2f}")

    # --- Write results.md incrementally (survives interruptions) ---
    # The header (perplexity) is written before generation; the sample
    # section is written in one go after generation because the gallery
    # overview table needs all samples up front.
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    results_path = out_dir / "results.md"
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(build_results_header(ts, args.model_id, args.adapter_dir,
                                     base_nll, base_ppl, tuned_nll, tuned_ppl))

    # --- 2. Side-by-side generations ---
    samples = []
    for i, ex in enumerate(test_ds.select(range(min(args.num_samples, len(test_ds)))), 1):
        prompt = build_prompt(ex["instruction"], ex["input"],
                              template=args.prompt_template)
        sample = {
            "instruction": ex["instruction"] + (f"\nInput: {ex['input']}" if ex["input"] else ""),
            "reference": ex["response"],
            "base": generate(base_model, tokenizer, prompt, args.max_new_tokens),
            "tuned": generate(tuned_model, tokenizer, prompt, args.max_new_tokens),
        }
        samples.append(sample)
        print(f"  generated {len(samples)}/{args.num_samples} samples")

    with open(results_path, "a", encoding="utf-8") as f:
        f.write(build_gallery_table(samples))
        for i, sample in enumerate(samples, 1):
            f.write("\n".join([
                f"### Sample {i}",
                "",
                f"**Instruction:** {md_escape(sample['instruction'], 300)}",
                "",
                "| | |",
                "|---|---|",
                f"| **Base** | {md_escape(sample['base'])} |",
                f"| **LoRA-tuned** | {md_escape(sample['tuned'])} |",
                f"| **Reference** | {md_escape(sample['reference'])} |",
                "",
            ]))

    # --- 3. Optional ROUGE on the summarization subset ---
    if args.rouge:
        summary_examples = summarization_subset(test_ds)
        print(f"\nSummarization subset: {len(summary_examples)} "
              f"of {len(test_ds)} held-out examples")
        if summary_examples:
            base_scores, tuned_scores = [], []
            for ex in summary_examples:
                prompt = build_prompt(ex["instruction"], ex["input"],
                                      template=args.prompt_template)
                base_scores.append(score_rouge(
                    generate(base_model, tokenizer, prompt, args.max_new_tokens),
                    ex["response"]))
                tuned_scores.append(score_rouge(
                    generate(tuned_model, tokenizer, prompt, args.max_new_tokens),
                    ex["response"]))
            base_mean, tuned_mean = mean_rouge(base_scores), mean_rouge(tuned_scores)
            print("ROUGE F1 (mean over summarization subset):")
            for name in ("rouge1", "rouge2", "rougeL"):
                print(f"  {name}: base {base_mean[name]['f1']:.3f} | "
                      f"tuned {tuned_mean[name]['f1']:.3f}")
            with open(results_path, "a", encoding="utf-8") as f:
                f.write("\n".join([
                    "",
                    f"## ROUGE on the summarization subset "
                    f"(n={len(summary_examples)}, greedy decoding)",
                    "",
                    "| Metric | Base F1 | LoRA-tuned F1 |",
                    "|--------|---------|--------------|",
                    *[
                        f"| {name} | {base_mean[name]['f1']:.3f} | "
                        f"{tuned_mean[name]['f1']:.3f} |"
                        for name in ("rouge1", "rouge2", "rougeL")
                    ],
                    "",
                    "> Subset = held-out examples whose instruction asks for a "
                    "summary (`summarize` / `summary` / `summarization`); "
                    "scored against the reference response with the "
                    "dependency-free implementation in `src/rouge.py`.",
                    "",
                ]))
        else:
            print("No summarization examples in the held-out set; "
                  "skipping ROUGE section.")

    # --- 4. Optional LLM judge (appended at the end) ---
    if args.judge:
        if args.judge_local:
            judge_model_id = resolve_judge_local_model(
                args.judge_local_model, args.model_id)
            if judge_model_id == args.model_id:
                # No second download: judge with the base model already loaded.
                judge_model_obj, judge_tokenizer = base_model, tokenizer
                print(f"Local judge: reusing base model ({judge_model_id})")
            else:
                judge_tokenizer = ensure_pad_token(
                    AutoTokenizer.from_pretrained(judge_model_id,
                                                  trust_remote_code=True))
                judge_tokenizer.padding_side = "right"
                judge_model_obj = AutoModelForCausalLM.from_pretrained(
                    judge_model_id, trust_remote_code=True, dtype=dtype,
                    device_map="auto" if torch.cuda.is_available() else None)
                judge_model_obj.eval()
                print(f"Local judge: loaded {judge_model_id}")
            wins = run_judge_local(samples, judge_model_obj, judge_tokenizer,
                                   template=args.prompt_template)
            judge_label = f"{judge_model_id} (local model)"
            judge_note = (
                f"> Judged locally by `{judge_model_id}` -- no API key "
                "needed. Each pair was judged in both orders; a win counts "
                "only when the judge agreed in both orderings. A small local "
                "judge (especially the same base model being evaluated) is "
                "noisy -- treat the win rate as a rough signal, and pass "
                "`--judge-local-model` with a stronger instruction-tuned "
                "model for real comparisons.")
        else:
            judge_model = resolve_judge_model(args.judge_model)
            wins = run_judge(samples, judge_model)
            judge_label = judge_model
            judge_note = (
                "> Each pair was judged in both orders; a win counts only "
                "when the judge agreed in both orderings (mitigates "
                "position bias).")
        total = sum(wins.values())
        print(f"\nLLM-as-judge ({judge_label}): tuned wins {wins['tuned']}/{total}, "
              f"base wins {wins['base']}/{total}, ties {wins['tie']}/{total}")
        with open(results_path, "a", encoding="utf-8") as f:
            f.write("\n".join([
                "",
                f"## LLM-as-judge pairwise win rate (`{judge_label}`)",
                "",
                f"- Tuned wins: **{wins['tuned']}/{total}**",
                f"- Base wins: {wins['base']}/{total}",
                f"- Ties / inconsistent: {wins['tie']}/{total}",
                "",
                judge_note,
                "",
            ]))

    print(f"\nWrote {results_path}")


if __name__ == "__main__":
    main()
