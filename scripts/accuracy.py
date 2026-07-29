"""
Phase 1: does quantization actually cost accuracy, or is it free?

GSM8K grade-school math, graded by exact match on the final number. The
absolute score is not the point (a 1.5B model will be mediocre) — the point
is the DELTA between two checkpoints scored on identical prompts with
identical greedy decoding. That is the number that turns "quantization is
basically free" from a blog-post claim into something you measured.

Run it twice and compare:
  uv run scripts/accuracy.py --model Qwen/Qwen2.5-1.5B-Instruct
  uv run scripts/accuracy.py --model <some-awq-checkpoint>
"""
import argparse
import csv
import os
import re
import time

from datasets import load_dataset

from engine import encode, load, run_batch

# Nudges the model toward a parseable ending. Without this, small models
# ramble and the grader can't find the answer — which would look like an
# accuracy loss that is really a parsing failure.
INSTRUCTION = (
    "Solve the problem step by step. "
    "End your response with the final numeric answer on its own line "
    "in the form '#### <number>'.\n\nProblem: "
)

NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_answer(text):
    """Prefer the number after '####'; otherwise fall back to the last one."""
    if "####" in text:
        tail = text.rsplit("####", 1)[1]
        match = NUMBER.search(tail)
        if match:
            return normalize(match.group())
    matches = NUMBER.findall(text)
    return normalize(matches[-1]) if matches else None


def normalize(s):
    s = s.replace(",", "").rstrip(".")
    try:
        # Compare numerically so "42" and "42.0" count as equal.
        return float(s)
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--n", type=int, default=100, help="examples to grade")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--out", default="results/accuracy.csv")
    parser.add_argument("--show-errors", type=int, default=0)
    args = parser.parse_args()

    print(f"Loading GSM8K ({args.n} examples)...")
    # Must be namespaced — the bare "gsm8k" alias is rejected by datasets>=5.
    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(args.n))
    questions = [INSTRUCTION + q for q in ds["question"]]
    # Gold answers always end in '#### <number>'.
    golds = [normalize(a.rsplit("####", 1)[1].strip()) for a in ds["answer"]]

    print(f"Loading {args.model}...")
    model, tokenizer = load(args.model, args.dtype)
    encoded = encode(tokenizer, questions)

    correct, unparseable, peak_mem = 0, 0, 0.0
    errors = []
    t0 = time.perf_counter()

    for start in range(0, len(encoded), args.batch_size):
        chunk = encoded[start : start + args.batch_size]
        res = run_batch(model, tokenizer, chunk, args.max_new_tokens)
        peak_mem = max(peak_mem, res.peak_mem_gb)

        for offset, text in enumerate(res.texts):
            i = start + offset
            pred = extract_answer(text)
            if pred is None:
                unparseable += 1
            elif pred == golds[i]:
                correct += 1
            elif len(errors) < args.show_errors:
                errors.append((ds["question"][i], golds[i], pred, text))

        done = start + len(chunk)
        print(f"  {done}/{len(encoded)}  running accuracy {correct / done:.1%}")

    elapsed = time.perf_counter() - t0
    accuracy = correct / len(encoded)

    print("\n--- Results ---")
    print(f"Model:        {args.model}")
    print(f"Accuracy:     {accuracy:.1%}  ({correct}/{len(encoded)})")
    print(f"Unparseable:  {unparseable}")
    print(f"Peak VRAM:    {peak_mem:.2f} GB")
    print(f"Wall clock:   {elapsed:.1f}s")

    for q, gold, pred, text in errors:
        print(f"\n[Q] {q[:120]}\n[gold] {gold}  [pred] {pred}\n[out] {text[-300:]}")

    # Append, so successive runs of different checkpoints line up for comparison.
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    exists = os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(
                ["model", "dtype", "n", "accuracy", "correct", "unparseable",
                 "peak_mem_gb", "wall_s"]
            )
        writer.writerow(
            [args.model, args.dtype, len(encoded), round(accuracy, 4), correct,
             unparseable, round(peak_mem, 2), round(elapsed, 1)]
        )
    print(f"\nAppended to {args.out}")


if __name__ == "__main__":
    main()
