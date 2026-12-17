"""Runs both the base model and the DPO-tuned (LoRA) model over the eval
set, generating a response for each prompt with greedy decoding, and
saves parsed results for the metrics step.

Loads the base model once; generates all base-model responses first, then
applies the LoRA adapter in-place and generates all DPO responses — avoids
holding two full model copies in VRAM simultaneously.

Usage:
    python -m tool_timing_dpo.eval.run_inference               # full eval set
    python -m tool_timing_dpo.eval.run_inference --limit 20    # quick timing check
"""

import argparse
import json

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from tool_timing_dpo.eval.parse_response import parse_model_output

LORA_CONFIG_PATH = "configs/lora.yaml"
DPO_CONFIG_PATH = "configs/dpo.yaml"
EVAL_DATA_PATH = "data/generated/dpo_eval.jsonl"
OUTPUT_PATH = "data/generated/eval_results.jsonl"

MAX_NEW_TOKENS = 128


def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_eval_prompts(path: str, limit: int | None = None) -> list[dict]:
    with open(path) as f:
        records = [json.loads(line) for line in f]
    return records[:limit] if limit else records


@torch.no_grad()
def generate_response(model, tokenizer, prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    output_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    generated = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only run on the first N eval examples (for a quick timing check).",
    )
    args = parser.parse_args()

    lora_cfg = load_yaml(LORA_CONFIG_PATH)
    dpo_cfg = load_yaml(DPO_CONFIG_PATH)
    base_model_name = lora_cfg["base_model"]
    adapter_path = dpo_cfg["output_dir"]

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()

    eval_records = load_eval_prompts(EVAL_DATA_PATH, limit=args.limit)
    print(
        f"Running inference on {len(eval_records)} eval examples"
        f"{' (limited)' if args.limit else ''}..."
    )

    print("Generating base-model responses...")
    base_outputs = []
    for i, record in enumerate(eval_records):
        text = generate_response(model, tokenizer, record["prompt"])
        base_outputs.append(text)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(eval_records)}")

    print(f"Loading LoRA adapter from {adapter_path}...")
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    print("Generating DPO-model responses...")
    dpo_outputs = []
    for i, record in enumerate(eval_records):
        text = generate_response(model, tokenizer, record["prompt"])
        dpo_outputs.append(text)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(eval_records)}")

    output_path = (
        OUTPUT_PATH
        if not args.limit
        else OUTPUT_PATH.replace(".jsonl", "_limited.jsonl")
    )
    with open(output_path, "w") as f:
        for record, base_text, dpo_text in zip(eval_records, base_outputs, dpo_outputs):
            base_parsed = parse_model_output(base_text)
            dpo_parsed = parse_model_output(dpo_text)

            result = {
                "prompt": record["prompt"],
                "chosen_label": record.get("chosen_label"),
                "expected_chosen": record["chosen"],
                "expected_rejected": record["rejected"],
                "base_action": base_parsed.action,
                "base_tool_name": base_parsed.tool_name,
                "base_raw": base_parsed.raw_text,
                "dpo_action": dpo_parsed.action,
                "dpo_tool_name": dpo_parsed.tool_name,
                "dpo_raw": dpo_parsed.raw_text,
            }
            f.write(json.dumps(result) + "\n")

    print(f"\nWrote {len(eval_records)} results to {output_path}")


if __name__ == "__main__":
    main()
