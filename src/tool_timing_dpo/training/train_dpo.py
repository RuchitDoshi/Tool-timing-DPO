"""LoRA + DPO training via TRL's DPOTrainer.

Reads hyperparameters from configs/lora.yaml and a DPO config (dpo.yaml for
the real run, dpo_smoke_test.yaml for a fast validation run) — no
hardcoded values, every run reproducible from its config alone.

Filters config kwargs against the installed TRL version's actual DPOConfig
fields, since these have changed across TRL releases — prints a warning
for anything dropped rather than crashing.

Usage:
    python -m tool_timing_dpo.training.train_dpo                          # full run
    python -m tool_timing_dpo.training.train_dpo --smoke-test --no-wandb  # validation run
"""

import argparse
import dataclasses
import os

import wandb
import yaml
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer
import json

from datasets import Dataset

LORA_CONFIG_PATH = "configs/lora.yaml"


def load_jsonl_as_dataset(path: str) -> Dataset:
    with open(path) as f:
        records = [json.loads(line) for line in f]
    return Dataset.from_list(records)


def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        dpo_cfg = load_yaml("configs/dpo_smoke_test.yaml")
        train_path = "data/generated/dpo_train_smoke.jsonl"
        eval_path = "data/generated/dpo_eval_smoke.jsonl"
    else:
        dpo_cfg = load_yaml("configs/dpo.yaml")
        train_path = dpo_cfg["data_path"]
        eval_path = "data/generated/dpo_eval.jsonl"

    dpo_cfg["learning_rate"] = float(dpo_cfg["learning_rate"])
    lora_cfg = load_yaml(LORA_CONFIG_PATH)
    base_model = lora_cfg["base_model"]

    use_wandb = not args.no_wandb
    if use_wandb:
        os.environ["WANDB_PROJECT"] = dpo_cfg["wandb_project"]
        wandb.init(project=dpo_cfg["wandb_project"], config=dpo_cfg)

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype="bfloat16")

    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
    )

    train_dataset = load_jsonl_as_dataset(train_path)
    eval_dataset = load_jsonl_as_dataset(eval_path)

    training_kwargs = dict(
        beta=dpo_cfg["beta"],
        learning_rate=dpo_cfg["learning_rate"],
        per_device_train_batch_size=dpo_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=dpo_cfg["gradient_accumulation_steps"],
        gradient_checkpointing=dpo_cfg["gradient_checkpointing"],
        bf16=dpo_cfg["bf16"],
        max_prompt_length=dpo_cfg["max_prompt_length"],  # dropped below if unsupported
        max_length=dpo_cfg["max_length"],
        logging_steps=dpo_cfg["logging_steps"],
        eval_steps=dpo_cfg["eval_steps"],
        save_steps=dpo_cfg["save_steps"],
        output_dir=dpo_cfg["output_dir"],
        report_to="wandb" if use_wandb else "none",
        eval_strategy="steps",
        dataset_num_proc=dpo_cfg.get("dataset_num_proc", 1),
        per_device_eval_batch_size=dpo_cfg.get("per_device_eval_batch_size", 1),
    )
    if "max_steps" in dpo_cfg:
        training_kwargs["max_steps"] = dpo_cfg["max_steps"]
    else:
        training_kwargs["num_train_epochs"] = dpo_cfg["num_train_epochs"]

    valid_fields = {f.name for f in dataclasses.fields(DPOConfig)}
    filtered_kwargs = {k: v for k, v in training_kwargs.items() if k in valid_fields}
    dropped = set(training_kwargs) - valid_fields
    if dropped:
        print(
            f"Warning: DPOConfig in this TRL version doesn't accept: {dropped} — dropped."
        )

    training_args = DPOConfig(**filtered_kwargs)

    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model(dpo_cfg["output_dir"])
    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
