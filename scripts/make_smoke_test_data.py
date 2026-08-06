"""Creates a tiny slice of train/eval data for smoke-testing the training
pipeline before committing to a full run.

Usage:
    python scripts/make_smoke_test_data.py
"""

N_TRAIN = 20
N_EVAL = 5


def slice_file(src_path: str, dst_path: str, n: int):
    with open(src_path) as f:
        lines = [next(f) for _ in range(n)]
    with open(dst_path, "w") as f:
        f.writelines(lines)
    print(f"{dst_path}: {n} records")


if __name__ == "__main__":
    slice_file(
        "data/generated/dpo_train.jsonl",
        "data/generated/dpo_train_smoke.jsonl",
        N_TRAIN,
    )
    slice_file(
        "data/generated/dpo_eval.jsonl", "data/generated/dpo_eval_smoke.jsonl", N_EVAL
    )
