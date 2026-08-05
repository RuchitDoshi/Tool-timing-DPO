"""Top-level dataset generation script — ties scenario_generator + orchestrator
together across all 13 tools, reading config from configs/data_gen.yaml.

Resume-safe: writes each scenario's pairs incrementally, and on restart
skips scenario_ids already present in the output file — so a crash or
interrupt mid-run doesn't lose progress or double-spend on API calls.

Usage:
    python scripts/generate_dataset.py
"""

import json
from pathlib import Path

import yaml
from dotenv import load_dotenv
from tool_timing_dpo.generation.cost_tracker import cost_tracker
from tool_timing_dpo.generation.orchestrator import generate_pairs_for_scenario
from tool_timing_dpo.generation.scenario_generator import generate_scenarios_for_tool

load_dotenv()


CONFIG_PATH = "configs/data_gen.yaml"


def load_tool_schemas(tools_file: str) -> dict[str, list[str]]:
    with open(tools_file) as f:
        data = yaml.safe_load(f)
    return {tool["name"]: tool["required"] for tool in data["tools"]}


def load_completed_scenario_ids(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()
    completed = set()
    with open(output_path) as f:
        for line in f:
            record = json.loads(line)
            completed.add(record["scenario_id"])
    return completed


def main():
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    required_slots = load_tool_schemas(config["tools_file"])

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "preference_pairs.jsonl"

    already_done = load_completed_scenario_ids(output_path)
    if already_done:
        print(f"Resuming — {len(already_done)} scenarios already completed.")

    total_pairs_written = 0
    label_counts: dict[str, int] = {}
    labeler_counts: dict[str, int] = {}

    with open(output_path, "a") as out_f:
        for tool_name, required in required_slots.items():
            scenarios = generate_scenarios_for_tool(
                tool_name=tool_name,
                required_slots=required,
                count=config["scenarios_per_tool"],
                seed=config["seed"],
                ambiguous_probability=1 - config["structural_fraction"],
            )

            new_scenarios = [s for s in scenarios if s.scenario_id not in already_done]
            skipped = len(scenarios) - len(new_scenarios)
            print(
                f"{tool_name}: {len(scenarios)} scenarios "
                f"({skipped} already done, {len(new_scenarios)} to process)"
            )

            for scenario in new_scenarios:
                try:
                    pairs = generate_pairs_for_scenario(
                        scenario,
                        required_slots=required_slots,
                        late_threshold=config["late_turn_threshold"],
                        wrong_tool_probability=config["wrong_tool_fraction"],
                        seed=config["seed"],
                    )
                except Exception as e:
                    print(f"  FAILED on {scenario.scenario_id}: {e}")
                    continue

                for pair in pairs:
                    out_f.write(json.dumps(pair.__dict__) + "\n")
                    total_pairs_written += 1
                    label_counts[pair.chosen_label] = (
                        label_counts.get(pair.chosen_label, 0) + 1
                    )
                    labeler_counts[pair.labeler_type] = (
                        labeler_counts.get(pair.labeler_type, 0) + 1
                    )
                out_f.flush()

            print(f"  -> running cost so far: {cost_tracker.summary()}")

    print(f"\nWrote {total_pairs_written} new preference pairs to {output_path}")
    print(f"By labeler type (this run): {labeler_counts}")
    print(f"By chosen label (this run): {label_counts}")
    print(f"\nTotal LLM spend this run: {cost_tracker.summary()}")


if __name__ == "__main__":
    main()
