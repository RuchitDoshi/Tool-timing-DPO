# tool-timing-dpo

DPO alignment for tool-call timing and turn-taking in voice agents.

Most public DPO projects target generic helpfulness/harmlessness. This one targets a
narrower, underexplored preference axis: **not just how an agent calls a tool, but when** —
premature calls (missing required info), delayed/missed calls, and wrong-tool selection
under ambiguity. This is a real, nameable failure mode in production conversational agents,
particularly acute in voice interfaces where turn-taking has a real-time cost.

Full project design doc: see `docs/project-doc.md` (or the canonical copy in Google Drive).

## Project structure

- `src/tool_timing_dpo/schemas/` — 13 voice-agent tool schema definitions (required/optional params)
- `src/tool_timing_dpo/generation/` — synthetic scenario scripting, ground-truth slot-state tracking, LLM surface-realism pass
- `src/tool_timing_dpo/labeling/` — structural (rule-based) labeler + LLM-judge labeler for the ambiguous "sufficient-but-incomplete" subset
- `src/tool_timing_dpo/training/` — LoRA config + DPO training (TRL `DPOTrainer` wrapper)
- `src/tool_timing_dpo/eval/` — timing precision/recall, adapted agent-trajectory eval, LLM-judge validation pass

## Status

Early scaffold — see `CLAUDE.md` for current milestone and conventions.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Model

Base: Qwen2.5-1.5B-Instruct. Fine-tuning via LoRA (single-GPU, RTX 3070 target).
