# CLAUDE.md

Guidance for Claude Code (or any AI pair-programming assistant) working in this repo.

## Project

DPO alignment for tool-call timing/turn-taking in voice agents. Full design doc in
`docs/project-doc.md`. Read it before making structural changes — the labeling rubric
and data pipeline design are load-bearing decisions, not implementation details to
improvise around.

## Core principles

1. **Structural labels are ground truth by construction.** The data generation script
   tracks slot-fill state directly; never infer a structural label (Correct/Early/Late/
   Wrong-tool) from text after the fact — compute it from tracked state.
2. **LLM calls are scoped narrowly.** LLMs are used for (a) surface realism of scripted
   turns, and (b) labeling the "sufficient-but-incomplete" ambiguous subset only. Do not
   let LLM judgment creep into categories that have a deterministic rule — that undermines
   the project's core "provably correct by construction" data-quality claim.
3. **Every training run is config-driven.** No hardcoded hyperparameters in training
   scripts — read from `configs/*.yaml`. Every run must be reproducible from its config
   alone.
4. **Every run is logged to W&B** with config, data version hash, and eval metrics.
   Don't skip tracking for "quick" runs — the project's value partly rests on being able
   to show a clean experiment history.
5. **Honest tradeoffs over headline wins.** If DPO doesn't improve a category, or the
   LLM-judged subset doesn't measurably help (see the structural-only ablation in the
   eval design), report that plainly. This mirrors the InferLab convention.

## Current milestone

Week 1 — data generation pipeline (scenario scripting, slot-state tracking, surface-realism
pass, preference pair generation). See `docs/project-doc.md` Section 3 and Section 7
(timeline) for full context.

## Conventions

- Python 3.11+, type hints throughout
- `pytest` for tests, especially for the structural labeler (it must be exhaustively
  tested — it's the correctness backbone of the whole dataset)
- Dataset outputs are content-hashed and versioned before any training run consumes them
- Commit messages: what changed + why, not just what
