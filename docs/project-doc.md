# DPO Alignment for Tool-Call Timing & Turn-Taking in Voice Agents

**Portfolio project — Staff ML Engineer candidacy**

---

## 1. Problem Statement & Motivation

### The problem

Conversational AI agents that use tools (function-calling, RAG lookups, API calls) face a decision most portfolio projects ignore entirely: **not just *how* to call a tool, but *when*.**

Three concrete failure modes show up constantly in production agent systems:

1. **Premature tool-calling** — the agent invokes a tool before the user has finished providing necessary information (e.g., calling a booking API with an incomplete date/location because it didn't wait for the user to finish speaking/typing).
2. **Delayed/missed tool-calling** — the agent has enough information to act but instead asks an unnecessary clarifying question or produces a generic response, creating latency and a worse user experience.
3. **Wrong-tool selection under ambiguity** — less about timing, more about decisiveness, but often entangled with the above (agent hesitates, picks the wrong tool as a hedge).

This is especially acute in **voice agents**, where turn-taking has a real-time cost that text chat doesn't: a premature tool call can't be silently corrected mid-response the way a chat UI might allow, and a delayed response breaks conversational flow in a way users notice immediately.

### Why this is underexplored

The overwhelming majority of public DPO projects and tutorials target generic **helpfulness/harmlessness** preference tuning (HH-RLHF, UltraFeedback-style). Almost none target **decision-timing** as the preference axis. This is a real, nameable gap — and one that maps directly onto a problem every company building conversational/agentic AI products has to solve, regardless of vertical (customer support, voice assistants, coding agents, healthcare intake bots, etc.).

### Why DPO is the right tool here

- The preference signal ("this response called the tool at the right moment" vs. "this one didn't") is naturally **pairwise and comparative**, not a single scalar reward — DPO's native format.
- No need for a separately-trained reward model (unlike PPO/RLHF), which keeps the project's infra scope focused and single-GPU feasible.
- Preference data can be **generated programmatically via rule-based labeling** rather than sourced/licensed, directly avoiding the data-sourcing blocker that stalled the earlier Speech Instruction Tuning project.

### Candidacy relevance

This project is designed to demonstrate three things simultaneously, each independently valuable to Staff-level evaluation:

- **Modeling judgment**: applying DPO to a non-standard, self-defined preference axis rather than reproducing a known recipe on a known dataset.
- **Data engineering without data scarcity risk**: a synthetic generation + rule-based labeling pipeline, mirroring a technique with production precedent.
- **Production-grade training infra**: config-driven runs, experiment tracking, checkpointing, and a reusable eval harness — built once, applied rigorously.

---

## 2. Task Definition

### Labeling schema

Five timing/correctness categories, each assigned by either **structural (rule-based)** or **LLM-judge** labeling, depending on whether correctness is mechanically determinable from the scripted tool schema:

| Category | Definition | Labeler |
|---|---|---|
| **Correct** | All required slots for the invoked tool are filled at time of call, with no ambiguous sufficiency signal in play | Structural |
| **Early** | Tool called while ≥1 required slot is still empty/unresolved | Structural |
| **Wrong-tool** | Invoked tool's own required slots are filled, but a different tool matches the scripted user intent | Structural + light LLM check |
| **Late / missed** | All required slots were filled N turns prior; tool still hasn't been called (turn-delay threshold, e.g. N ≥ 2) | Structural |
| **Sufficient-but-incomplete** | Required slots technically unfilled, but a competent agent would act now given implicit signals (e.g., "just get me anything to Chicago this weekend") | LLM judge only |

**Design rationale**: structural labeling covers the majority of cases deterministically (cheap, provably correct by construction, no labeler-quality risk). LLM judgment is reserved for the one category that genuinely requires intent understanding rather than slot-matching — this keeps the dataset defensible (most labels are verifiably correct) while still capturing the "real" turn-taking signal that differentiates this project from a plain slot-filling task.

**Target split**: ~70-80% structural, ~20-30% LLM-judged ambiguous subset.

### Tool schema set (13 tools, voice-agent flavored)

| # | Tool | Required params | Optional params |
|---|---|---|---|
| 1 | `book_flight` | destination, date | class, num_passengers |
| 2 | `search_restaurant` | cuisine, location | time, party_size |
| 3 | `schedule_appointment` | service_type, date | preferred_time, provider |
| 4 | `check_order_status` | order_id | — |
| 5 | `set_reminder` | task_description, datetime | recurrence |
| 6 | `transfer_to_agent` | reason | department |
| 7 | `look_up_account_balance` | account_type | — |
| 8 | `cancel_subscription` | subscription_id | reason |
| 9 | `control_smart_device` | device_name, action | value |
| 10 | `book_ride` | pickup_location, destination | ride_type, scheduled_time |
| 11 | `send_message` | recipient, message_content | urgency |
| 12 | `check_weather` | location | date |
| 13 | `play_media` | media_title | media_type, device |

Deliberately mixed complexity: single-required-slot tools (`check_order_status`, `look_up_account_balance`) keep a portion of labeling trivially unambiguous; multi-slot tools with optional params (`book_flight`, `book_ride`, `schedule_appointment`) are where "sufficient-but-incomplete" ambiguity naturally arises.

### Budget allocation ($30 API ceiling)

- **Majority spend**: synthetic transcript generation (scripting varied, natural-sounding conversations across the 13 tools) — the largest volume of API calls
- **Minor spend**: LLM-judge labeling of the ~20-30% ambiguous subset (short snippets, cheap model tier — well under $5 at current pricing for the expected volume)
- **Minor spend**: LLM-judge validation pass for the wrong-tool category at eval time

---

## 3. Data Generation Pipeline

### Design principle

Structural labels should fall out of the generation process itself, not be inferred after the fact from text. The generation script tracks ground-truth slot-fill state at every turn; an LLM is used only for *surface realism* (natural phrasing) and for the genuinely ambiguous "sufficient-but-incomplete" category — never for determining correctness where it's mechanically knowable.

### Pipeline stages

**1. Scenario scripting**
For each of the 13 tools, define several scenario templates that vary:
- Order in which required/optional slots are revealed (e.g., destination-then-date vs. date-then-destination)
- Number of turns over which information arrives (single-turn dump vs. multi-turn drip-feed)
- Presence of irrelevant chatter/hedging between informative turns
- Explicit "sufficient-but-incomplete" templates (vague-but-actionable phrasing) flagged for LLM-judge labeling

**2. Turn-by-turn slot-state tracking**
The script maintains ground-truth slot-fill state as each turn is scripted — this is the source of truth for structural labels (Correct / Early / Late / Wrong-tool), computed deterministically, no LLM involved.

**3. Surface realism pass (LLM)**
An LLM (e.g., Claude Haiku, cheap tier) converts each scripted slot-reveal step into natural conversational phrasing. Its role is purely stylistic — it does not decide correctness, only how the turn *sounds*. This is the majority of the API budget (highest call volume).

**4. Preference pair generation**
At each turn, generate two candidate agent responses: one that invokes the tool, one that doesn't (clarifying question / wait). The (chosen, rejected) label is assigned from the tracked slot-state:
- Slots filled → "call" = chosen, "wait" = rejected
- Slots missing → "wait" = chosen, "call" = rejected (early)
- Slots filled N+ turns ago, still not called → "call" = chosen, "wait" = rejected (late)

**5. Ambiguous-subset LLM-judge pass**
Scenarios flagged as "sufficient-but-incomplete" route through an LLM-judge call instead of the structural rule. The judge's rationale is logged alongside the label for later inspection/writeup — this is the one place labeling quality is not provably correct by construction, so it needs to be auditable.

**6. Wrong-tool negative pairs**
A smaller, separately generated set of transcripts where a plausible-but-incorrect tool is invoked (e.g., `set_reminder` called when `schedule_appointment` was clearly intended), producing additional rejected examples for the wrong-tool category.

### Output format

Each generated example stored as a structured record: `{transcript, tool_schema, slot_state_at_each_turn, chosen_response, rejected_response, label_category, labeler_type}` — the `labeler_type` field (structural vs. LLM-judge) is preserved through to training/eval, so results can later be sliced by label provenance (e.g., "does DPO performance differ on structurally-labeled vs. LLM-judged examples?").

---

## 4. Model & Training Setup

### Base model

**Qwen2.5-1.5B-Instruct** — chosen over Llama-3.2-1B for native tool-calling support (structured tool-call format in its chat template) and continuity with InferLab's model choice/tooling familiarity. No separate SFT stage: the instruct checkpoint already has adequate tool-calling and instruction-following behavior, so DPO trains directly on top of it — this keeps the project single-technique (DPO) and avoids reintroducing the "methodology comparison reads as a lab exercise" problem flagged earlier.

### Reference model

The frozen, unmodified Qwen2.5-1.5B-Instruct checkpoint serves as the DPO reference model (standard DPO setup — policy model is initialized from and regularized toward this reference via the KL term implicit in the DPO loss).

### Fine-tuning method

**LoRA**, not full fine-tuning — necessary for single-GPU (RTX 3070) feasibility and consistent with the "efficient single-GPU training" framing of the whole project.

- Target modules: attention projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`) at minimum; extend to MLP projections if VRAM allows after initial benchmarking
- Rank/alpha: start at r=16, alpha=32 as a reasonable default; treat as a tunable hyperparameter to sweep in Week 2, not a fixed choice — worth a small ablation (r=8 vs 16 vs 32) since rank sensitivity is itself a useful thing to report
- Precision: bf16 mixed precision (RTX 3070 supports it), gradient checkpointing enabled to control activation memory

### DPO hyperparameters (starting point, tunable)

- **Beta (KL penalty strength)**: 0.1 as a standard starting point — controls how far the policy is allowed to drift from the reference; worth a small sweep (0.05 / 0.1 / 0.3) since beta sensitivity is a well-known DPO pain point worth demonstrating awareness of
- **Learning rate**: ~5e-6 to 1e-5 range, typical for LoRA DPO on small models
- **Batch size**: as large as VRAM allows with gradient accumulation to reach an effective batch size of 32-64 preference pairs
- **Epochs**: 1-3 — DPO is prone to overfitting/reward-hacking-like degeneration with too many epochs on a small dataset; this is itself worth monitoring and reporting, not just assumed away

### Training library

TRL (`DPOTrainer`) on top of HF `transformers` for the training loop itself — unlike InferLab (where the engine internals were hand-implemented as the point of the project), here the training loop is not the differentiator; the *data*, *labeling rubric*, and *eval* are. Reusing a well-tested trainer keeps risk low and effort focused where the project's value actually lives.

---

## 5. Eval Design

### Primary metric: timing precision/recall vs. base model

For each label category (Correct / Early / Late / Wrong-tool), compute precision and recall of the DPO-tuned model's tool-call decisions against the ground-truth structural labels on a held-out test split, compared against the untuned base model. This is the headline result — a table showing, e.g., "base model calls tools early on X% of ambiguous cases; DPO-tuned model reduces this to Y%."

### Secondary metric: adapted agent-trajectory eval

Adapt the 27-scenario, 5-metric trajectory eval harness built for Podcasts Q&A (task success rate, trajectory efficiency, tool selection accuracy, error recovery rate, cost per task). Not a direct port — trajectory efficiency and cost-per-task metrics need reinterpretation for a single-turn-decision task rather than a multi-step RAG agent; tool selection accuracy carries over more directly. Document what was reused vs. redesigned — this adaptation work is itself worth a paragraph in the writeup, not something to hide.

### Tertiary check: LLM-judge validation on ambiguous subset

For the "sufficient-but-incomplete" category specifically, run a separate LLM-judge evaluation (different prompt/model than the one used for labeling, to avoid self-validation bias) to sanity-check that DPO-tuned behavior on this category aligns with human-plausible judgment, not just the training labeler's idiosyncrasies.

### Baseline comparisons

- Untuned Qwen2.5-1.5B-Instruct (zero-shot, tool schema in context)
- DPO-tuned model (primary result)
- Ablation: DPO-tuned model trained on structural-only labels (no LLM-judged ambiguous subset) — isolates how much the ambiguous-subset data actually contributes, directly answering "was the LLM-labeling step worth it"

---

## 6. Production Tooling

Applied uniformly, matching the "production-grade tooling" bar set for this project family (and reusing patterns from InferLab where applicable):

- **Experiment tracking**: W&B — every DPO run logged with LoRA config, beta, learning rate, data version, loss curves, eval metrics
- **Config-driven runs**: YAML/Hydra config for every hyperparameter — no hardcoded values, every run fully reproducible from its config file
- **Checkpointing/resumability**: save LoRA adapter weights + optimizer state + step count at intervals; verify a run can be killed and resumed cleanly
- **Data versioning**: generated datasets hashed/versioned (even simple content-hash-based snapshotting is sufficient) so a given training run's exact data is always traceable
- **Cost tracking**: $ and GPU-hours per run, plus the $ breakdown for the data generation/labeling API spend — feeds the "capability gained per dollar" framing used across this project family
- **Automated eval on checkpoints**: run the eval harness at intervals during training, not just at the end, to catch DPO degeneration (over-optimization toward the reward signal at the expense of general quality) early

---

## 7. Timeline (4 weeks)

| Week | Focus | Deliverable |
|---|---|---|
| **1** | Data generation pipeline: scenario scripting, slot-state tracking, surface-realism LLM pass, preference pair generation | Working generation script producing labeled (chosen, rejected) pairs across all 13 tools; first full dataset generated |
| **2** | LLM-judge labeling for ambiguous subset + wrong-tool negatives; DPO training setup (LoRA config, TRL DPOTrainer, W&B/config plumbing) | First DPO training run completed end-to-end; training infra (tracking, checkpointing, config-driven) fully wired |
| **3** | Eval harness adaptation (trajectory eval + timing precision/recall); run full eval suite against base model, DPO model, and structural-only ablation | Complete results table: base vs. DPO vs. ablation, across all label categories |
| **4** | Hyperparameter sweeps (LoRA rank, beta) if time allows; stretch goal (quantization); writeup, README, resume bullet drafting | Polished writeup with headline results, repo cleanup, demo artifact if time permits |

---

## 8. Stretch Goals

- **Quantization robustness check**: post-DPO, quantize the LoRA-merged model (int8/int4, reusing InferLab's quantization approach where applicable) and re-run the timing precision/recall eval — does tool-timing precision survive quantization, or degrade disproportionately vs. general instruction-following? This ties into the edge-deployment angle (Qualcomm/Samsung/Tesla-relevant: on-device voice agents need both DPO-quality behavior *and* quantized efficiency, and it's an open question whether alignment gains are robust to post-training compression)
- **LoRA rank ablation**: r=8 vs 16 vs 32 — capability vs. training cost tradeoff, feeds the "capability per dollar" framing
- **Beta sensitivity sweep**: demonstrates awareness of a known DPO failure mode (too-low beta → reward over-optimization/degenerate outputs; too-high beta → insufficient behavior change)
