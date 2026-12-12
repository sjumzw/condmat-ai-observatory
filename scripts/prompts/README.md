# Local Prompt Templates (Externalized)

Detailed LLM system prompts are intentionally kept external (`private_*.txt`, excluded via `.gitignore`) rather than embedded in public source files.

## Pipeline Overview (3 Lines)
1. **Stage 3 (`private_stage3_vocab_prompt.txt`):** Classifies 1–3-gram candidates into `ai_method` (7 parent groups), `physics_target`, or `noise` with a canonical label.
2. **Stage 5b (`private_stage5b_7fields_prompt.txt`):** Extracts 7 grounded evidence fields (problem, validation level, dataset scale, compute cost, baselines, author-stated limitations, code/data availability) plus bottleneck tags from 3 full-text blocks.
3. **Stage 6a Triage (`private_stage6a_sdl_triage_prompt.txt`):** Triages closed-loop / self-driving synthesis candidates into wet-lab autonomous SDL, human-in-the-loop BO, in-silico replay, review/perspective, or non-synthesis false positives.
4. **Stage 6a 6-Field SDL Audit (`private_stage6a_sdl_6fields_prompt.txt`):** Extracts 6 wet-lab SDL fields (execution mode, trial budget, characterization feedback, physics prior integration, synthesis failure bottlenecks, and protocol/negative-data openness) paired with short verbatim quotes.
5. **Stage 6b 6-Field Whitespace & CS-Flow Audit (`private_stage6b_6fields_prompt.txt`):** Extracts 6 structured fields (physics depth/role, validation level, physical barrier tags, CS method adaptation, code/data availability, and limitations) paired with short verbatim quotes across quantum whitespace, inbound `cs.*`, and battery control cohorts.

## Simplified Structured Output Example (1 Record)

```json
{
  "arxiv_id": "2609.29344",
  "validation_level": {
    "level": "experiment_verified",
    "details": "78 autonomous solid-state synthesis trials in A-Lab with XRD, EIS, and SEM-EDS",
    "quote": "Claims are validated through autonomous robotic solid-state synthesis in the A-Lab"
  },
  "limitations_and_failure_modes": {
    "items": ["Impurity phases compete with target NASICON phase in high-Na compositions"]
  },
  "code_and_data_availability": {
    "status": "open_code_and_data",
    "urls": ["https://github.com/CederGroupHub/cass"]
  },
  "part3_bottleneck_tags": ["synthesis_process_bottleneck", "sim_to_exp_gap", "data_scarcity_or_dft_cost"]
}
```

To run the LLM stages locally against an OpenAI-compatible server, place your custom prompt text files at:
- `scripts/prompts/private_stage3_vocab_prompt.txt`
- `scripts/prompts/private_stage5b_7fields_prompt.txt`
- `scripts/prompts/private_stage6a_sdl_triage_prompt.txt`
- `scripts/prompts/private_stage6a_sdl_6fields_prompt.txt`
- `scripts/prompts/private_stage6b_6fields_prompt.txt`
