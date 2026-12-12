# Condensed Matter AI Observatory (`cond-mat × AI`, 2016–2026)

Quantitative 10-year macro map, recent research-workflow pulse, and selective full-text evidence audit of AI and machine learning adoption across arXiv Condensed Matter Physics (`cond-mat`).

> **Interactive Report (GitHub Pages):** Serve `docs/` directly via GitHub Pages (`main` branch, `/docs` folder) or open `docs/index.html` locally—every page is 100% self-contained HTML with zero external CDN dependencies.

---

## Executive Highlights

- **10-Year Macro Map (Part 1, `2016-Q1`–`2026-Q4*`, 180,241 primary `cond-mat.*` papers):**
  - Excluding `cond-mat.dis-nn` (separated to avoid conflation with classical spin-glass and statistical neural-network theory), AI penetration climbed **22.9×**, from **0.45%** in `2016-Q1` to **10.38%** (`511 / 4,922`) in `2026-Q4*` (partial quarter through Dec 12, 2026).
  - Adoption is strongly concentrated in Materials Science (`cond-mat.mtrl-sci`: **23.10%** in `2026-Q4*`), versus 2.5%–6.0% across `mes-hall`, `supr-con`, `quant-gas`, `soft`, `str-el`, and `stat-mech`.
  - **Generational shift within AI papers (`2026-Q4*`):** Machine-Learning Interatomic Potentials (`mlip`) reached **27.6%** (`141` papers), while `llm_foundation` (pretrained models, LLMs, and agentic workflows) rose rapidly after 2025 to **13.9%** (`71` papers).
- **Recent Pulse & 4-Stage Workflow Map (Part 2, 52 arXiv announcement days, Sept 17 – Dec 4, 2026):**
  - Across **645** `cond-mat × AI` papers (excl. `dis-nn`, combining **394** primary `cond-mat` and **251** cross-listed papers from `cs.*` / `physics.*`), AI concentrates heavily in **Simulation / Calculation (59.7%)** and **Discovery / Design (38.9%)**, while **Synthesis / Process remains the thinnest stage at 12.6% (81 papers)**.
- **Full-Text Evidence Audit (Part 3, 24 curated frontier papers — 17 arXiv HTML + 7 PDF):**
  - Reading Methods and Results directly exposes systematic optimism in abstract-only tags: within the 24-paper shortlist (enriched for sim-to-exp bridges), **9 / 24 (37.5%)** include physical experimental validation (`5` experiment-verified + `4` mixed experiment & simulation), while **14 / 24 (58.3%)** remain DFT/ab initio or simulation-only (`1` review).
  - After reconciling author-owned repository links extracted from full text, **15 / 24 (62.5%)** provide confirmed open code or data (`7` open code & data, `8` open code only), with `2` upon request and `7` not stated within the extracted text window.
- **Wave-1 Ongoing Deep-Dives (Early Measured Results):**
  - **Track A2 (Self-Driving Labs & Closed-Loop Synthesis Triage):** Out of 171 lexical candidates over 10 years, 134 are synthesis/SDL-relevant—comprising **82 real wet-lab loops (61.2%)** (`53` autonomous/robotic SDL + `29` human-in-the-loop Bayesian optimization), **25 in-silico dataset-replay / simulated loops (18.7%)**, and **27 reviews/perspectives (20.1%)** (`37` false positives excluded).
  - **Track B1 (`cs.* ↔ cond-mat` Cross-Listing & Pure-Physics AI Whitespace):** Across 10 years (excl. `dis-nn`), **1,693** papers flowed inbound from `cs.*` into `cond-mat` alongside **2,113** outbound `cond-mat → cs.*` papers. Meanwhile, surging quantum-matter topics such as *altermagnetism* show just **2.19%** AI co-occurrence (`27 / 1,235`) and **0.16%** `cs.*` cross-listing (`2 / 1,235`), compared with **32.53%** AI co-occurrence (`95 / 292`) and **7.19%** `cs.*` cross-listing in *batteries*.

---

## Pipeline Overview (3 Lines + Example Output)

1. **Harvest & Extract:** Politely harvest `physics:cond-mat` metadata via arXiv OAI-PMH (one request at a time, >= 4s interval) and compute document-level boolean 1–3-gram frequencies across 44 quarters.
2. **Normalize & Aggregate:** Classify candidate n-grams (`4,473` terms) into `ai_method` (7 parent groups), `physics_target`, or `noise` via a local LLM with 314-term human review, then generate macro trend tables (`fig1`–`fig4`).
3. **Selective Full-Text Audit:** Fetch HTML/PDF full text for 24 curated inflection & frontier papers, split into 3 bounded blocks (Intro / Methods / Results & Limitations), and extract 7 strictly grounded evidence fields paired with short verbatim quotes.

Simplified example of one extracted record (`data_derived/stage5_extracted_7fields.json`):

```json
{
  "arxiv_id": "2609.29344",
  "primary_category": "cond-mat.mtrl-sci",
  "source_type": "arxiv_pdf",
  "fields": {
    "validation_level": {
      "level": "experiment_verified",
      "details": "78 autonomous solid-state synthesis trials in A-Lab with XRD, EIS, and SEM-EDS",
      "quote": "Claims are validated through autonomous robotic solid-state synthesis in the A-Lab"
    },
    "code_and_data_availability": {
      "status": "open_code_and_data",
      "urls": ["https://github.com/CederGroupHub/cass"]
    },
    "part3_bottleneck_tags": ["synthesis_process_bottleneck", "sim_to_exp_gap", "data_scarcity_or_dft_cost"]
  }
}
```

---

## Repository Layout

```text
condmat_ai_observatory/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── docs/                                # GitHub Pages root (self-contained, zero CDN)
│   ├── .nojekyll
│   ├── index.html                       # Master English pilot report & deep-dive highlights
│   ├── part1-macro-map.html             # Part 1: 10-year macro trends & Figs. 1–4
│   ├── part2-recent-pulse.html          # Part 2: 52-day workflow map & full-text verified picks
│   ├── part3-fulltext-evidence.html     # Part 3: 24-paper 7-field evidence explorer
│   └── methodology-and-caveats.html     # Population boundaries & 6 methodological caveats
├── data_derived/                        # Redistributable aggregate CSVs & structured JSONs (< 2.5 MB)
└── scripts/                             # Reproducible pipeline scripts (prompts externalized)
    ├── config.example.json
    ├── prompts/README.md
    └── stage1_*.py .. stage6b_*.py
```

---

## Key Caveats (Summary)

1. **Asymmetric lexical recall in Fig. 2 / Fig. 3:** Specific `gnn` (1 term) and `generative` (2 terms) counts represent conservative lexical lower bounds, whereas overall AI penetration (Fig. 1) captures broader terms (`machine learning`, `neural network`).
2. **Primary-category boundary in Part 1:** Part 1 tracks primary `cond-mat.*` (`180,241` papers); Part 2 and Deep-Dive Track B explicitly re-integrate `cs.*` cross-listed papers (`38.9%` of Part 2's AI corpus).
3. **Partial final quarter (`2026-Q4*`):** Harvested through Dec 12, 2026 (~73% of a full quarter); rates are robust while raw paper counts are lower bounds.
4. **Purposive sampling in Part 3 (`N = 24`):** Enriched for `mtrl-sci` (20/24) and sim-to-exp bridges; the 37.5% experimental rate reflects the curated shortlist, not the field-wide baseline.
5. **Bounded 3-block full-text window (19,500 chars):** Appendices or supplementary notes in 45–80 page papers may fall outside the extraction window; author URLs were additionally reconciled against full-text link extraction.

See [`docs/methodology-and-caveats.html`](docs/methodology-and-caveats.html) for full details.

---

## Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp scripts/config.example.json scripts/config.json

# Stage 1–2 (metadata harvest + statistical n-grams; polite >= 4s interval)
python scripts/stage1_fetch_oai.py
python scripts/stage2_ngrams.py

# Stage 3, 5b, 6a-triage require a local OpenAI-compatible LLM endpoint and local prompt files
# placed under scripts/prompts/private_*.txt (see scripts/prompts/README.md).
```

---

## Data Hygiene & Acknowledgment

- Bulk arXiv abstracts (`data/oai_condmat_raw.jsonl`, `*.parquet`) and full-text caches (`data/fulltext/`, `*.pdf`) are strictly excluded via `.gitignore` and are not redistributed.
- Detailed LLM system prompts are kept external (`scripts/prompts/private_*`, ignored by git); only the schema contract and a simplified output example are included.
- **Thank you to arXiv for use of its open access interoperability.**
