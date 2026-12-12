#!/usr/bin/env python3
"""Deep-Dive Track A1: Extract 10-year Self-Driving Lab / Closed-Loop Synthesis candidates from Parquet."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PARQUET_PATH = BASE_DIR / "data" / "condmat_2016_2026.parquet"
OUT_Q_CSV = BASE_DIR / "out" / "deepdive_a_sdl_quarterly.csv"
OUT_CAND_JSON = BASE_DIR / "out" / "deepdive_a_sdl_candidates.json"

STRONG_SDL_PAT = re.compile(
    r"\b("
    r"self-driving lab(?:orator(?:y|ies))?|"
    r"autonomous synthesis|"
    r"robotic synthesis|"
    r"autonomous laboratory|"
    r"autonomous experimentation|"
    r"closed-loop synthesis|"
    r"autonomous materials discovery|"
    r"autonomous discovery|"
    r"robotic platform"
    r")\b",
    re.IGNORECASE,
)

LOOP_PAT = re.compile(
    r"\b(closed-loop|active learning|bayesian optimization)\b",
    re.IGNORECASE,
)

SYNTH_CONTEXT_PAT = re.compile(
    r"\b("
    r"solid-state synthesis|thin-film synthesis|thin film growth|sputtering|pulsed laser deposition|"
    r"molecular beam epitaxy|chemical vapor deposition|hydrothermal synthesis|solvothermal|"
    r"reticular synthesis|mof synthesis|high-throughput synthesis|experimental synthesis|"
    r"synthesis recipe|synthesis condition|synthesis parameter|electrolyte formulation|"
    r"catalyst synthesis|ceramic synthesis|annealing|calcination|precursor"
    r")\b",
    re.IGNORECASE,
)


def main() -> int:
    df = pd.read_parquet(PARQUET_PATH)
    quarters = sorted(df["quarter"].dropna().unique().tolist())

    q_counts: Counter[str] = Counter()
    q_strong: Counter[str] = Counter()
    candidates = []

    for row in df.itertuples(index=False):
        pcat = str(row.primary_category or "")
        cats = [str(c) for c in (row.categories if row.categories is not None else [])]
        cm_cats = [c for c in cats if c.startswith("cond-mat")]
        if pcat == "cond-mat.dis-nn" or (not bool(row.is_primary_condmat) and cm_cats == ["cond-mat.dis-nn"]):
            continue

        text = f"{row.title or ''}\n{row.abstract or ''}"
        strong_hits = sorted({m.group(0).lower() for m in STRONG_SDL_PAT.finditer(text)})
        loop_hits = sorted({m.group(0).lower() for m in LOOP_PAT.finditer(text)})
        synth_hits = sorted({m.group(0).lower() for m in SYNTH_CONTEXT_PAT.finditer(text)})

        is_strong = bool(strong_hits)
        is_combo = bool(loop_hits and synth_hits)
        if not (is_strong or is_combo):
            continue

        q = str(row.quarter)
        q_counts[q] += 1
        if is_strong:
            q_strong[q] += 1

        candidates.append({
            "arxiv_id": str(row.arxiv_id),
            "created_ym": str(row.created_ym),
            "quarter": q,
            "primary_category": pcat,
            "is_primary_condmat": bool(row.is_primary_condmat),
            "match_tier": "strong_sdl" if is_strong else "loop_plus_synthesis",
            "strong_hits": strong_hits,
            "loop_hits": loop_hits,
            "synth_hits": synth_hits,
            "title": str(row.title or ""),
            "abstract": str(row.abstract or ""),
        })

    q_rows = [
        {
            "quarter": q,
            "total_sdl_candidates": q_counts.get(q, 0),
            "strong_sdl_candidates": q_strong.get(q, 0),
            "loop_plus_synthesis_candidates": q_counts.get(q, 0) - q_strong.get(q, 0),
        }
        for q in quarters
    ]
    pd.DataFrame(q_rows).to_csv(OUT_Q_CSV, index=False)

    candidates.sort(key=lambda x: (x["created_ym"], x["arxiv_id"]), reverse=True)
    OUT_CAND_JSON.write_text(
        json.dumps(
            {
                "total_candidates": len(candidates),
                "strong_sdl_count": sum(1 for c in candidates if c["match_tier"] == "strong_sdl"),
                "loop_plus_synthesis_count": sum(1 for c in candidates if c["match_tier"] == "loop_plus_synthesis"),
                "recent_2y_count": sum(1 for c in candidates if c["quarter"] >= "2025-Q1"),
                "primary_category_top": dict(Counter(c["primary_category"] for c in candidates).most_common(10)),
                "candidates": candidates,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "total_candidates": len(candidates),
                "strong_sdl_count": sum(1 for c in candidates if c["match_tier"] == "strong_sdl"),
                "loop_plus_synthesis_count": sum(1 for c in candidates if c["match_tier"] == "loop_plus_synthesis"),
                "recent_2y_count": sum(1 for c in candidates if c["quarter"] >= "2025-Q1"),
                "primary_category_top": dict(Counter(c["primary_category"] for c in candidates).most_common(8)),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
