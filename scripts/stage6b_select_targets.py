#!/usr/bin/env python3
"""Deep-Dive Track B Step 1: Select & deduplicate 3 recent-2y cohorts from Parquet."""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
from stage2_ngrams import extract_doc_ngrams  # noqa: E402

PARQUET_PATH = BASE_DIR / "data" / "condmat_2016_2026.parquet"
VOCAB_PATH = BASE_DIR / "out" / "vocab_map_final.json"
OUT_PATH = BASE_DIR / "out" / "deepdive_b_targets.json"

RECENT_QUARTERS = {
    "2025-Q1", "2025-Q2", "2025-Q3", "2025-Q4",
    "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4",
}
QUANTUM_CANONS = {"altermagnetism", "bilayer nickelates", "superconductivity"}
CONTROL_CANONS = {"batteries"}


def main() -> int:
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["entries"]
    ai_term_to_group: dict[str, str] = {}
    phys_term_to_canon: dict[str, str] = {}

    for e in vocab:
        role = e["role"]
        term = e["term"]
        if role == "ai_method":
            ai_term_to_group[term] = e["parent_group"] or "other_ai"
        elif role == "physics_target":
            phys_term_to_canon[term] = (e.get("canonical") or term).strip().lower()

    df = pd.read_parquet(PARQUET_PATH)
    df = df[df["quarter"].isin(RECENT_QUARTERS)].copy()

    targets_by_id: dict[str, dict] = {}
    cohort_counts: Counter[str] = Counter()

    for row in df.itertuples(index=False):
        pcat = str(row.primary_category or "")
        cats = [str(c) for c in (row.categories if row.categories is not None else [])]
        is_prim_cm = bool(row.is_primary_condmat)
        is_prim_cs = pcat.startswith("cs.")
        cm_cats = [c for c in cats if c.startswith("cond-mat")]
        is_dis_nn_only = (pcat == "cond-mat.dis-nn") or (not is_prim_cm and cm_cats == ["cond-mat.dis-nn"])

        if pcat == "cond-mat.dis-nn" or is_dis_nn_only:
            continue

        is_inbound = is_prim_cs and bool(cm_cats) and (not is_dis_nn_only)
        if not (is_prim_cm or is_inbound):
            continue

        ngrams = extract_doc_ngrams(f"{row.title or ''} {row.abstract or ''}", 1, 3)
        matched_ai_groups = sorted({ai_term_to_group[ng] for ng in ngrams if ng in ai_term_to_group})
        if not matched_ai_groups:
            continue

        matched_phys = {phys_term_to_canon[ng] for ng in ngrams if ng in phys_term_to_canon}

        cohorts: list[str] = []
        if is_prim_cm and (matched_phys & QUANTUM_CANONS):
            cohorts.append("quantum_whitespace")
        if is_inbound:
            cohorts.append("inbound_cs_ai")
        if is_prim_cm and (matched_phys & CONTROL_CANONS):
            cohorts.append("control_batteries")

        if not cohorts:
            continue

        aid = str(row.arxiv_id)
        for c in cohorts:
            cohort_counts[c] += 1

        targets_by_id[aid] = {
            "arxiv_id": aid,
            "created_ym": str(row.created_ym),
            "quarter": str(row.quarter),
            "primary_category": pcat,
            "categories": cats,
            "is_primary_condmat": is_prim_cm,
            "has_cs_crosslist": bool(row.has_cs_crosslist),
            "cohorts": cohorts,
            "ai_groups": matched_ai_groups,
            "matched_quantum_canons": sorted(matched_phys & QUANTUM_CANONS),
            "matched_control_canons": sorted(matched_phys & CONTROL_CANONS),
            "title": str(row.title or ""),
        }

    targets = sorted(targets_by_id.values(), key=lambda x: (x["created_ym"], x["arxiv_id"]), reverse=True)
    combo_counts = dict(Counter("+".join(t["cohorts"]) for t in targets).most_common())

    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "recent_quarters": sorted(RECENT_QUARTERS),
        "total_unique_targets": len(targets),
        "cohort_counts": dict(cohort_counts),
        "cohort_combo_counts": combo_counts,
        "papers": targets,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "papers"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
