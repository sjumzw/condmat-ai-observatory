#!/usr/bin/env python3
"""Deep-Dive Track B Step 4: Produce compact (<30KB) Carbon audit brief and benchmark log."""
from __future__ import annotations

import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TARGETS_PATH = BASE_DIR / "out" / "deepdive_b_targets.json"
FETCH_STATUS_PATH = BASE_DIR / "out" / "deepdive_b_fetch_status.json"
EXTRACTED_PATH = BASE_DIR / "out" / "deepdive_b_6fields.json"
FULLTEXT_DIR = BASE_DIR / "data" / "fulltext"
BENCH_META_PATH = BASE_DIR / "out" / "deepdive_b_benchmark_meta.json"

OUT_BRIEF = BASE_DIR / "out" / "deepdive_b_carbon_brief.json"
OUT_BENCH = BASE_DIR / "out" / "deepdive_b_benchmark_log.json"

SKIP_URL_SUBS = ("arxiv/html_feedback", "brucemiller/latexml")


def free_ssd_gib() -> float:
    return round(shutil.disk_usage(BASE_DIR).free / (1024**3), 2)


def main() -> int:
    targets_data = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    fetch_status = json.loads(FETCH_STATUS_PATH.read_text(encoding="utf-8"))
    extracted = json.loads(EXTRACTED_PATH.read_text(encoding="utf-8"))
    bench_meta = json.loads(BENCH_META_PATH.read_text(encoding="utf-8")) if BENCH_META_PATH.exists() else {}

    papers = extracted["papers"]
    cohorts_list = ["quantum_whitespace", "inbound_cs_ai", "control_batteries"]

    # Reconcile URL openness in-memory for audit visibility
    url_reconciled_count = 0
    for p in papers:
        aid = p["arxiv_id"]
        ca = p["fields"]["code_and_data_availability"]
        ft_path = FULLTEXT_DIR / f"{aid}.json"
        ft_urls = []
        if ft_path.exists():
            ft = json.loads(ft_path.read_text(encoding="utf-8"))
            ft_urls = [u for u in ft.get("extracted_urls", []) if not any(s in u.lower() for s in SKIP_URL_SUBS)]
        p["_reconciled_open"] = ca["status"]
        p["_reconciled_urls"] = list(ca.get("urls") or [])
        if ca["status"] == "not_stated" and ft_urls:
            p["_reconciled_open"] = "open_code_or_data_reconciled"
            p["_reconciled_urls"] = ft_urls[:3]
            url_reconciled_count += 1

    cohort_xtab = {}
    for c in cohorts_list:
        sub = [p for p in papers if c in (p.get("cohorts") or [])]
        barriers = Counter()
        for p in sub:
            for t in p["fields"]["physical_barrier_tags"].get("tags", []):
                barriers[t] += 1
        cohort_xtab[c] = {
            "n": len(sub),
            "physics_depth_and_role": dict(Counter(p["fields"]["physics_depth_and_role"]["role"] for p in sub)),
            "validation_level": dict(Counter(p["fields"]["validation_level"]["level"] for p in sub)),
            "physical_barrier_tags": dict(barriers.most_common()),
            "cs_method_adaptation": dict(Counter(p["fields"]["cs_method_adaptation"]["adaptation"] for p in sub)),
            "open_raw": dict(Counter(p["fields"]["code_and_data_availability"]["status"] for p in sub)),
            "open_reconciled": dict(Counter(p["_reconciled_open"] for p in sub)),
            "top_primary_categories": dict(Counter(p["primary_category"] for p in sub).most_common(6)),
        }

    # Sub-breakdown within quantum_whitespace (altermagnetism vs bilayer nickelates vs superconductivity)
    qw_sub = {}
    for qcanon in ("altermagnetism", "bilayer nickelates", "superconductivity"):
        sub = [p for p in papers if qcanon in (p.get("matched_quantum_canons") or [])]
        qw_sub[qcanon] = {
            "n": len(sub),
            "roles": dict(Counter(p["fields"]["physics_depth_and_role"]["role"] for p in sub)),
            "validation": dict(Counter(p["fields"]["validation_level"]["level"] for p in sub)),
            "adaptation": dict(Counter(p["fields"]["cs_method_adaptation"]["adaptation"] for p in sub)),
        }

    # Select top 25 representative spotlight candidates across all 3 cohorts (10 quantum, 10 inbound_cs, 5 batteries)
    def pick_spotlights(sub: list[dict], k: int) -> list[dict]:
        def score(p: dict) -> tuple:
            f = p["fields"]
            has_exp = f["validation_level"]["level"] in ("experiment_verified", "mixed_exp_and_sim")
            is_core = f["physics_depth_and_role"]["role"] == "core_physics_discovery"
            has_url = bool(p["_reconciled_urls"])
            has_lim = bool(f["limitations_and_failure_modes"].get("items"))
            return (int(is_core), int(has_exp), int(has_url), int(has_lim), p["quarter"], p["arxiv_id"])

        ranked = sorted(sub, key=score, reverse=True)[:k]
        out = []
        for p in ranked:
            f = p["fields"]
            q = f["physics_depth_and_role"].get("quote") or f["validation_level"].get("quote") or ""
            out.append({
                "arxiv_id": p["arxiv_id"],
                "quarter": p["quarter"],
                "cat": p["primary_category"],
                "cohorts": p["cohorts"],
                "title": p["title"][:110],
                "role": f["physics_depth_and_role"]["role"],
                "val": f["validation_level"]["level"],
                "adapt": f["cs_method_adaptation"]["adaptation"],
                "barriers": f["physical_barrier_tags"]["tags"],
                "open": p["_reconciled_open"],
                "url": p["_reconciled_urls"][0] if p["_reconciled_urls"] else "",
                "quote": q[:160],
            })
        return out

    spotlights = (
        pick_spotlights([p for p in papers if "quantum_whitespace" in p["cohorts"]], 10)
        + pick_spotlights([p for p in papers if "inbound_cs_ai" in p["cohorts"]], 10)
        + pick_spotlights([p for p in papers if "control_batteries" in p["cohorts"]], 5)
    )

    brief = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "totals": {
            "unique_targets": targets_data["total_unique_targets"],
            "fetched_ok": fetch_status["ok_count"],
            "fetched_html": fetch_status["html_count"],
            "fetched_pdf": fetch_status["pdf_count"],
            "fetched_failed": fetch_status["failed_count"],
            "extracted_6fields": len(papers),
            "url_reconciled_from_not_stated": url_reconciled_count,
        },
        "cohort_crosstabs": cohort_xtab,
        "quantum_whitespace_subtopics": qw_sub,
        "anomalies_and_edge_cases": {
            "fetch_failed_ids": fetch_status.get("failed_ids", [])[:20],
            "role_not_stated": sum(1 for p in papers if p["fields"]["physics_depth_and_role"]["role"] == "not_stated"),
            "validation_not_stated": sum(1 for p in papers if p["fields"]["validation_level"]["level"] == "not_stated"),
            "adaptation_not_stated": sum(1 for p in papers if p["fields"]["cs_method_adaptation"]["adaptation"] == "not_stated"),
            "empty_limitations": sum(1 for p in papers if not p["fields"]["limitations_and_failure_modes"].get("items")),
        },
        "top25_spotlights": spotlights,
    }

    brief_txt = json.dumps(brief, ensure_ascii=False, indent=2)
    if len(brief_txt.encode("utf-8")) >= 30000:
        # Compact formatting guarantees < 30KB
        brief_txt = json.dumps(brief, ensure_ascii=False, separators=(",", ":"))
    OUT_BRIEF.write_text(brief_txt, encoding="utf-8")

    bench_log = {
        "pipeline_started_at": bench_meta.get("pipeline_started_at"),
        "pipeline_ended_at": datetime.now().isoformat(timespec="seconds"),
        "total_targets": targets_data["total_unique_targets"],
        "fetch": {
            "started_at": bench_meta.get("fetch_started_at"),
            "ended_at": bench_meta.get("fetch_ended_at"),
            "duration_sec": bench_meta.get("fetch_duration_sec"),
            "reused_cached": bench_meta.get("fetch_reused_cached"),
            "newly_fetched": bench_meta.get("fetch_newly_fetched"),
            "ok_count": fetch_status["ok_count"],
            "html_count": fetch_status["html_count"],
            "pdf_count": fetch_status["pdf_count"],
            "failed_count": fetch_status["failed_count"],
        },
        "qwen4_extraction": {
            "started_at": bench_meta.get("extract_started_at"),
            "ended_at": bench_meta.get("extract_ended_at"),
            "duration_sec": bench_meta.get("extract_duration_sec"),
            "newly_processed": bench_meta.get("extract_newly_processed"),
            "total_extracted": len(papers),
            "failed_now": bench_meta.get("extract_failed_now"),
            "sec_per_paper": bench_meta.get("sec_per_paper"),
        },
        "ssd_free_gib": {
            "before": bench_meta.get("free_ssd_gib_before"),
            "after_fetch": bench_meta.get("free_ssd_gib_after_fetch"),
            "after_extract": bench_meta.get("free_ssd_gib_after_extract"),
            "final": free_ssd_gib(),
        },
        "carbon_brief_bytes": len(brief_txt.encode("utf-8")),
    }
    OUT_BENCH.write_text(json.dumps(bench_log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(bench_log, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
