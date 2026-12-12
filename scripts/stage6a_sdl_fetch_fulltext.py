#!/usr/bin/env python3
"""Deep-Dive Track A3: Politely fetch arXiv HTML full text for all 82 wet-lab SDL papers."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
from stage5a_fetch_fulltext import PoliteRequester, fetch_one_paper, log  # noqa: E402

TRIAGE_PATH = BASE_DIR / "out" / "deepdive_a_sdl_triage.json"
FULLTEXT_DIR = BASE_DIR / "data" / "fulltext"
STATUS_PATH = BASE_DIR / "out" / "deepdive_a_sdl_fetch_status.json"

WETLAB_CLASSES = {"wetlab_autonomous_or_robotic_sdl", "wetlab_human_in_loop_bo"}


def main() -> int:
    ap = argparse.ArgumentParser(description="Deep-Dive Track A3: Fetch arXiv HTML for wet-lab SDL papers.")
    ap.add_argument("--interval", type=float, default=4.5, help="Seconds between arXiv requests (min 3.0, default 4.5)")
    ap.add_argument("--max-papers", type=int, default=0, help="Limit new fetches this run (0 = all)")
    ap.add_argument("--recent-only", action="store_true", help="Only fetch 2025-Q1+ papers")
    args = ap.parse_args()

    triage = json.loads(TRIAGE_PATH.read_text(encoding="utf-8"))
    targets = [p for p in triage["papers"] if p.get("sdl_class") in WETLAB_CLASSES]
    if args.recent_only:
        targets = [p for p in targets if p.get("quarter", "") >= "2025-Q1"]

    FULLTEXT_DIR.mkdir(parents=True, exist_ok=True)
    req = PoliteRequester(interval_sec=args.interval)

    fetched_now = 0
    summary = []
    for p in targets:
        aid = p["arxiv_id"]
        out_path = FULLTEXT_DIR / f"{aid}.json"
        if out_path.exists():
            cached = json.loads(out_path.read_text(encoding="utf-8"))
            summary.append({
                "arxiv_id": aid,
                "quarter": p["quarter"],
                "sdl_class": p["sdl_class"],
                "status": cached.get("status"),
                "source_type": cached.get("source_type"),
                "chars": cached.get("total_extracted_chars", 0),
                "cached": True,
            })
            continue

        if args.max_papers > 0 and fetched_now >= args.max_papers:
            log(f"Reached --max-papers {args.max_papers}; stopping cleanly.")
            break

        paper_meta = {
            "arxiv_id": aid,
            "title": p["title"],
            "group": "deepdive_a_sdl",
            "subgroup": p["quarter"],
            "primary_category": p["primary_category"],
        }
        log(f"Fetching {aid} ({p['quarter']}, {p['sdl_class']}) ...")
        rec = fetch_one_paper(req, paper_meta)
        out_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        fetched_now += 1
        log(
            f"  -> {aid}: status={rec['status']}, source={rec['source_type']}, "
            f"chars={rec['total_extracted_chars']}, urls={len(rec['extracted_urls'])}"
        )
        summary.append({
            "arxiv_id": aid,
            "quarter": p["quarter"],
            "sdl_class": p["sdl_class"],
            "status": rec["status"],
            "source_type": rec["source_type"],
            "chars": rec["total_extracted_chars"],
            "cached": False,
        })

    ok_cnt = sum(1 for x in summary if x["status"] == "ok")
    no_html = [x["arxiv_id"] for x in summary if x["status"] != "ok"]
    STATUS_PATH.write_text(
        json.dumps(
            {
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "total_targets": len(targets),
                "processed": len(summary),
                "ok_count": ok_cnt,
                "no_html_count": len(no_html),
                "no_html_ids": no_html,
                "items": summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"Done. Processed {len(summary)}/{len(targets)} wet-lab SDL papers (ok={ok_cnt}, no_html={len(no_html)}, fetched_now={fetched_now}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
