#!/usr/bin/env python3
"""Deep-Dive Track A3 PDF fallback: Fetch arXiv PDFs for no_html_ids in deepdive_a_sdl_fetch_status.json."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from stage5a_fetch_fulltext import (  # noqa: E402
    BUDGET_INTRO,
    BUDGET_METHODS,
    BUDGET_RESULTS,
    FULLTEXT_DIR,
    PoliteRequester,
    build_three_blocks,
    log,
)
from stage5a_fetch_pdf_fallback import (  # noqa: E402
    PDF_CACHE_DIR,
    collect_code_data_urls,
    extract_pdf_with_pdfkit,
    parse_pdf_sections,
)

TRIAGE_PATH = BASE_DIR / "out" / "deepdive_a_sdl_triage.json"
STATUS_PATH = BASE_DIR / "out" / "deepdive_a_sdl_fetch_status.json"
WETLAB_CLASSES = {"wetlab_autonomous_or_robotic_sdl", "wetlab_human_in_loop_bo"}
MIN_INTERVAL_SEC = 4.5


def build_blocks_urls_first(
    title: str, abstract: str, sections: list[dict[str, str]], urls: list[str]
) -> dict[str, str]:
    # Build base blocks without trailing URLs, then prepend URLs at the HEAD of block_results_limitations
    blocks = build_three_blocks(title, abstract, sections, [])
    all_text = "\n\n".join(f"## {s['heading']}\n{s['text']}" for s in sections)
    if not blocks["block_methods"] and all_text:
        start = min(len(all_text) // 4, max(0, len(all_text) - BUDGET_METHODS))
        blocks["block_methods"] = all_text[start : start + BUDGET_METHODS].strip()
    if not blocks["block_results_limitations"] and all_text:
        blocks["block_results_limitations"] = all_text[-BUDGET_RESULTS:].strip()

    res = blocks["block_results_limitations"]
    if urls:
        url_header = "## Extracted Code/Data URLs\n" + "\n".join(urls)
        res = (url_header + "\n\n" + res).strip()

    return {
        "block_intro": blocks["block_intro"][:BUDGET_INTRO],
        "block_methods": blocks["block_methods"][:BUDGET_METHODS],
        "block_results_limitations": res[:BUDGET_RESULTS],
    }


def fetch_one_sdl_pdf(req: PoliteRequester, paper: dict) -> dict:
    aid = paper["arxiv_id"]
    title = paper["title"]
    pdf_url = f"https://arxiv.org/pdf/{aid}.pdf"

    status, _ctype, raw = req.get(pdf_url)
    if status != 200 or not raw or b"%PDF" not in raw[:1024]:
        return {
            "arxiv_id": aid,
            "title": title,
            "group": "deepdive_a_sdl",
            "subgroup": paper["quarter"],
            "primary_category": paper["primary_category"],
            "source_type": "no_pdf",
            "source_url": pdf_url,
            "status": f"pdf_fetch_failed_http{status}",
            "fetched_at": datetime.now().isoformat(timespec="seconds"),
            "total_extracted_chars": 0,
            "section_headings": [],
            "extracted_urls": [],
            "abstract": "",
            "block_intro": "",
            "block_methods": "",
            "block_results_limitations": "",
        }

    PDF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = PDF_CACHE_DIR / f"{aid}.pdf"
    pdf_path.write_bytes(raw)
    try:
        page_count, full_text, ann_urls = extract_pdf_with_pdfkit(pdf_path)
    finally:
        if pdf_path.exists():
            pdf_path.unlink()

    urls = collect_code_data_urls(full_text, ann_urls)
    abstract, sections = parse_pdf_sections(full_text)
    total_chars = len(full_text)
    if total_chars < 500:
        return {
            "arxiv_id": aid,
            "title": title,
            "group": "deepdive_a_sdl",
            "subgroup": paper["quarter"],
            "primary_category": paper["primary_category"],
            "source_type": "arxiv_pdf",
            "source_url": pdf_url,
            "status": "pdf_text_too_short",
            "fetched_at": datetime.now().isoformat(timespec="seconds"),
            "total_extracted_chars": total_chars,
            "page_count": page_count,
            "section_headings": [s["heading"] for s in sections][:40],
            "extracted_urls": urls,
            "abstract": abstract,
            "block_intro": "",
            "block_methods": "",
            "block_results_limitations": "",
        }

    blocks = build_blocks_urls_first(title, abstract, sections, urls)
    return {
        "arxiv_id": aid,
        "title": title,
        "group": "deepdive_a_sdl",
        "subgroup": paper["quarter"],
        "primary_category": paper["primary_category"],
        "source_type": "arxiv_pdf",
        "source_url": pdf_url,
        "status": "ok",
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "total_extracted_chars": total_chars,
        "page_count": page_count,
        "section_headings": [s["heading"] for s in sections][:40],
        "extracted_urls": urls,
        "abstract": abstract,
        **blocks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Deep-Dive Track A3 PDF fallback for wet-lab SDL papers.")
    ap.add_argument("--interval", type=float, default=4.5, help="Seconds between arXiv requests (min 4.5)")
    ap.add_argument("--ids", type=str, default="", help="Optional comma-separated subset of arXiv IDs")
    args = ap.parse_args()

    triage = json.loads(TRIAGE_PATH.read_text(encoding="utf-8"))
    wetlab_papers = [p for p in triage["papers"] if p.get("sdl_class") in WETLAB_CLASSES]
    by_id = {p["arxiv_id"]: p for p in wetlab_papers}

    if args.ids.strip():
        target_ids = [x.strip() for x in args.ids.split(",") if x.strip() and x.strip() in by_id]
    else:
        st = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        target_ids = [aid for aid in st.get("no_html_ids", []) if aid in by_id]

    log(f"PDF fallback targets: {len(target_ids)} papers (interval={max(MIN_INTERVAL_SEC, args.interval):.1f}s)")
    req = PoliteRequester(interval_sec=max(MIN_INTERVAL_SEC, float(args.interval)), timeout_sec=120)

    ok_now = 0
    fail_now = 0
    for idx, aid in enumerate(target_ids, start=1):
        out_path = FULLTEXT_DIR / f"{aid}.json"
        if out_path.exists():
            cached = json.loads(out_path.read_text(encoding="utf-8"))
            if cached.get("status") == "ok":
                log(f"[{idx}/{len(target_ids)}] Skipping {aid}: already status=ok.")
                continue

        paper = by_id[aid]
        log(f"[{idx}/{len(target_ids)}] Fetching PDF {aid} ({paper['quarter']}) ...")
        try:
            rec = fetch_one_sdl_pdf(req, paper)
        except Exception as exc:
            log(f"  -> {aid}: ERROR {exc}")
            fail_now += 1
            continue

        out_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        if rec["status"] == "ok":
            ok_now += 1
        else:
            fail_now += 1
        log(
            f"  -> {aid}: status={rec['status']}, pages={rec.get('page_count', 0)}, "
            f"chars={rec['total_extracted_chars']}, urls={len(rec['extracted_urls'])}"
        )

    if PDF_CACHE_DIR.exists():
        try:
            PDF_CACHE_DIR.rmdir()
        except OSError:
            pass

    # Refresh deepdive_a_sdl_fetch_status.json across all 82 wet-lab targets
    summary = []
    for p in wetlab_papers:
        aid = p["arxiv_id"]
        fp = FULLTEXT_DIR / f"{aid}.json"
        cached = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else {}
        summary.append({
            "arxiv_id": aid,
            "quarter": p["quarter"],
            "sdl_class": p["sdl_class"],
            "status": cached.get("status", "missing"),
            "source_type": cached.get("source_type", "missing"),
            "chars": cached.get("total_extracted_chars", 0),
        })
    ok_all = sum(1 for x in summary if x["status"] == "ok")
    still_missing = [x["arxiv_id"] for x in summary if x["status"] != "ok"]
    STATUS_PATH.write_text(
        json.dumps(
            {
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "total_targets": len(wetlab_papers),
                "processed": len(summary),
                "ok_count": ok_all,
                "no_html_count": len(still_missing),
                "no_html_ids": still_missing,
                "items": summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"PDF fallback complete: ok_now={ok_now}, fail_now={fail_now}, total_ok={ok_all}/{len(wetlab_papers)}.")
    return 0 if fail_now == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
