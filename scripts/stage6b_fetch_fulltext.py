#!/usr/bin/env python3
"""Deep-Dive Track B Step 2: Politely fetch HTML (with macOS PDFKit fallback) for Track B targets."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from stage5a_fetch_fulltext import (  # noqa: E402
    ArxivHTMLSectionParser,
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

TARGETS_PATH = BASE_DIR / "out" / "deepdive_b_targets.json"
STATUS_PATH = BASE_DIR / "out" / "deepdive_b_fetch_status.json"
BENCH_META_PATH = BASE_DIR / "out" / "deepdive_b_benchmark_meta.json"
MIN_INTERVAL_SEC = 4.5


def free_ssd_gib() -> float:
    return round(shutil.disk_usage(BASE_DIR).free / (1024**3), 2)


def build_blocks_urls_first(
    title: str, abstract: str, sections: list[dict[str, str]], urls: list[str]
) -> dict[str, str]:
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


def fetch_html_or_pdf(req: PoliteRequester, paper: dict) -> dict:
    aid = paper["arxiv_id"]
    title = paper["title"]
    group = "+".join(paper.get("cohorts") or ["deepdive_b"])

    # 1. Try arXiv HTML first
    html_url = f"https://arxiv.org/html/{aid}"
    status, ctype, raw = req.get(html_url)
    if status == 200 and raw and ("html" in ctype.lower() or b"<html" in raw[:512].lower()):
        decoded = raw.decode("utf-8", errors="ignore")
        parser = ArxivHTMLSectionParser()
        parser.feed(decoded)
        abstract, sections, urls = parser.finalize()
        total_chars = len(abstract) + sum(len(s["text"]) for s in sections)
        if total_chars >= 1500:
            blocks = build_blocks_urls_first(title, abstract, sections, urls)
            return {
                "arxiv_id": aid,
                "title": title,
                "group": group,
                "subgroup": paper["quarter"],
                "primary_category": paper["primary_category"],
                "source_type": "arxiv_html",
                "source_url": html_url,
                "status": "ok",
                "fetched_at": datetime.now().isoformat(timespec="seconds"),
                "total_extracted_chars": total_chars,
                "section_headings": [s["heading"] for s in sections][:40],
                "extracted_urls": urls,
                "abstract": abstract,
                **blocks,
            }

    # 2. Fallback to arXiv PDF + macOS PDFKit (polite interval enforced by shared req)
    pdf_url = f"https://arxiv.org/pdf/{aid}.pdf"
    p_status, _pctype, p_raw = req.get(pdf_url)
    if p_status != 200 or not p_raw or b"%PDF" not in p_raw[:1024]:
        return {
            "arxiv_id": aid,
            "title": title,
            "group": group,
            "subgroup": paper["quarter"],
            "primary_category": paper["primary_category"],
            "source_type": "no_pdf",
            "source_url": pdf_url,
            "status": f"fetch_failed_html{status}_pdf{p_status}",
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
    pdf_path.write_bytes(p_raw)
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
            "group": group,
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
        "group": group,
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


def write_status(targets: list[dict]) -> tuple[int, int, int, int]:
    items = []
    ok_cnt = html_cnt = pdf_cnt = fail_cnt = 0
    for p in targets:
        aid = p["arxiv_id"]
        fp = FULLTEXT_DIR / f"{aid}.json"
        if not fp.exists():
            continue
        rec = json.loads(fp.read_text(encoding="utf-8"))
        st = rec.get("status", "missing")
        src = rec.get("source_type", "missing")
        if st == "ok":
            ok_cnt += 1
            if src == "arxiv_html":
                html_cnt += 1
            elif src == "arxiv_pdf":
                pdf_cnt += 1
        else:
            fail_cnt += 1
        items.append({
            "arxiv_id": aid,
            "quarter": p["quarter"],
            "cohorts": p["cohorts"],
            "status": st,
            "source_type": src,
            "chars": rec.get("total_extracted_chars", 0),
        })
    STATUS_PATH.write_text(
        json.dumps(
            {
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "total_targets": len(targets),
                "processed": len(items),
                "ok_count": ok_cnt,
                "html_count": html_cnt,
                "pdf_count": pdf_cnt,
                "failed_count": fail_cnt,
                "failed_ids": [x["arxiv_id"] for x in items if x["status"] != "ok"],
                "items": items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return ok_cnt, html_cnt, pdf_cnt, fail_cnt


def main() -> int:
    ap = argparse.ArgumentParser(description="Deep-Dive Track B Step 2: Fetch HTML+PDF full text.")
    ap.add_argument("--interval", type=float, default=4.5, help="Seconds between arXiv requests (min 4.5)")
    ap.add_argument("--max-papers", type=int, default=0, help="Limit new fetches this run (0 = all)")
    args = ap.parse_args()

    targets = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))["papers"]
    FULLTEXT_DIR.mkdir(parents=True, exist_ok=True)
    interval = max(MIN_INTERVAL_SEC, float(args.interval))
    req = PoliteRequester(interval_sec=interval, timeout_sec=120)

    bench = json.loads(BENCH_META_PATH.read_text(encoding="utf-8")) if BENCH_META_PATH.exists() else {}
    t0 = time.monotonic()
    bench.setdefault("pipeline_started_at", datetime.now().isoformat(timespec="seconds"))
    bench.setdefault("free_ssd_gib_before", free_ssd_gib())
    bench["fetch_started_at"] = datetime.now().isoformat(timespec="seconds")
    BENCH_META_PATH.write_text(json.dumps(bench, ensure_ascii=False, indent=2), encoding="utf-8")

    fetched_now = 0
    reused = 0
    for idx, p in enumerate(targets, start=1):
        aid = p["arxiv_id"]
        out_path = FULLTEXT_DIR / f"{aid}.json"
        if out_path.exists():
            cached = json.loads(out_path.read_text(encoding="utf-8"))
            if cached.get("status") == "ok":
                reused += 1
                continue

        if args.max_papers > 0 and fetched_now >= args.max_papers:
            log(f"Reached --max-papers {args.max_papers}; pausing cleanly.")
            break

        log(f"[{idx}/{len(targets)}] Fetching {aid} ({','.join(p['cohorts'])}) ...")
        try:
            rec = fetch_html_or_pdf(req, p)
        except Exception as exc:
            log(f"  -> {aid}: ERROR {exc}")
            rec = {
                "arxiv_id": aid,
                "title": p["title"],
                "group": "+".join(p["cohorts"]),
                "subgroup": p["quarter"],
                "primary_category": p["primary_category"],
                "source_type": "error",
                "source_url": f"https://arxiv.org/abs/{aid}",
                "status": f"exception:{type(exc).__name__}",
                "fetched_at": datetime.now().isoformat(timespec="seconds"),
                "total_extracted_chars": 0,
                "section_headings": [],
                "extracted_urls": [],
                "abstract": "",
                "block_intro": "",
                "block_methods": "",
                "block_results_limitations": "",
            }
        out_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        fetched_now += 1
        log(
            f"  -> {aid}: status={rec['status']}, source={rec['source_type']}, "
            f"chars={rec['total_extracted_chars']}, urls={len(rec['extracted_urls'])}"
        )
        if fetched_now % 25 == 0:
            ok_c, h_c, p_c, f_c = write_status(targets)
            log(f"Checkpoint status: ok={ok_c}/{len(targets)} (html={h_c}, pdf={p_c}, failed={f_c}, reused={reused})")

    if PDF_CACHE_DIR.exists():
        try:
            PDF_CACHE_DIR.rmdir()
        except OSError:
            pass

    ok_c, h_c, p_c, f_c = write_status(targets)
    elapsed = round(time.monotonic() - t0, 1)
    bench["fetch_ended_at"] = datetime.now().isoformat(timespec="seconds")
    bench["fetch_duration_sec"] = elapsed
    bench["fetch_reused_cached"] = reused
    bench["fetch_newly_fetched"] = fetched_now
    bench["fetch_ok_count"] = ok_c
    bench["fetch_html_count"] = h_c
    bench["fetch_pdf_count"] = p_c
    bench["fetch_failed_count"] = f_c
    bench["free_ssd_gib_after_fetch"] = free_ssd_gib()
    BENCH_META_PATH.write_text(json.dumps(bench, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Done Step 2: ok={ok_c}/{len(targets)} (html={h_c}, pdf={p_c}, failed={f_c}, reused={reused}) in {elapsed}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
