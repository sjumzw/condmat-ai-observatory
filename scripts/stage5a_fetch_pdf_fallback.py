#!/usr/bin/env python3
"""Stage 5a PDF fallback: Politely fetch arXiv PDFs and extract text via macOS PDFKit."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from stage5a_fetch_fulltext import (
    BUDGET_INTRO,
    BUDGET_METHODS,
    BUDGET_RESULTS,
    FULLTEXT_DIR,
    SHORTLIST_PATH,
    STATUS_PATH,
    PoliteRequester,
    build_three_blocks,
    clean_whitespace,
    log,
)

BASE_DIR = Path(__file__).resolve().parent
PDF_CACHE_DIR = BASE_DIR / "data" / "pdf_cache"
MIN_PDF_INTERVAL_SEC = 4.0

CODE_DATA_DOMAINS = (
    "github.com",
    "gitlab.com",
    "zenodo.org",
    "huggingface.co",
    "figshare.com",
    "osf.io",
    "materialsproject.org",
)
SKIP_URL_SUBSTRS = ("arxiv/html_feedback", "brucemiller/latexml")
URL_RE = re.compile(r"https?://[^\s<>\"'\)\]\},;]+", re.IGNORECASE)

SWIFT_EXTRACT_SCRIPT = r"""
import Foundation
import PDFKit

guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: extract_pdf <path>\n", stderr)
    exit(2)
}
let path = CommandLine.arguments[1]
let url = URL(fileURLWithPath: path)
guard let doc = PDFDocument(url: url) else {
    fputs("Failed to open PDF\n", stderr)
    exit(1)
}
var pages: [String] = []
var urls = Set<String>()
for i in 0..<doc.pageCount {
    guard let page = doc.page(at: i) else { continue }
    if let text = page.string {
        pages.append(text)
    }
    for ann in page.annotations {
        if let u = ann.url?.absoluteString, !u.isEmpty {
            urls.insert(u)
        }
    }
}
let payload: [String: Any] = [
    "page_count": doc.pageCount,
    "pages": pages,
    "annotation_urls": Array(urls).sorted()
]
let data = try JSONSerialization.data(withJSONObject: payload, options: [])
FileHandle.standardOutput.write(data)
"""

# Heading patterns common in arXiv cond-mat / APS / Nature / Science PDFs
NUMBERED_HEADING_RE = re.compile(
    r"^(?:(?:[IVX]+|\d+(?:\.\d+)*)\.?)\s+([A-Z][A-Za-z0-9 ,:/&\-\(\)]{2,80})$"
)
NAMED_HEADING_RE = re.compile(
    r"^(Abstract|Introduction|Background|Related Work|Overview|Motivation|"
    r"Methods?|Methodology|Computational (?:Methods?|Details?|Setup)|"
    r"Experimental (?:Methods?|Details?|Setup|Section)|"
    r"Model(?:s|ing)?|Architecture|Dataset(?:s)?|Data|Training|Workflow|Framework|Algorithm|"
    r"Results?(?:\s+and\s+Discussion)?|Discussion|Benchmarks?|Evaluation|Performance|"
    r"Limitations?(?:\s+and\s+Outlook)?|Challenges?|Outlook|Conclusions?(?:\s+and\s+Outlook)?|Summary|"
    r"Code(?:\s+and\s+Data)?\s+Availability|Data(?:\s+and\s+Code)?\s+Availability|"
    r"Availability|Reproducibility|Acknowledg(?:e)?ments?|References|Bibliography|"
    r"Appendix(?:\s+[A-Z0-9].*)?|Supplementary(?:\s+Information|\s+Materials?)?)\s*:?$",
    re.IGNORECASE,
)
BIB_HEADING_RE = re.compile(r"^(?:references|bibliography|acknowledg(?:e)?ments?)$", re.IGNORECASE)


def normalize_pdf_text(raw_text: str) -> str:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    for lig, rep in (
        ("\ufb00", "ff"),
        ("\ufb01", "fi"),
        ("\ufb02", "fl"),
        ("\ufb03", "ffi"),
        ("\ufb04", "ffl"),
        ("\u00a0", " "),
        ("\u200b", ""),
    ):
        text = text.replace(lig, rep)
    # Rejoin hyphenated line breaks (e.g. "inter-\natomic" -> "interatomic")
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_with_pdfkit(pdf_path: Path) -> tuple[int, str, list[str]]:
    proc = subprocess.run(
        ["swift", "-e", SWIFT_EXTRACT_SCRIPT, str(pdf_path)],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"PDFKit extraction failed (rc={proc.returncode}): {err[:300]}")
    payload = json.loads(proc.stdout)
    pages = payload.get("pages") or []
    ann_urls = payload.get("annotation_urls") or []
    page_count = int(payload.get("page_count") or len(pages))
    full_text = "\n\n".join(normalize_pdf_text(p) for p in pages if p and p.strip())
    return page_count, full_text, ann_urls


def collect_code_data_urls(full_text: str, annotation_urls: list[str]) -> list[str]:
    found: set[str] = set()
    candidates = list(annotation_urls) + URL_RE.findall(full_text)
    for raw_u in candidates:
        u = raw_u.strip().rstrip(".,;:)]}>")
        low = u.lower()
        if not low.startswith(("http://", "https://")):
            continue
        if any(skip in low for skip in SKIP_URL_SUBSTRS):
            continue
        if any(dom in low for dom in CODE_DATA_DOMAINS):
            found.add(u)
    return sorted(found)


def is_heading_line(line: str) -> str | None:
    s = line.strip()
    if not s or len(s) > 90 or s.endswith("."):
        return None
    if NAMED_HEADING_RE.match(s):
        return s.rstrip(":").strip()
    m = NUMBERED_HEADING_RE.match(s)
    if m:
        body = m.group(1).strip()
        # Reject lines that look like equations, figure captions, or author/date lines
        if re.match(r"^(Fig|Figure|Table|Eq|Equation|Ref|arXiv)\b", body, re.IGNORECASE):
            return None
        if len(body.split()) <= 10:
            return s
    return None


def parse_pdf_sections(full_text: str) -> tuple[str, list[dict[str, str]]]:
    lines = [ln.strip() for ln in full_text.split("\n")]
    raw_sections: list[dict[str, str]] = [{"heading": "Preamble", "text": ""}]
    cur_buf: list[str] = []

    def flush() -> None:
        nonlocal cur_buf
        txt = clean_whitespace("\n".join(cur_buf))
        if txt:
            if raw_sections[-1]["text"]:
                raw_sections[-1]["text"] += "\n" + txt
            else:
                raw_sections[-1]["text"] = txt
        cur_buf = []

    for ln in lines:
        if not ln:
            cur_buf.append("")
            continue
        # Skip standalone page numbers
        if re.fullmatch(r"\d{1,3}", ln):
            continue
        heading = is_heading_line(ln)
        if heading:
            flush()
            raw_sections.append({"heading": heading, "text": ""})
        else:
            cur_buf.append(ln)
    flush()

    abstract = ""
    kept_sections: list[dict[str, str]] = []
    for sec in raw_sections:
        h = sec["heading"].strip()
        txt = sec["text"].strip()
        if not txt:
            continue
        if h.lower() == "abstract" and not abstract:
            abstract = txt
            continue
        if BIB_HEADING_RE.match(h):
            continue
        kept_sections.append({"heading": h, "text": txt})

    # Try extracting inline "Abstract..." from Preamble if no dedicated Abstract heading was found
    if not abstract and kept_sections and kept_sections[0]["heading"] == "Preamble":
        pre = kept_sections[0]["text"]
        m = re.search(r"(?:^|\n)Abstract[:.\s]+(.{200,2500}?)(?:\n\n|\Z)", pre, re.IGNORECASE | re.DOTALL)
        if m:
            abstract = clean_whitespace(m.group(1))
        else:
            abstract = pre[:1600].strip()

    # Fallback: if no real section headings were detected (e.g. PRL Letter format),
    # split body proportionally into Intro / Methods / Results & Discussion so all 3 blocks are populated.
    non_preamble = [s for s in kept_sections if s["heading"] != "Preamble"]
    if not non_preamble and kept_sections:
        body = kept_sections[0]["text"]
        # Strip references tail if present in unsegmented text
        ref_m = re.search(r"\n(?:References|REFERENCES|Bibliography)\s*\n", body)
        if ref_m and ref_m.start() > len(body) * 0.4:
            body = body[: ref_m.start()].strip()
        n = len(body)
        if n >= 1500:
            c1 = int(n * 0.25)
            c2 = int(n * 0.65)
            kept_sections = [
                {"heading": "Introduction (auto-split)", "text": body[:c1].strip()},
                {"heading": "Methods & Body (auto-split)", "text": body[c1:c2].strip()},
                {"heading": "Results & Discussion (auto-split)", "text": body[c2:].strip()},
            ]

    return abstract, kept_sections


def build_blocks_preserving_urls(
    title: str, abstract: str, sections: list[dict[str, str]], urls: list[str]
) -> dict[str, str]:
    blocks = build_three_blocks(title, abstract, sections, urls)
    # Ensure extracted URLs are not clipped by the 7,500-char slice on block_results_limitations
    if urls:
        url_block = "## Extracted Code/Data URLs\n" + "\n".join(urls)
        res = blocks["block_results_limitations"]
        if urls[0] not in res:
            keep_len = max(0, BUDGET_RESULTS - len(url_block) - 2)
            blocks["block_results_limitations"] = (res[:keep_len].rstrip() + "\n\n" + url_block).strip()
    # Safety check: if methods or results ended up empty while sections exist, populate from remaining text
    all_text = "\n\n".join(f"## {s['heading']}\n{s['text']}" for s in sections)
    if not blocks["block_methods"] and all_text:
        start = min(len(all_text) // 4, max(0, len(all_text) - BUDGET_METHODS))
        blocks["block_methods"] = all_text[start : start + BUDGET_METHODS].strip()
    if not blocks["block_results_limitations"] and all_text:
        tail = all_text[-BUDGET_RESULTS:].strip()
        blocks["block_results_limitations"] = tail
    blocks["block_intro"] = blocks["block_intro"][:BUDGET_INTRO]
    blocks["block_methods"] = blocks["block_methods"][:BUDGET_METHODS]
    blocks["block_results_limitations"] = blocks["block_results_limitations"][:BUDGET_RESULTS]
    return blocks


def fetch_one_pdf(req: PoliteRequester, paper: dict, keep_pdf: bool = False) -> dict:
    aid = paper["arxiv_id"]
    title = paper["title"]
    pdf_url = f"https://arxiv.org/pdf/{aid}.pdf"

    status, ctype, raw = req.get(pdf_url)
    if status != 200 or not raw or b"%PDF" not in raw[:1024]:
        return {
            "arxiv_id": aid,
            "title": title,
            "group": paper["group"],
            "subgroup": paper["subgroup"],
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
        if not keep_pdf and pdf_path.exists():
            pdf_path.unlink()

    urls = collect_code_data_urls(full_text, ann_urls)
    abstract, sections = parse_pdf_sections(full_text)
    total_chars = len(full_text)
    if total_chars < 1000:
        return {
            "arxiv_id": aid,
            "title": title,
            "group": paper["group"],
            "subgroup": paper["subgroup"],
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

    blocks = build_blocks_preserving_urls(title, abstract, sections, urls)
    return {
        "arxiv_id": aid,
        "title": title,
        "group": paper["group"],
        "subgroup": paper["subgroup"],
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


def update_fetch_status(shortlist: list[dict]) -> None:
    items = []
    for paper in shortlist:
        aid = paper["arxiv_id"]
        p = FULLTEXT_DIR / f"{aid}.json"
        if not p.exists():
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        items.append({
            "arxiv_id": aid,
            "status": rec.get("status"),
            "source_type": rec.get("source_type"),
            "chars": rec.get("total_extracted_chars", 0),
            "cached": True,
        })
    STATUS_PATH.write_text(
        json.dumps(
            {"updated_at": datetime.now().isoformat(timespec="seconds"), "items": items},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 5a PDF fallback: Fetch arXiv PDFs politely and extract text.")
    ap.add_argument("--interval", type=float, default=4.5, help="Seconds between arXiv requests (min 4.0, default 4.5)")
    ap.add_argument("--ids", type=str, default="", help="Comma-separated arXiv IDs to fetch (default: non-ok papers)")
    ap.add_argument("--force", action="store_true", help="Re-fetch even if existing JSON already has status=ok")
    ap.add_argument("--keep-pdf", action="store_true", help="Keep downloaded PDFs in data/pdf_cache/")
    args = ap.parse_args()

    if not SHORTLIST_PATH.exists():
        raise SystemExit(f"Shortlist not found: {SHORTLIST_PATH.name}")

    shortlist = json.loads(SHORTLIST_PATH.read_text(encoding="utf-8"))["papers"]
    if args.ids.strip():
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        target_papers = [p for p in shortlist if p["arxiv_id"] in wanted]
    else:
        target_papers = []
        for p in shortlist:
            fp = FULLTEXT_DIR / f"{p['arxiv_id']}.json"
            if not fp.exists() or json.loads(fp.read_text(encoding="utf-8")).get("status") != "ok":
                target_papers.append(p)

    FULLTEXT_DIR.mkdir(parents=True, exist_ok=True)
    interval = max(MIN_PDF_INTERVAL_SEC, float(args.interval))
    req = PoliteRequester(interval_sec=interval, timeout_sec=120)

    ok_now = 0
    failed_now = 0
    for paper in target_papers:
        aid = paper["arxiv_id"]
        out_path = FULLTEXT_DIR / f"{aid}.json"
        if out_path.exists() and not args.force:
            cached = json.loads(out_path.read_text(encoding="utf-8"))
            if cached.get("status") == "ok":
                log(f"Skipping {aid}: already status=ok ({cached.get('source_type')}).")
                continue

        log(f"Fetching PDF {aid} ({paper['group']}) ...")
        rec = fetch_one_pdf(req, paper, keep_pdf=args.keep_pdf)
        out_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        if rec["status"] == "ok":
            ok_now += 1
        else:
            failed_now += 1
        log(
            f"  -> {aid}: status={rec['status']}, source={rec['source_type']}, "
            f"pages={rec.get('page_count', 0)}, chars={rec['total_extracted_chars']}, "
            f"blocks=({len(rec['block_intro'])},{len(rec['block_methods'])},{len(rec['block_results_limitations'])}), "
            f"urls={len(rec['extracted_urls'])}"
        )

    if not args.keep_pdf and PDF_CACHE_DIR.exists():
        try:
            PDF_CACHE_DIR.rmdir()
        except OSError:
            pass

    update_fetch_status(shortlist)
    log(f"Done PDF fallback: ok={ok_now}, failed={failed_now}.")
    return 0 if failed_now == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
