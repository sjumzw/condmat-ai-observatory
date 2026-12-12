#!/usr/bin/env python3
"""Stage 5a: Politely fetch arXiv full text (HTML -> abstract fallback) for shortlisted papers."""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SHORTLIST_PATH = BASE_DIR / "out" / "stage5_shortlist.json"
FULLTEXT_DIR = BASE_DIR / "data" / "fulltext"
STATUS_PATH = BASE_DIR / "out" / "stage5a_fetch_status.json"

DEFAULT_UA = "condmat-trend-v01/0.1 (personal research; one request at a time)"
MIN_INTERVAL_SEC = 3.0
RETRY_WAITS = [15, 45, 90]

BUDGET_INTRO = 4500
BUDGET_METHODS = 7500
BUDGET_RESULTS = 7500


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


class PoliteRequester:
    def __init__(self, interval_sec: float = 4.0, user_agent: str = DEFAULT_UA, timeout_sec: int = 90) -> None:
        self.interval_sec = max(MIN_INTERVAL_SEC, float(interval_sec))
        self.user_agent = user_agent
        self.timeout_sec = timeout_sec
        self._last_ts = 0.0

    def _wait(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_ts
        if self._last_ts > 0 and elapsed < self.interval_sec:
            time.sleep(self.interval_sec - elapsed)
        self._last_ts = time.monotonic()

    def get(self, url: str) -> tuple[int, str, bytes]:
        for attempt in range(len(RETRY_WAITS) + 1):
            self._wait()
            req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    status = getattr(resp, "status", 200)
                    ctype = resp.headers.get("Content-Type", "")
                    return status, ctype, resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code in (404, 403, 410):
                    return exc.code, "", b""
                if exc.code in (429, 500, 502, 503, 504) and attempt < len(RETRY_WAITS):
                    wait_s = RETRY_WAITS[attempt]
                    log(f"HTTP {exc.code} on {url}; sleeping {wait_s}s before retry...")
                    time.sleep(wait_s)
                    continue
                return exc.code, "", b""
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt < len(RETRY_WAITS):
                    wait_s = RETRY_WAITS[attempt]
                    log(f"Network error ({exc}) on {url}; sleeping {wait_s}s before retry...")
                    time.sleep(wait_s)
                    continue
                return 0, "", b""
        return 0, "", b""


def clean_whitespace(text: str) -> str:
    text = html.unescape(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class ArxivHTMLSectionParser(HTMLParser):
    """Extract abstract and section-structured text from arXiv HTML (LaTeXML) pages."""

    SKIP_TAGS = {"script", "style", "nav", "header", "footer", "noscript", "svg", "annotation", "annotation-xml"}
    HEADING_TAGS = {"h1", "h2", "h3", "h4"}
    BLOCK_TAGS = {"p", "div", "li", "tr", "br", "section", "article"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.bib_depth = 0
        self.in_abstract = False
        self.abstract_depth = 0
        self.in_heading = False
        self.heading_buf: list[str] = []
        self.abstract_buf: list[str] = []
        self.sections: list[dict[str, str]] = [{"heading": "Preamble", "text": ""}]
        self._cur_buf: list[str] = []
        self.urls: set[str] = set()

    def _flush_section(self) -> None:
        text = clean_whitespace("".join(self._cur_buf))
        if text:
            if self.sections[-1]["text"]:
                self.sections[-1]["text"] += "\n" + text
            else:
                self.sections[-1]["text"] = text
        self._cur_buf = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").lower()
        href = attr_map.get("href") or ""
        if href.startswith(("http://", "https://")) and any(
            d in href.lower()
            for d in ("github.com", "gitlab.com", "zenodo.org", "huggingface.co", "figshare.com", "osf.io", "materialsproject.org")
        ) and not any(
            skip in href.lower() for skip in ("arxiv/html_feedback", "brucemiller/latexml")
        ):
            self.urls.add(href.strip())

        if self.skip_depth > 0:
            self.skip_depth += 1
            return
        if tag in self.SKIP_TAGS:
            self.skip_depth = 1
            return

        if self.bib_depth > 0:
            self.bib_depth += 1
            return
        if "ltx_bibliography" in cls or "ltx_biblist" in cls or (attr_map.get("id") or "").lower().startswith("bib"):
            self.bib_depth = 1
            return

        if "ltx_abstract" in cls and not self.in_abstract:
            self.in_abstract = True
            self.abstract_depth = 1
            return
        if self.in_abstract:
            self.abstract_depth += 1

        if tag in self.HEADING_TAGS and not self.in_abstract:
            self._flush_section()
            self.in_heading = True
            self.heading_buf = []
        elif tag in self.BLOCK_TAGS:
            if self.in_abstract:
                self.abstract_buf.append("\n")
            else:
                self._cur_buf.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.skip_depth > 0:
            self.skip_depth -= 1
            return
        if self.bib_depth > 0:
            self.bib_depth -= 1
            return
        if self.in_abstract:
            self.abstract_depth -= 1
            if self.abstract_depth <= 0:
                self.in_abstract = False
            return
        if self.in_heading and tag in self.HEADING_TAGS:
            heading = clean_whitespace("".join(self.heading_buf))
            self.in_heading = False
            self.heading_buf = []
            if heading:
                self.sections.append({"heading": heading, "text": ""})
        elif tag in self.BLOCK_TAGS:
            self._cur_buf.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skip_depth > 0 or self.bib_depth > 0:
            return
        if self.in_abstract:
            self.abstract_buf.append(data)
        elif self.in_heading:
            self.heading_buf.append(data)
        else:
            self._cur_buf.append(data)

    def finalize(self) -> tuple[str, list[dict[str, str]], list[str]]:
        self._flush_section()
        abstract = clean_whitespace("".join(self.abstract_buf))
        abstract = re.sub(r"^Abstract[:.\s]*", "", abstract, flags=re.IGNORECASE).strip()
        non_empty = [s for s in self.sections if s["text"].strip()]
        return abstract, non_empty, sorted(self.urls)


def build_three_blocks(title: str, abstract: str, sections: list[dict[str, str]], urls: list[str]) -> dict[str, str]:
    intro_parts: list[str] = [f"Title: {title}"]
    if abstract:
        intro_parts.append(f"Abstract:\n{abstract}")
    method_parts: list[str] = []
    result_parts: list[str] = []
    unclassified: list[str] = []

    intro_kw = re.compile(r"\b(intro|background|motivation|overview|related work)\b", re.IGNORECASE)
    method_kw = re.compile(
        r"\b(method|methodology|computational|model|architecture|dataset|data|training|experiment|experimental|setup|protocol|implementation|workflow|algorithm|framework|simulation|hardware|synthesis|characterization)\b",
        re.IGNORECASE,
    )
    result_kw = re.compile(
        r"\b(result|discussion|benchmark|evaluation|performance|limitation|challenge|outlook|conclusion|summary|code|availability|reproducibility|ablation|failure|error)\b",
        re.IGNORECASE,
    )

    for sec in sections:
        h = sec["heading"].strip()
        txt = sec["text"].strip()
        if not txt:
            continue
        chunk = f"## {h}\n{txt}"
        if intro_kw.search(h):
            intro_parts.append(chunk)
        elif result_kw.search(h):
            result_parts.append(chunk)
        elif method_kw.search(h):
            method_parts.append(chunk)
        else:
            unclassified.append(chunk)

    if not method_parts and unclassified:
        mid = max(1, len(unclassified) // 2)
        method_parts.extend(unclassified[:mid])
        result_parts.extend(unclassified[mid:])
    elif not result_parts and unclassified:
        result_parts.extend(unclassified)
    elif len(intro_parts) <= 2 and unclassified:
        intro_parts.append(unclassified[0])

    if urls:
        result_parts.insert(0, "## Extracted Code/Data URLs\n" + "\n".join(urls))

    return {
        "block_intro": "\n\n".join(intro_parts)[:BUDGET_INTRO],
        "block_methods": "\n\n".join(method_parts)[:BUDGET_METHODS],
        "block_results_limitations": "\n\n".join(result_parts)[:BUDGET_RESULTS],
    }


def fetch_one_paper(req: PoliteRequester, paper: dict) -> dict:
    aid = paper["arxiv_id"]
    title = paper["title"]

    html_url = f"https://arxiv.org/html/{aid}"
    status, ctype, raw = req.get(html_url)
    if status == 200 and raw and ("html" in ctype.lower() or b"<html" in raw[:512].lower()):
        decoded = raw.decode("utf-8", errors="ignore")
        parser = ArxivHTMLSectionParser()
        parser.feed(decoded)
        abstract, sections, urls = parser.finalize()
        total_chars = len(abstract) + sum(len(s["text"]) for s in sections)
        if total_chars >= 1500:
            blocks = build_three_blocks(title, abstract, sections, urls)
            return {
                "arxiv_id": aid,
                "title": title,
                "group": paper["group"],
                "subgroup": paper["subgroup"],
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

    return {
        "arxiv_id": aid,
        "title": title,
        "group": paper["group"],
        "subgroup": paper["subgroup"],
        "primary_category": paper["primary_category"],
        "source_type": "no_html",
        "source_url": f"https://arxiv.org/abs/{aid}",
        "status": f"no_html_http{status}",
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "total_extracted_chars": 0,
        "section_headings": [],
        "extracted_urls": [],
        "abstract": "",
        "block_intro": "",
        "block_methods": "",
        "block_results_limitations": "",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 5a: Fetch arXiv HTML full text politely.")
    ap.add_argument("--interval", type=float, default=4.0, help="Seconds between arXiv requests (min 3.0, default 4.0)")
    ap.add_argument("--max-papers", type=int, default=0, help="Limit number of new papers to fetch (0 = all)")
    ap.add_argument("--ids", type=str, default="", help="Comma-separated subset of arXiv IDs to fetch")
    ap.add_argument("--force", action="store_true", help="Re-fetch even if cached JSON exists")
    args = ap.parse_args()

    if not SHORTLIST_PATH.exists():
        raise SystemExit(f"Shortlist not found: {SHORTLIST_PATH.name}")

    shortlist = json.loads(SHORTLIST_PATH.read_text(encoding="utf-8"))["papers"]
    if args.ids.strip():
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        shortlist = [p for p in shortlist if p["arxiv_id"] in wanted]

    FULLTEXT_DIR.mkdir(parents=True, exist_ok=True)
    req = PoliteRequester(interval_sec=args.interval)

    fetched_now = 0
    summary = []
    for paper in shortlist:
        aid = paper["arxiv_id"]
        out_path = FULLTEXT_DIR / f"{aid}.json"
        if out_path.exists() and not args.force:
            cached = json.loads(out_path.read_text(encoding="utf-8"))
            summary.append({
                "arxiv_id": aid,
                "status": cached.get("status"),
                "source_type": cached.get("source_type"),
                "chars": cached.get("total_extracted_chars", 0),
                "cached": True,
            })
            continue

        if args.max_papers > 0 and fetched_now >= args.max_papers:
            log(f"Reached --max-papers {args.max_papers}; stopping cleanly.")
            break

        log(f"Fetching {aid} ({paper['group']}) ...")
        rec = fetch_one_paper(req, paper)
        out_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        fetched_now += 1
        log(
            f"  -> {aid}: status={rec['status']}, source={rec['source_type']}, "
            f"chars={rec['total_extracted_chars']}, urls={len(rec['extracted_urls'])}"
        )
        summary.append({
            "arxiv_id": aid,
            "status": rec["status"],
            "source_type": rec["source_type"],
            "chars": rec["total_extracted_chars"],
            "cached": False,
        })

    STATUS_PATH.write_text(
        json.dumps({"updated_at": datetime.now().isoformat(timespec="seconds"), "items": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    ok_cnt = sum(1 for x in summary if x["status"] == "ok")
    log(f"Done. Processed {len(summary)} papers (ok={ok_cnt}, fetched_now={fetched_now}). Status saved to {STATUS_PATH.name}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
