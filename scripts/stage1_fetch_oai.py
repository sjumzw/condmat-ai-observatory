#!/usr/bin/env python3
"""Stage 1: Fetch physics:cond-mat metadata via arXiv OAI-PMH and build Parquet."""
from __future__ import annotations

import argparse
import email.utils
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
NEW_ARXIV_ID_RE = re.compile(r"^(\d{2})(\d{2})\.\d{4,5}(?:v\d+)?$")
VERSION_SUFFIX_RE = re.compile(r"v\d+$")


def load_config() -> dict:
    return json.loads((BASE_DIR / "config.json").read_text(encoding="utf-8"))


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def clean_ws(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _local(el: ET.Element) -> str:
    return el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""


def _child(el: ET.Element | None, name: str) -> ET.Element | None:
    if el is None:
        return None
    for c in el:
        if _local(c) == name:
            return c
    return None


def _children(el: ET.Element | None, name: str) -> list[ET.Element]:
    if el is None:
        return []
    return [c for c in el if _local(c) == name]


def _text(el: ET.Element | None, name: str) -> str:
    c = _child(el, name)
    return clean_ws("".join(c.itertext())) if c is not None else ""


def derive_created_ym(arxiv_id: str, created_str: str) -> str:
    m = NEW_ARXIV_ID_RE.match(arxiv_id.strip())
    if m:
        yy, mm = int(m.group(1)), int(m.group(2))
        if 1 <= mm <= 12:
            year = 2000 + yy if yy < 90 else 1900 + yy
            return f"{year:04d}-{mm:02d}"
    if re.match(r"^\d{4}-\d{2}", created_str or ""):
        return created_str[:7]
    return ""


def ym_to_quarter(ym: str) -> str:
    if not re.match(r"^\d{4}-\d{2}$", ym):
        return ""
    year = ym[:4]
    month = int(ym[5:7])
    q = (month - 1) // 3 + 1
    return f"{year}-Q{q}"


def parse_oai_page(xml_bytes: bytes) -> tuple[list[dict], str | None]:
    root = ET.fromstring(xml_bytes)
    err = _child(root, "error")
    if err is not None:
        code = err.get("code", "")
        if code == "noRecordsMatch":
            return [], None
        raise RuntimeError(f"OAI-PMH error ({code}): {clean_ws(err.text)}")

    lr = _child(root, "ListRecords")
    if lr is None:
        raise RuntimeError("OAI-PMH response missing ListRecords element")

    records: list[dict] = []
    for rec in _children(lr, "record"):
        header = _child(rec, "header")
        if header is None or header.get("status") == "deleted":
            continue
        meta = _child(rec, "metadata")
        arxiv_el = _child(meta, "arXiv")
        if arxiv_el is None:
            arxiv_el = _child(meta, "arXivRaw")
        if arxiv_el is None:
            continue

        raw_id = _text(arxiv_el, "id")
        if not raw_id:
            continue
        arxiv_id = VERSION_SUFFIX_RE.sub("", raw_id)
        created_raw = _text(arxiv_el, "created")
        created_ym = derive_created_ym(arxiv_id, created_raw)
        cats = _text(arxiv_el, "categories").split()
        primary_cat = cats[0] if cats else ""

        records.append({
            "arxiv_id": arxiv_id,
            "created_ym": created_ym,
            "quarter": ym_to_quarter(created_ym),
            "primary_category": primary_cat,
            "categories": cats,
            "is_primary_condmat": primary_cat == "cond-mat" or primary_cat.startswith("cond-mat."),
            "has_cs_crosslist": any(c.startswith("cs.") for c in cats),
            "title": _text(arxiv_el, "title"),
            "abstract": _text(arxiv_el, "abstract"),
            "datestamp": _text(header, "datestamp"),
        })

    tok_el = _child(lr, "resumptionToken")
    token = clean_ws(tok_el.text) if tok_el is not None and tok_el.text else None
    return records, token


class PoliteFetcher:
    def __init__(self, interval_sec: float, timeout_sec: int, retry_waits: list[float], user_agent: str):
        self.interval_sec = interval_sec
        self.timeout_sec = timeout_sec
        self.retry_waits = retry_waits
        self.user_agent = user_agent
        self.last_ts = 0.0

    def get(self, url: str) -> bytes:
        busy_tries = 0
        net_tries = 0
        while True:
            wait = self.interval_sec - (time.time() - self.last_ts)
            if wait > 0:
                time.sleep(wait)
            self.last_ts = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    return resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 503) and busy_tries < 6:
                    busy_tries += 1
                    ra = exc.headers.get("Retry-After", "") if exc.headers else ""
                    secs = 30.0
                    if ra.strip().isdigit():
                        secs = float(ra.strip())
                    elif ra:
                        try:
                            secs = (
                                email.utils.parsedate_to_datetime(ra)
                                - datetime.now(timezone.utc)
                            ).total_seconds()
                        except (TypeError, ValueError):
                            secs = 30.0
                    secs = min(max(secs, 10.0), 600.0)
                    log(f"HTTP {exc.code} received; waiting {secs:.0f}s per Retry-After")
                    time.sleep(secs)
                    continue
                if exc.code >= 500 and net_tries < len(self.retry_waits):
                    w = self.retry_waits[net_tries]
                    net_tries += 1
                    log(f"HTTP {exc.code}; retrying in {w:.0f}s")
                    time.sleep(w)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if net_tries < len(self.retry_waits):
                    w = self.retry_waits[net_tries]
                    net_tries += 1
                    log(f"Network error ({exc}); retrying in {w:.0f}s")
                    time.sleep(w)
                    continue
                raise


def save_checkpoint(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def fetch_oai(cfg: dict, max_pages: int | None, reset: bool) -> None:
    oai_cfg = cfg["oai"]
    interval = max(float(oai_cfg["request_interval_sec"]), float(oai_cfg["min_interval_sec"]))
    raw_path = BASE_DIR / cfg["paths"]["raw_jsonl"]
    ckpt_path = BASE_DIR / cfg["paths"]["checkpoint_json"]
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    if reset:
        if raw_path.exists():
            raw_path.unlink()
        if ckpt_path.exists():
            ckpt_path.unlink()
        log("Reset checkpoint and raw JSONL.")

    state = {
        "pages": 0,
        "records_written": 0,
        "next_token": None,
        "complete": False,
        "updated_at": None,
    }
    if ckpt_path.exists():
        state = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if state.get("complete"):
            log(f"OAI harvest already complete ({state['pages']} pages, {state['records_written']} records).")
            return
        log(f"Resuming OAI harvest from page {state['pages'] + 1}.")

    fetcher = PoliteFetcher(
        interval_sec=interval,
        timeout_sec=int(oai_cfg["timeout_sec"]),
        retry_waits=[float(x) for x in oai_cfg["retry_waits_sec"]],
        user_agent=str(oai_cfg["user_agent"]),
    )

    pages_this_run = 0
    while True:
        if max_pages is not None and pages_this_run >= max_pages:
            log(f"Reached --max-pages {max_pages}; pausing cleanly.")
            break

        if state["next_token"]:
            params = {"verb": "ListRecords", "resumptionToken": state["next_token"]}
        else:
            params = {
                "verb": "ListRecords",
                "metadataPrefix": oai_cfg["metadata_prefix"],
                "set": oai_cfg["set_spec"],
                "from": oai_cfg["from_date"],
            }
        url = f"{oai_cfg['base_url']}?{urllib.parse.urlencode(params)}"
        xml_bytes = fetcher.get(url)
        records, next_token = parse_oai_page(xml_bytes)

        with raw_path.open("a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        state["pages"] += 1
        state["records_written"] += len(records)
        state["next_token"] = next_token
        state["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        pages_this_run += 1

        log(f"Page {state['pages']}: +{len(records)} records (total raw: {state['records_written']})")

        if not next_token:
            state["complete"] = True
            save_checkpoint(ckpt_path, state)
            log("OAI harvest completed.")
            break
        save_checkpoint(ckpt_path, state)


def build_parquet(cfg: dict) -> None:
    try:
        import pandas as pd
    except ImportError as exc:
        raise SystemExit(
            "pandas and pyarrow are required to write Parquet. "
            "Run with a Python 3.10+ environment that has pandas and pyarrow installed."
        ) from exc

    raw_path = BASE_DIR / cfg["paths"]["raw_jsonl"]
    out_parquet = BASE_DIR / cfg["paths"]["parquet"]
    if not raw_path.exists():
        raise SystemExit(f"Raw JSONL not found: {raw_path.name}")

    start_ym = cfg["period"]["start_ym"]
    end_ym = cfg["period"]["end_ym"]

    dedup: dict[str, dict] = {}
    total_lines = 0
    skipped_period = 0

    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total_lines += 1
            rec = json.loads(line)
            ym = rec.get("created_ym", "")
            if not ym or ym < start_ym or ym > end_ym:
                skipped_period += 1
                continue
            aid = rec["arxiv_id"]
            dedup[aid] = {
                "arxiv_id": aid,
                "created_ym": ym,
                "quarter": rec["quarter"],
                "primary_category": rec["primary_category"],
                "categories": rec["categories"],
                "is_primary_condmat": bool(rec["is_primary_condmat"]),
                "has_cs_crosslist": bool(rec["has_cs_crosslist"]),
                "title": rec["title"],
                "abstract": rec["abstract"],
            }

    rows = sorted(dedup.values(), key=lambda x: (x["created_ym"], x["arxiv_id"]))
    df = pd.DataFrame(rows)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)

    primary_cnt = int(df["is_primary_condmat"].sum()) if len(df) else 0
    log(
        f"Built Parquet: {len(df)} unique papers in [{start_ym}, {end_ym}] "
        f"(primary cond-mat: {primary_cnt}, raw lines: {total_lines}, out-of-range: {skipped_period})"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 1: Fetch cond-mat OAI-PMH records and build Parquet.")
    ap.add_argument("--max-pages", type=int, default=None, help="Limit pages fetched in this run (e.g. 2 for test)")
    ap.add_argument("--build-only", action="store_true", help="Skip network fetch and rebuild Parquet from raw JSONL")
    ap.add_argument("--reset", action="store_true", help="Clear checkpoint and raw JSONL before fetching")
    args = ap.parse_args()

    cfg = load_config()
    if not args.build_only:
        fetch_oai(cfg, max_pages=args.max_pages, reset=args.reset)
    build_parquet(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())