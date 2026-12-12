#!/usr/bin/env python3
"""Stage 5b: Extract 7 structured evidence fields from full-text papers using local Qwen4-35B-A3B."""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
SHORTLIST_PATH = BASE_DIR / "out" / "stage5_shortlist.json"
FULLTEXT_DIR = BASE_DIR / "data" / "fulltext"
OUT_JSONL = BASE_DIR / "out" / "stage5_extracted_7fields.jsonl"
OUT_JSON = BASE_DIR / "out" / "stage5_extracted_7fields.json"

DEFAULT_PROMPT_PATH = BASE_DIR / "prompts" / "private_stage5b_7fields_prompt.txt"


def load_system_prompt(prompt_path: Path = DEFAULT_PROMPT_PATH) -> str:
    if not prompt_path.exists():
        raise SystemExit(
            f"Prompt file not found for Stage 5b: {prompt_path.name}\n"
            "Detailed LLM system prompts are externalized and excluded from the public repository.\n"
            "Place your local prompt file under scripts/prompts/ (see scripts/prompts/README.md for the schema overview)."
        )
    text = prompt_path.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit(f"Prompt file is empty: {prompt_path.name}")
    return text

VALID_LEVELS = {
    "experiment_verified",
    "dft_or_ab_initio_benchmark",
    "simulation_only",
    "theory_only",
    "mixed_exp_and_sim",
    "not_stated",
}
VALID_CODE_STATUS = {
    "open_code_and_data",
    "open_code_only",
    "open_data_only",
    "upon_request",
    "not_stated",
}
VALID_TAGS = {
    "data_scarcity_or_dft_cost",
    "ood_transferability",
    "long_range_or_electronic_physics",
    "compute_inference_speed",
    "sim_to_exp_gap",
    "synthesis_process_bottleneck",
    "evaluation_benchmark_gap",
    "workflow_automation",
}


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def load_done(path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("arxiv_id"):
                done[rec["arxiv_id"]] = rec
    return done


def call_local_llm(llm_cfg: dict, fulltext_rec: dict) -> dict:
    url = llm_cfg["api_base"].rstrip("/") + "/chat/completions"
    user_msg = (
        f"arXiv ID: {fulltext_rec['arxiv_id']}\n"
        f"Category: {fulltext_rec['primary_category']}\n"
        f"Title: {fulltext_rec['title']}\n\n"
        "=== BLOCK 1: INTRO & ABSTRACT ===\n"
        f"{fulltext_rec.get('block_intro', '')}\n\n"
        "=== BLOCK 2: METHODS & EXPERIMENTS ===\n"
        f"{fulltext_rec.get('block_methods', '')}\n\n"
        "=== BLOCK 3: RESULTS, LIMITATIONS & AVAILABILITY ===\n"
        f"{fulltext_rec.get('block_results_limitations', '')}\n"
    )
    body = {
        "model": llm_cfg["model"],
        "temperature": 0.0,
        "max_tokens": 2048,
        "messages": [
            {"role": "system", "content": load_system_prompt()},
            {"role": "user", "content": user_msg},
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {llm_cfg.get('api_key', 'local-none')}",
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=int(llm_cfg.get("timeout_sec", 240))) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    content = data["choices"][0]["message"].get("content") or ""
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
    content = re.sub(r"^```(?:json)?\s*", "", content)
    content = re.sub(r"\s*```$", "", content)
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        if start == -1:
            raise
        parsed, _ = json.JSONDecoder().raw_decode(content, start)
    if not isinstance(parsed, dict):
        raise ValueError("LLM output is not a JSON object")
    return parsed


def sanitize_extraction(raw: dict) -> dict:
    vl = raw.get("validation_level") or {}
    if vl.get("level") not in VALID_LEVELS:
        vl["level"] = "not_stated"
    raw["validation_level"] = vl

    ca = raw.get("code_and_data_availability") or {}
    if ca.get("status") not in VALID_CODE_STATUS:
        ca["status"] = "not_stated"
    if not isinstance(ca.get("urls"), list):
        ca["urls"] = []
    raw["code_and_data_availability"] = ca

    tags = raw.get("part3_bottleneck_tags") or []
    if not isinstance(tags, list):
        tags = []
    raw["part3_bottleneck_tags"] = [t for t in tags if t in VALID_TAGS][:3]
    return raw


def write_consolidated(shortlist: list[dict], done: dict[str, dict]) -> None:
    ordered = [done[p["arxiv_id"]] for p in shortlist if p["arxiv_id"] in done]
    OUT_JSON.write_text(
        json.dumps(
            {
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "extracted_count": len(ordered),
                "total_shortlist": len(shortlist),
                "papers": ordered,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 5b: Extract 7 structured fields via local Qwen4-35B-A3B.")
    ap.add_argument("--api-base", type=str, default="", help="Override LLM api_base (default from config.json)")
    ap.add_argument("--max-papers", type=int, default=0, help="Limit number of papers to extract in this run (0 = all)")
    ap.add_argument("--ids", type=str, default="", help="Comma-separated subset of arXiv IDs to extract")
    ap.add_argument("--force", action="store_true", help="Re-extract even if already present in checkpoint JSONL")
    args = ap.parse_args()

    cfg = load_config()
    llm_cfg = dict(cfg["llm"])
    if args.api_base.strip():
        llm_cfg["api_base"] = args.api_base.strip()

    shortlist = json.loads(SHORTLIST_PATH.read_text(encoding="utf-8"))["papers"]
    target_list = shortlist
    if args.ids.strip():
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        target_list = [p for p in shortlist if p["arxiv_id"] in wanted]

    done = load_done(OUT_JSONL)
    processed_now = 0
    max_retries = int(llm_cfg.get("max_retries", 2))

    for paper in target_list:
        aid = paper["arxiv_id"]
        if aid in done and not args.force:
            continue

        ft_path = FULLTEXT_DIR / f"{aid}.json"
        if not ft_path.exists():
            log(f"Skipping {aid}: fulltext file not found (run stage5a_fetch_fulltext.py first).")
            continue

        ft_rec = json.loads(ft_path.read_text(encoding="utf-8"))
        if ft_rec.get("status") != "ok":
            log(f"Skipping {aid}: fulltext status is {ft_rec.get('status')}.")
            continue

        if args.max_papers > 0 and processed_now >= args.max_papers:
            log(f"Reached --max-papers {args.max_papers}; stopping cleanly.")
            break

        log(f"Extracting 7 fields for {aid} ({ft_rec['source_type']}, {ft_rec['total_extracted_chars']} chars)...")
        parsed = None
        last_err = None
        for attempt in range(1, max_retries + 2):
            try:
                parsed = sanitize_extraction(call_local_llm(llm_cfg, ft_rec))
                break
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
                last_err = exc
                log(f"  {aid} attempt {attempt} failed: {exc}")

        if parsed is None:
            log(f"  {aid} failed after retries ({last_err}); skipping checkpoint write.")
            continue

        record = {
            "arxiv_id": aid,
            "title": paper["title"],
            "group": paper["group"],
            "subgroup": paper["subgroup"],
            "primary_category": paper["primary_category"],
            "source_type": ft_rec["source_type"],
            "source_url": ft_rec["source_url"],
            "extracted_at": datetime.now().isoformat(timespec="seconds"),
            "fields": parsed,
        }
        with OUT_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        done[aid] = record
        processed_now += 1
        lvl = parsed.get("validation_level", {}).get("level")
        code_st = parsed.get("code_and_data_availability", {}).get("status")
        tags = parsed.get("part3_bottleneck_tags", [])
        log(f"  -> {aid}: validation={lvl}, code={code_st}, tags={tags}")

    write_consolidated(shortlist, done)
    log(f"Done. Extracted now={processed_now}, total in {OUT_JSON.name}={len(done)}/{len(shortlist)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
