#!/usr/bin/env python3
"""Deep-Dive Track A2: Triage 171 SDL / closed-loop synthesis candidates via local Qwen4-35B-A3B."""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
IN_CAND = BASE_DIR / "out" / "deepdive_a_sdl_candidates.json"
CKPT_JSONL = BASE_DIR / "out" / "deepdive_a_sdl_triage_ckpt.jsonl"
OUT_JSON = BASE_DIR / "out" / "deepdive_a_sdl_triage.json"
OUT_Q_CSV = BASE_DIR / "out" / "deepdive_a_sdl_triage_quarterly.csv"

VALID_CLASSES = {
    "wetlab_autonomous_or_robotic_sdl",
    "wetlab_human_in_loop_bo",
    "insilico_replay_or_simulated_loop",
    "review_or_perspective",
    "not_synthesis_loop",
}

DEFAULT_PROMPT_PATH = BASE_DIR / "prompts" / "private_stage6a_sdl_triage_prompt.txt"


def load_system_prompt(prompt_path: Path = DEFAULT_PROMPT_PATH) -> str:
    if not prompt_path.exists():
        raise SystemExit(
            f"Prompt file not found for Stage 6a triage: {prompt_path.name}\n"
            "Detailed LLM system prompts are externalized and excluded from the public repository.\n"
            "Place your local prompt file under scripts/prompts/ (see scripts/prompts/README.md for the schema overview)."
        )
    text = prompt_path.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit(f"Prompt file is empty: {prompt_path.name}")
    return text


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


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


def call_llm(llm_cfg: dict, batch: list[dict]) -> list[dict]:
    url = llm_cfg["api_base"].rstrip("/") + "/chat/completions"
    payload_items = [
        {
            "arxiv_id": c["arxiv_id"],
            "primary_category": c["primary_category"],
            "title": c["title"],
            "abstract": c["abstract"][:1800],
        }
        for c in batch
    ]
    user_msg = (
        "Classify the following papers and return a JSON array with the exact same arxiv_id values:\n"
        + json.dumps(payload_items, ensure_ascii=False)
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
        start = content.find("[")
        if start == -1:
            raise
        parsed, _ = json.JSONDecoder().raw_decode(content, start)
    if isinstance(parsed, dict) and "items" in parsed:
        parsed = parsed["items"]
    elif isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        raise ValueError("LLM output is not a JSON list")
    return parsed


def main() -> int:
    ap = argparse.ArgumentParser(description="Deep-Dive Track A2: Triage SDL candidates via local Qwen4.")
    ap.add_argument("--batch-size", type=int, default=10, help="Papers per LLM batch (default: 10)")
    ap.add_argument("--max-batches", type=int, default=0, help="Limit batches this run (0 = all)")
    args = ap.parse_args()

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    llm_cfg = dict(cfg["llm"])
    cand_data = json.loads(IN_CAND.read_text(encoding="utf-8"))
    candidates = cand_data["candidates"]

    done = load_done(CKPT_JSONL)
    pending = [c for c in candidates if c["arxiv_id"] not in done]
    log(f"Total SDL candidates: {len(candidates)}, already triaged: {len(done)}, pending: {len(pending)}")

    total_batches = (len(pending) + args.batch_size - 1) // args.batch_size
    batches_run = 0
    max_retries = int(llm_cfg.get("max_retries", 2))

    for start in range(0, len(pending), args.batch_size):
        if args.max_batches > 0 and batches_run >= args.max_batches:
            log(f"Reached --max-batches {args.max_batches}; pausing cleanly.")
            break
        batch = pending[start : start + args.batch_size]
        bnum = start // args.batch_size + 1
        parsed = None
        last_err = None
        for attempt in range(1, max_retries + 2):
            try:
                parsed = call_llm(llm_cfg, batch)
                break
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
                last_err = exc
                log(f"Batch {bnum}/{total_batches} attempt {attempt} failed: {exc}")

        if parsed is None:
            log(f"Batch {bnum} failed after retries ({last_err}); stopping without corrupting checkpoint.")
            return 1

        by_id = {str(x.get("arxiv_id", "")).strip(): x for x in parsed if isinstance(x, dict)}
        with CKPT_JSONL.open("a", encoding="utf-8") as f:
            for c in batch:
                aid = c["arxiv_id"]
                item = by_id.get(aid) or {}
                cls = str(item.get("sdl_class", "")).strip()
                if cls not in VALID_CLASSES:
                    cls = "not_synthesis_loop"
                rec = {
                    "arxiv_id": aid,
                    "created_ym": c["created_ym"],
                    "quarter": c["quarter"],
                    "primary_category": c["primary_category"],
                    "is_primary_condmat": c["is_primary_condmat"],
                    "match_tier": c["match_tier"],
                    "title": c["title"],
                    "sdl_class": cls,
                    "reason": str(item.get("reason") or "").strip(),
                }
                done[aid] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        batches_run += 1
        log(f"Completed batch {bnum}/{total_batches} ({len(done)}/{len(candidates)} triaged)")

    ordered = [done[c["arxiv_id"]] for c in candidates if c["arxiv_id"] in done]
    counts = dict(Counter(r["sdl_class"] for r in ordered).most_common())
    recent_counts = dict(Counter(r["sdl_class"] for r in ordered if r["quarter"] >= "2025-Q1").most_common())

    OUT_JSON.write_text(
        json.dumps(
            {
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "triaged_count": len(ordered),
                "total_candidates": len(candidates),
                "class_counts_all": counts,
                "class_counts_recent_2y": recent_counts,
                "papers": ordered,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Quarterly breakdown CSV
    if ordered:
        qdf = pd.DataFrame(ordered)
        piv = qdf.pivot_table(index="quarter", columns="sdl_class", values="arxiv_id", aggfunc="count", fill_value=0)
        piv = piv.reset_index().sort_values("quarter")
        piv.to_csv(OUT_Q_CSV, index=False)

    log(f"Saved {OUT_JSON.name} ({len(ordered)}/{len(candidates)}). Counts: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
