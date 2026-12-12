#!/usr/bin/env python3
"""Stage 3: Normalize candidate n-grams into vocab_map using local OpenAI-compatible LLM."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_PROMPT_PATH = BASE_DIR / "prompts" / "private_stage3_vocab_prompt.txt"


def load_system_prompt(prompt_path: Path = DEFAULT_PROMPT_PATH) -> str:
    if not prompt_path.exists():
        raise SystemExit(
            f"Prompt file not found for Stage 3: {prompt_path.name}\n"
            "Detailed LLM system prompts are externalized and excluded from the public repository.\n"
            "Place your local prompt file under scripts/prompts/ (see scripts/prompts/README.md for the schema overview)."
        )
    text = prompt_path.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit(f"Prompt file is empty: {prompt_path.name}")
    return text


def load_config() -> dict:
    return json.loads((BASE_DIR / "config.json").read_text(encoding="utf-8"))


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def call_local_llm(llm_cfg: dict, terms: list[str]) -> list[dict]:
    url = llm_cfg["api_base"].rstrip("/") + "/chat/completions"
    user_msg = (
        "Classify the following terms and return a JSON array with the exact same terms:\n"
        + json.dumps(terms, ensure_ascii=False)
    )
    body = {
        "model": llm_cfg["model"],
        "temperature": float(llm_cfg["temperature"]),
        "max_tokens": int(llm_cfg["max_tokens"]),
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
    with urllib.request.urlopen(req, timeout=int(llm_cfg["timeout_sec"])) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    content = data["choices"][0]["message"].get("content") or ""
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
    content = re.sub(r"^```(?:json)?\s*", "", content)
    content = re.sub(r"\s*```$", "", content)
    parsed = json.loads(content)
    if isinstance(parsed, dict) and "items" in parsed:
        parsed = parsed["items"]
    if not isinstance(parsed, list):
        raise ValueError("LLM output is not a JSON list")
    return parsed


def validate_batch(
    expected_terms: list[str],
    raw_items: list[dict],
    valid_roles: set[str],
    valid_groups: set[str],
) -> list[dict]:
    by_term: dict[str, dict] = {}
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        t = str(item.get("term", "")).strip()
        if t:
            by_term[t] = item

    results: list[dict] = []
    for t in expected_terms:
        item = by_term.get(t)
        if item is None:
            results.append({
                "term": t,
                "role": "noise",
                "parent_group": None,
                "canonical": "",
                "needs_review": True,
            })
            continue
        role = str(item.get("role", "")).strip()
        if role not in valid_roles:
            role = "noise"
            needs_review = True
        else:
            needs_review = False

        pg = item.get("parent_group")
        if role == "ai_method":
            pg = str(pg).strip() if pg is not None else "other_ai"
            if pg not in valid_groups:
                pg = "other_ai"
                needs_review = True
        else:
            pg = None

        canonical = str(item.get("canonical") or "").strip()
        if role != "noise" and not canonical:
            canonical = t

        results.append({
            "term": t,
            "role": role,
            "parent_group": pg,
            "canonical": canonical,
            "needs_review": needs_review,
        })
    return results


def load_checkpoint(ckpt_path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not ckpt_path.exists():
        return done
    with ckpt_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            done[item["term"]] = item
    return done


def run_normalize(cfg: dict, max_batches: int = 0) -> None:
    if max_batches < 0:
        raise SystemExit("--max-batches must be >= 0")

    cand_path = BASE_DIR / cfg["paths"]["ngram_candidates"]
    ckpt_path = BASE_DIR / cfg["paths"]["vocab_ckpt_jsonl"]
    draft_path = BASE_DIR / cfg["paths"]["vocab_draft"]
    review_csv = BASE_DIR / cfg["paths"]["vocab_review_csv"]

    if not cand_path.exists():
        raise SystemExit(f"Candidates not found: {cand_path.name}. Run Stage 2 first.")

    cand_data = json.loads(cand_path.read_text(encoding="utf-8"))
    candidates = cand_data["candidates"]

    valid_roles = set(cfg["taxonomy"]["roles"])
    valid_groups = set(cfg["taxonomy"]["parent_groups"])
    llm_cfg = cfg["llm"]
    batch_size = int(llm_cfg["batch_size"])
    max_retries = int(llm_cfg["max_retries"])

    done = load_checkpoint(ckpt_path)
    pending = [c["term"] for c in candidates if c["term"] not in done]
    completed_count = len(candidates) - len(pending)
    log(f"Total candidates: {len(candidates)}, already normalized: {completed_count}, pending: {len(pending)}")

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    total_batches = (len(pending) + batch_size - 1) // batch_size
    batches_run = 0
    for start in range(0, len(pending), batch_size):
        if max_batches > 0 and batches_run >= max_batches:
            log(f"Reached --max-batches {max_batches}; pausing cleanly after saving checkpoint.")
            break
        batch = pending[start : start + batch_size]
        batch_num = start // batch_size + 1
        parsed = None
        last_err = None
        for attempt in range(1, max_retries + 2):
            try:
                parsed = call_local_llm(llm_cfg, batch)
                break
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
                last_err = exc
                log(f"Batch {batch_num}/{total_batches} attempt {attempt} failed: {exc}")

        if parsed is None:
            log(f"Batch {batch_num} failed after retries ({last_err}); marking terms as needs_review.")
            validated = [
                {
                    "term": t,
                    "role": "noise",
                    "parent_group": None,
                    "canonical": "",
                    "needs_review": True,
                }
                for t in batch
            ]
        else:
            validated = validate_batch(batch, parsed, valid_roles, valid_groups)

        with ckpt_path.open("a", encoding="utf-8") as f:
            for item in validated:
                done[item["term"]] = item
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        batches_run += 1
        completed_count += len(validated)
        log(f"Completed batch {batch_num}/{total_batches} ({completed_count}/{len(candidates)} terms)")

    remaining = sum(1 for c in candidates if c["term"] not in done)
    if remaining > 0:
        log(
            f"Checkpoint saved to {ckpt_path.name} ({len(candidates) - remaining}/{len(candidates)} terms done, "
            f"{remaining} remaining). Skipping {draft_path.name} and {review_csv.name} until all terms are complete."
        )
        return

    ordered_entries = []
    for c in candidates:
        entry = dict(done[c["term"]])
        entry["total_df"] = c["total_df"]
        entry["surge_ratio"] = c["surge_ratio"]
        ordered_entries.append(entry)

    draft_path.write_text(
        json.dumps({"entries": ordered_entries}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    top_df_terms = {
        e["term"]
        for e in sorted(ordered_entries, key=lambda x: (-x["total_df"], -x["surge_ratio"], x["term"]))[:150]
    }
    top_surge_terms = {
        e["term"]
        for e in sorted(ordered_entries, key=lambda x: (-x["surge_ratio"], -x["total_df"], x["term"]))[:100]
    }
    needs_review_terms = {e["term"] for e in ordered_entries if e.get("needs_review")}
    review_term_set = top_df_terms | top_surge_terms | needs_review_terms

    review_entries = sorted(
        (e for e in ordered_entries if e["term"] in review_term_set),
        key=lambda x: (not bool(x.get("needs_review")), -x["total_df"], -x["surge_ratio"], x["term"]),
    )
    with review_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["term", "total_df", "surge_ratio", "role", "parent_group", "canonical", "needs_review"],
        )
        writer.writeheader()
        for e in review_entries:
            writer.writerow({
                "term": e["term"],
                "total_df": e["total_df"],
                "surge_ratio": e["surge_ratio"],
                "role": e["role"],
                "parent_group": e["parent_group"] or "",
                "canonical": e["canonical"],
                "needs_review": e["needs_review"],
            })

    log(
        f"Wrote draft dictionary to {draft_path.name} and {len(review_entries)} review rows "
        f"(top_df={len(top_df_terms)}, top_surge={len(top_surge_terms)}, "
        f"needs_review={len(needs_review_terms)}) to {review_csv.name}."
    )


def apply_review(cfg: dict) -> None:
    draft_path = BASE_DIR / cfg["paths"]["vocab_draft"]
    review_csv = BASE_DIR / cfg["paths"]["vocab_review_csv"]
    final_path = BASE_DIR / cfg["paths"]["vocab_final"]

    if not draft_path.exists():
        raise SystemExit(f"Draft vocab not found: {draft_path.name}")
    if not review_csv.exists():
        raise SystemExit(f"Review CSV not found: {review_csv.name}")

    valid_roles = set(cfg["taxonomy"]["roles"])
    valid_groups = set(cfg["taxonomy"]["parent_groups"])

    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    by_term = {e["term"]: dict(e) for e in draft["entries"]}

    updated = 0
    with review_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            t = row["term"].strip()
            if t not in by_term:
                continue
            role = row["role"].strip()
            if role not in valid_roles:
                raise SystemExit(f"Invalid role '{role}' for term '{t}' in review CSV.")
            pg = row["parent_group"].strip() or None
            if role == "ai_method":
                if pg not in valid_groups:
                    raise SystemExit(f"Invalid parent_group '{pg}' for ai_method term '{t}'.")
            else:
                pg = None
            canonical = row["canonical"].strip()
            by_term[t]["role"] = role
            by_term[t]["parent_group"] = pg
            by_term[t]["canonical"] = canonical
            by_term[t]["needs_review"] = False
            updated += 1

    final_entries = [by_term[e["term"]] for e in draft["entries"]]
    final_path.write_text(
        json.dumps({"entries": final_entries}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log(f"Applied {updated} reviewed rows and wrote {final_path.name}.")


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 3: Normalize candidate n-grams via local LLM.")
    ap.add_argument(
        "--apply-review",
        action="store_true",
        help="Merge human-edited vocab_top200_review.csv into vocab_map_final.json",
    )
    ap.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="Limit batches processed in this run (default: 0 = run all pending batches)",
    )
    args = ap.parse_args()

    cfg = load_config()
    if args.apply_review:
        apply_review(cfg)
    else:
        run_normalize(cfg, max_batches=args.max_batches)
    return 0


if __name__ == "__main__":
    sys.exit(main())