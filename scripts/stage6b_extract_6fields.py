#!/usr/bin/env python3
"""Deep-Dive Track B Step 3: Extract 6 structured fields via local Qwen4-35B-A3B."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
TARGETS_PATH = BASE_DIR / "out" / "deepdive_b_targets.json"
FULLTEXT_DIR = BASE_DIR / "data" / "fulltext"
OUT_JSONL = BASE_DIR / "out" / "deepdive_b_6fields.jsonl"
OUT_JSON = BASE_DIR / "out" / "deepdive_b_6fields.json"
BENCH_META_PATH = BASE_DIR / "out" / "deepdive_b_benchmark_meta.json"

VALID_ROLES = {
    "core_physics_discovery",
    "materials_screening_or_surrogate",
    "ml_benchmark_using_physics_data",
    "method_transfer_from_cs",
    "not_stated",
}
VALID_LEVELS = {
    "experiment_verified",
    "mixed_exp_and_sim",
    "dft_or_ab_initio_benchmark",
    "toy_or_synthetic_dataset_only",
    "simulation_only",
    "not_stated",
}
VALID_BARRIERS = {
    "strong_correlation_or_sign_problem",
    "symmetry_or_topology_constraint",
    "experimental_data_scarcity",
    "dft_or_ab_initio_cost",
    "sim_to_exp_gap",
    "benchmark_overfitting_or_leakage",
    "none_or_not_stated",
}
VALID_ADAPTATIONS = {
    "off_the_shelf_cs_model",
    "physics_symmetry_or_constraint_embedded",
    "hybrid_dft_ml_pipeline",
    "not_stated",
}
VALID_OPEN = {
    "open_code_and_data",
    "open_code_only",
    "open_data_only",
    "upon_request",
    "not_stated",
}

DEFAULT_PROMPT_PATH = BASE_DIR / "prompts" / "private_stage6b_6fields_prompt.txt"


def load_system_prompt(prompt_path: Path = DEFAULT_PROMPT_PATH) -> str:
    if not prompt_path.exists():
        raise SystemExit(
            f"Prompt file not found for Stage 6b 6-field audit: {prompt_path.name}\n"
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


def free_ssd_gib() -> float:
    return round(shutil.disk_usage(BASE_DIR).free / (1024**3), 2)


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


def call_local_llm(llm_cfg: dict, ft_rec: dict) -> dict:
    url = llm_cfg["api_base"].rstrip("/") + "/chat/completions"
    user_msg = (
        f"arXiv ID: {ft_rec['arxiv_id']}\n"
        f"Category: {ft_rec['primary_category']}\n"
        f"Title: {ft_rec['title']}\n\n"
        "=== BLOCK 1: INTRO & ABSTRACT ===\n"
        f"{ft_rec.get('block_intro', '')}\n\n"
        "=== BLOCK 2: METHODS & EXPERIMENTS ===\n"
        f"{ft_rec.get('block_methods', '')}\n\n"
        "=== BLOCK 3: RESULTS, LIMITATIONS & AVAILABILITY ===\n"
        f"{ft_rec.get('block_results_limitations', '')}\n"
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


def sanitize(raw: dict) -> dict:
    # (a) physics_depth_and_role
    pdr = raw.get("physics_depth_and_role")
    if not isinstance(pdr, dict):
        pdr = {"role": "not_stated", "details": "not_stated", "quote": "not_stated"}
    if pdr.get("role") not in VALID_ROLES:
        pdr["role"] = "not_stated"
    pdr.setdefault("details", "not_stated")
    pdr.setdefault("quote", "not_stated")
    raw["physics_depth_and_role"] = pdr

    # (b) validation_level
    vl = raw.get("validation_level")
    if not isinstance(vl, dict):
        vl = {"level": "not_stated", "details": "not_stated", "quote": "not_stated"}
    if vl.get("level") not in VALID_LEVELS:
        vl["level"] = "not_stated"
    vl.setdefault("details", "not_stated")
    vl.setdefault("quote", "not_stated")
    raw["validation_level"] = vl

    # (c) physical_barrier_tags
    pbt = raw.get("physical_barrier_tags")
    if isinstance(pbt, list):
        pbt = {"tags": pbt, "quote": "not_stated"}
    elif not isinstance(pbt, dict):
        pbt = {"tags": ["none_or_not_stated"], "quote": "not_stated"}
    raw_tags = pbt.get("tags") or []
    if isinstance(raw_tags, str):
        raw_tags = [raw_tags]
    clean_tags = [t for t in raw_tags if t in VALID_BARRIERS][:3]
    if not clean_tags:
        clean_tags = ["none_or_not_stated"]
    pbt["tags"] = clean_tags
    pbt.setdefault("quote", "not_stated")
    raw["physical_barrier_tags"] = pbt

    # (d) cs_method_adaptation
    cma = raw.get("cs_method_adaptation")
    if not isinstance(cma, dict):
        cma = {"adaptation": "not_stated", "details": "not_stated", "quote": "not_stated"}
    if cma.get("adaptation") not in VALID_ADAPTATIONS:
        cma["adaptation"] = "not_stated"
    cma.setdefault("details", "not_stated")
    cma.setdefault("quote", "not_stated")
    raw["cs_method_adaptation"] = cma

    # (e) code_and_data_availability
    ca = raw.get("code_and_data_availability")
    if not isinstance(ca, dict):
        ca = {"status": "not_stated", "urls": [], "quote": "not_stated"}
    if ca.get("status") not in VALID_OPEN:
        ca["status"] = "not_stated"
    if not isinstance(ca.get("urls"), list):
        ca["urls"] = []
    ca.setdefault("quote", "not_stated")
    raw["code_and_data_availability"] = ca

    # (f) limitations_and_failure_modes (strictly enforce dict schema even if LLM emits a list)
    lim = raw.get("limitations_and_failure_modes")
    sibling_quote = raw.pop("quote", None)
    if isinstance(lim, list):
        lim = {"items": [str(x) for x in lim if x], "quote": str(sibling_quote or "not_stated")}
    elif not isinstance(lim, dict):
        lim = {"items": [], "quote": "not_stated"}
    else:
        its = lim.get("items") or []
        if isinstance(its, str):
            its = [its]
        lim["items"] = [str(x) for x in its if x and x != "not_stated"]
        lim["quote"] = str(lim.get("quote") or sibling_quote or "not_stated")
    raw["limitations_and_failure_modes"] = lim

    return {
        "physics_depth_and_role": raw["physics_depth_and_role"],
        "validation_level": raw["validation_level"],
        "physical_barrier_tags": raw["physical_barrier_tags"],
        "cs_method_adaptation": raw["cs_method_adaptation"],
        "code_and_data_availability": raw["code_and_data_availability"],
        "limitations_and_failure_modes": raw["limitations_and_failure_modes"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Deep-Dive Track B Step 3: Extract 6 fields via Qwen4.")
    ap.add_argument("--max-papers", type=int, default=0, help="Limit extractions this run (0 = all)")
    ap.add_argument("--force", action="store_true", help="Re-extract even if already in checkpoint")
    args = ap.parse_args()

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    llm_cfg = dict(cfg["llm"])
    targets = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))["papers"]

    done = load_done(OUT_JSONL)
    bench = json.loads(BENCH_META_PATH.read_text(encoding="utf-8")) if BENCH_META_PATH.exists() else {}
    t0 = time.monotonic()
    bench["extract_started_at"] = datetime.now().isoformat(timespec="seconds")
    BENCH_META_PATH.write_text(json.dumps(bench, ensure_ascii=False, indent=2), encoding="utf-8")

    processed_now = 0
    failed_now = 0
    max_retries = int(llm_cfg.get("max_retries", 2))

    for idx, p in enumerate(targets, start=1):
        aid = p["arxiv_id"]
        if aid in done and not args.force:
            continue
        ft_path = FULLTEXT_DIR / f"{aid}.json"
        if not ft_path.exists():
            continue
        ft_rec = json.loads(ft_path.read_text(encoding="utf-8"))
        if ft_rec.get("status") != "ok":
            continue

        if args.max_papers > 0 and processed_now >= args.max_papers:
            log(f"Reached --max-papers {args.max_papers}; stopping cleanly.")
            break

        log(f"[{idx}/{len(targets)}] Extracting 6 fields for {aid} ({','.join(p['cohorts'])}, {ft_rec['total_extracted_chars']} chars)...")
        parsed = None
        last_err = None
        for attempt in range(1, max_retries + 2):
            try:
                parsed = sanitize(call_local_llm(llm_cfg, ft_rec))
                break
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
                last_err = exc
                log(f"  {aid} attempt {attempt} failed: {exc}")

        if parsed is None:
            log(f"  {aid} failed after retries ({last_err}); skipping.")
            failed_now += 1
            continue

        rec = {
            "arxiv_id": aid,
            "quarter": p["quarter"],
            "primary_category": p["primary_category"],
            "is_primary_condmat": p["is_primary_condmat"],
            "cohorts": p["cohorts"],
            "ai_groups": p["ai_groups"],
            "matched_quantum_canons": p.get("matched_quantum_canons", []),
            "title": p["title"],
            "source_type": ft_rec.get("source_type"),
            "extracted_at": datetime.now().isoformat(timespec="seconds"),
            "fields": parsed,
        }
        with OUT_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done[aid] = rec
        processed_now += 1
        r_role = parsed["physics_depth_and_role"]["role"]
        r_vl = parsed["validation_level"]["level"]
        r_ad = parsed["cs_method_adaptation"]["adaptation"]
        log(f"  -> {aid}: role={r_role}, val={r_vl}, adapt={r_ad}")

    ordered = [done[p["arxiv_id"]] for p in targets if p["arxiv_id"] in done]
    OUT_JSON.write_text(
        json.dumps(
            {
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "extracted_count": len(ordered),
                "total_targets": len(targets),
                "role_counts": dict(Counter(r["fields"]["physics_depth_and_role"]["role"] for r in ordered)),
                "validation_counts": dict(Counter(r["fields"]["validation_level"]["level"] for r in ordered)),
                "adaptation_counts": dict(Counter(r["fields"]["cs_method_adaptation"]["adaptation"] for r in ordered)),
                "open_counts": dict(Counter(r["fields"]["code_and_data_availability"]["status"] for r in ordered)),
                "papers": ordered,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed = round(time.monotonic() - t0, 1)
    bench["extract_ended_at"] = datetime.now().isoformat(timespec="seconds")
    bench["extract_duration_sec"] = elapsed
    bench["extract_newly_processed"] = processed_now
    bench["extract_failed_now"] = failed_now
    bench["extract_total_done"] = len(ordered)
    bench["sec_per_paper"] = round(elapsed / processed_now, 2) if processed_now else 0.0
    bench["free_ssd_gib_after_extract"] = free_ssd_gib()
    BENCH_META_PATH.write_text(json.dumps(bench, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Done Step 3: extracted_now={processed_now}, total={len(ordered)}/{len(targets)}, failed={failed_now}, elapsed={elapsed}s ({bench['sec_per_paper']}s/paper).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
