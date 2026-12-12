#!/usr/bin/env python3
"""Stage 2: Extract statistical 1-3-grams (document-level boolean) and select LLM candidates."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
HAS_ALPHA_RE = re.compile(r"[a-z]")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "between", "both", "by",
    "can", "could", "did", "do", "does", "during", "each", "either", "for", "from", "had",
    "has", "have", "having", "here", "how", "however", "in", "into", "is", "it", "its",
    "may", "might", "more", "most", "must", "no", "not", "of", "on", "one", "only", "or",
    "other", "our", "out", "over", "same", "shall", "should", "show", "shown", "shows",
    "since", "so", "some", "such", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "to", "two", "under", "up", "upon", "us",
    "use", "used", "using", "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "will", "with", "within", "without", "would",
    "also", "study", "paper", "work", "results", "result", "method", "methods", "approach",
    "approaches", "model", "models", "system", "systems", "based", "new", "present",
    "propose", "proposed", "investigate", "investigated", "demonstrate", "demonstrated",
    "find", "found", "observe", "observed", "report", "reported", "effect", "effects",
    "property", "properties", "behavior", "analysis", "different", "well", "large", "small",
    "high", "low", "order", "case", "cases", "time", "number", "value", "values", "range",
    "state", "states", "phase", "phases", "structure", "structures", "data", "set", "sets",
}


def load_config() -> dict:
    return json.loads((BASE_DIR / "config.json").read_text(encoding="utf-8"))


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for tok in TOKEN_RE.findall((text or "").lower()):
        if len(tok) < 2:
            continue
        if not HAS_ALPHA_RE.search(tok):
            continue
        tokens.append(tok)
    return tokens


def extract_doc_ngrams(text: str, n_min: int, n_max: int) -> set[str]:
    toks = tokenize(text)
    out: set[str] = set()
    length = len(toks)
    for n in range(n_min, n_max + 1):
        for i in range(length - n + 1):
            span = toks[i : i + n]
            if n == 1:
                if span[0] in STOPWORDS:
                    continue
            else:
                if span[0] in STOPWORDS or span[-1] in STOPWORDS:
                    continue
                if all(t in STOPWORDS for t in span):
                    continue
            out.add(" ".join(span))
    return out


def main() -> int:
    try:
        import pandas as pd
    except ImportError as exc:
        raise SystemExit("pandas and pyarrow are required for Stage 2.") from exc

    cfg = load_config()
    ng_cfg = cfg["ngrams"]
    parquet_path = BASE_DIR / cfg["paths"]["parquet"]
    if not parquet_path.exists():
        raise SystemExit(f"Parquet not found: {parquet_path.name}. Run Stage 1 first.")

    df = pd.read_parquet(parquet_path)
    df = df[df["is_primary_condmat"] == True].copy()
    log(f"Loaded {len(df)} primary cond-mat papers.")

    n_min = int(ng_cfg["ngram_min"])
    n_max = int(ng_cfg["ngram_max"])
    min_df = int(ng_cfg["min_df"])

    quarter_totals: Counter[str] = Counter()
    total_df: Counter[str] = Counter()
    quarter_df: dict[str, Counter[str]] = defaultdict(Counter)

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        q = str(row.quarter)
        quarter_totals[q] += 1
        text = f"{row.title} {row.abstract}"
        ngrams = extract_doc_ngrams(text, n_min, n_max)
        for ng in ngrams:
            total_df[ng] += 1
            quarter_df[ng][q] += 1
        if idx % 20000 == 0:
            log(f"Processed {idx}/{len(df)} papers...")

    kept_terms = [t for t, c in total_df.items() if c >= min_df]
    log(f"Terms with DF >= {min_df}: {len(kept_terms)}")

    all_quarters = sorted(quarter_totals.keys())
    n_recent = int(ng_cfg["recent_quarters"])
    n_base = int(ng_cfg["baseline_quarters"])
    recent_qs = set(all_quarters[-n_recent:]) if len(all_quarters) >= n_recent else set(all_quarters)
    base_slice = all_quarters[-(n_recent + n_base) : -n_recent] if len(all_quarters) > n_recent else all_quarters
    base_qs = set(base_slice)

    recent_docs = sum(quarter_totals[q] for q in recent_qs) or 1
    base_docs = sum(quarter_totals[q] for q in base_qs) or 1
    eps = float(ng_cfg["surge_smoothing_eps"])
    min_recent_df = int(ng_cfg["min_recent_df_for_surge"])

    stats_by_term: dict[str, dict] = {}
    for t in kept_terms:
        q_counts = quarter_df[t]
        r_df = sum(q_counts[q] for q in recent_qs)
        b_df = sum(q_counts[q] for q in base_qs)
        r_rate = r_df / recent_docs
        b_rate = b_df / base_docs
        surge_ratio = (r_rate + eps) / (b_rate + eps)
        stats_by_term[t] = {
            "term": t,
            "total_df": int(total_df[t]),
            "recent_df": int(r_df),
            "baseline_df": int(b_df),
            "recent_rate": round(r_rate, 6),
            "baseline_rate": round(b_rate, 6),
            "surge_ratio": round(surge_ratio, 4),
        }

    top_overall_terms = [
        t for t, _ in sorted(
            ((t, stats_by_term[t]["total_df"]) for t in kept_terms),
            key=lambda x: x[1],
            reverse=True,
        )[: int(ng_cfg["top_overall"])]
    ]
    top_surge_terms = [
        t for t, _ in sorted(
            (
                (t, stats_by_term[t]["surge_ratio"])
                for t in kept_terms
                if stats_by_term[t]["recent_df"] >= min_recent_df
            ),
            key=lambda x: x[1],
            reverse=True,
        )[: int(ng_cfg["top_recent_surge"])]
    ]

    overall_set = set(top_overall_terms)
    surge_set = set(top_surge_terms)
    union_terms = sorted(
        overall_set | surge_set,
        key=lambda t: (-stats_by_term[t]["total_df"], -stats_by_term[t]["surge_ratio"], t),
    )

    candidates = []
    for t in union_terms:
        item = dict(stats_by_term[t])
        item["selected_by"] = (
            "both" if (t in overall_set and t in surge_set)
            else ("overall" if t in overall_set else "recent_surge")
        )
        candidates.append(item)

    out_cand = BASE_DIR / cfg["paths"]["ngram_candidates"]
    out_qdf = BASE_DIR / cfg["paths"]["ngram_quarterly_df"]
    out_cand.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "meta": {
            "primary_condmat_papers": int(len(df)),
            "quarters": all_quarters,
            "recent_quarters": sorted(recent_qs),
            "baseline_quarters": sorted(base_qs),
            "candidate_count": len(candidates),
        },
        "candidates": candidates,
    }
    out_cand.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    q_rows = []
    for t in union_terms:
        q_counts = quarter_df[t]
        for q in all_quarters:
            c = q_counts.get(q, 0)
            if c > 0:
                q_rows.append({
                    "term": t,
                    "quarter": q,
                    "df": int(c),
                    "quarter_total_papers": int(quarter_totals[q]),
                    "rate_pct": round(100.0 * c / quarter_totals[q], 4),
                })
    pd.DataFrame(q_rows).to_csv(out_qdf, index=False)

    log(f"Wrote {len(candidates)} candidate terms to {out_cand.name} and quarterly DF to {out_qdf.name}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())