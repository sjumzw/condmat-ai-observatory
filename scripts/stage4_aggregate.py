#!/usr/bin/env python3
"""Stage 4: Aggregate Part 1 tables (Fig 1, Fig 2, non-AI physics trends, inflection candidates)."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from stage2_ngrams import extract_doc_ngrams

BASE_DIR = Path(__file__).resolve().parent


def load_config() -> dict:
    return json.loads((BASE_DIR / "config.json").read_text(encoding="utf-8"))


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def main() -> int:
    try:
        import pandas as pd
    except ImportError as exc:
        raise SystemExit("pandas and pyarrow are required for Stage 4.") from exc

    ap = argparse.ArgumentParser(description="Stage 4: Generate Part 1 figures and inflection candidates.")
    ap.add_argument(
        "--vocab",
        default=None,
        help="Optional override path relative to project dir (default: out/vocab_map_final.json)",
    )
    args = ap.parse_args()

    cfg = load_config()
    parquet_path = BASE_DIR / cfg["paths"]["parquet"]
    vocab_path = BASE_DIR / (args.vocab or cfg["paths"]["vocab_final"])

    if not parquet_path.exists():
        raise SystemExit(f"Parquet not found: {parquet_path.name}")
    if not vocab_path.exists():
        raise SystemExit(
            f"Vocab file not found: {vocab_path.name}. "
            "Run Stage 3 and --apply-review (or pass --vocab out/vocab_map_draft.json for a dry run)."
        )

    df = pd.read_parquet(parquet_path)
    df = df[df["is_primary_condmat"] == True].copy()
    vocab_entries = json.loads(vocab_path.read_text(encoding="utf-8"))["entries"]

    ai_term_info: dict[str, tuple[str, str]] = {}
    phys_term_canon: dict[str, str] = {}
    canon_to_sample_terms: dict[str, set[str]] = defaultdict(set)

    for e in vocab_entries:
        t = e["term"]
        role = e["role"]
        canon = e.get("canonical") or t
        if role == "ai_method":
            pg = e.get("parent_group") or "other_ai"
            ai_term_info[t] = (pg, canon)
        elif role == "physics_target":
            phys_term_canon[t] = canon
            canon_to_sample_terms[canon].add(t)

    n_min = int(cfg["ngrams"]["ngram_min"])
    n_max = int(cfg["ngrams"]["ngram_max"])
    dis_nn_cat = cfg["taxonomy"]["dis_nn_category"]
    parent_groups = list(cfg["taxonomy"]["parent_groups"])

    # Fig 1 counters: (quarter, category) -> counts
    f1_total: Counter[tuple[str, str]] = Counter()
    f1_ai: Counter[tuple[str, str]] = Counter()
    f1_cs: Counter[tuple[str, str]] = Counter()

    # Fig 2 counters (excluding dis-nn): (quarter, parent_group) -> doc count
    f2_group_docs: Counter[tuple[str, str]] = Counter()
    f2_group_canons: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

    # Non-AI physics target counters: canonical -> quarter -> doc count
    phys_quarter_df: dict[str, Counter[str]] = defaultdict(Counter)
    quarter_all_excl_disnn: Counter[str] = Counter()

    # Paper records for inflection-point candidates (excluding dis-nn)
    ai_papers_by_quarter: dict[str, list[dict]] = defaultdict(list)

    log(f"Scanning {len(df)} primary cond-mat papers with {len(ai_term_info)} AI terms and {len(phys_term_canon)} physics terms...")

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        q = str(row.quarter)
        cat = str(row.primary_category)
        is_dis_nn = cat == dis_nn_cat
        has_cs = bool(row.has_cs_crosslist)

        ngrams = extract_doc_ngrams(f"{row.title} {row.abstract}", n_min, n_max)

        matched_ai_terms: list[str] = []
        matched_groups: set[str] = set()
        matched_group_canons: dict[str, set[str]] = defaultdict(set)
        matched_phys_canons: set[str] = set()

        for ng in ngrams:
            if ng in ai_term_info:
                pg, canon = ai_term_info[ng]
                matched_ai_terms.append(ng)
                matched_groups.add(pg)
                matched_group_canons[pg].add(canon)
            if ng in phys_term_canon:
                matched_phys_canons.add(phys_term_canon[ng])

        is_ai = len(matched_groups) > 0

        # Update Fig 1 (category, ALL_CONDMAT, ALL_EXCL_DIS_NN)
        keys = [(q, cat), (q, "ALL_CONDMAT")]
        if not is_dis_nn:
            keys.append((q, "ALL_EXCL_DIS_NN"))
            quarter_all_excl_disnn[q] += 1

        for k in keys:
            f1_total[k] += 1
            if is_ai:
                f1_ai[k] += 1
            if has_cs:
                f1_cs[k] += 1

        # Update Fig 2 & inflection pool (excluding dis-nn to prevent spin-glass conflation)
        if not is_dis_nn and is_ai:
            for pg in matched_groups:
                f2_group_docs[(q, pg)] += 1
                for canon in matched_group_canons[pg]:
                    f2_group_canons[(q, pg)][canon] += 1
            ai_papers_by_quarter[q].append({
                "arxiv_id": str(row.arxiv_id),
                "created_ym": str(row.created_ym),
                "primary_category": cat,
                "title": str(row.title),
                "matched_groups": sorted(matched_groups),
                "matched_terms": sorted(set(matched_ai_terms)),
                "score": len(set(matched_ai_terms)) + (1 if has_cs else 0),
            })

        # Update non-AI physics trends (all primary cond-mat)
        for canon in matched_phys_canons:
            phys_quarter_df[canon][q] += 1

        if idx % 20000 == 0:
            log(f"Aggregated {idx}/{len(df)} papers...")

    # 1. Write Fig 1 CSV
    f1_rows = []
    for (q, cat), tot in sorted(f1_total.items()):
        ai_c = f1_ai[(q, cat)]
        cs_c = f1_cs[(q, cat)]
        f1_rows.append({
            "quarter": q,
            "primary_category": cat,
            "is_dis_nn": cat == dis_nn_cat,
            "total_papers": int(tot),
            "ai_papers": int(ai_c),
            "ai_penetration_pct": round(100.0 * ai_c / tot, 3) if tot else 0.0,
            "cs_crosslist_papers": int(cs_c),
            "cs_crosslist_pct": round(100.0 * cs_c / tot, 3) if tot else 0.0,
        })
    fig1_path = BASE_DIR / cfg["paths"]["fig1_csv"]
    fig1_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(f1_rows).to_csv(fig1_path, index=False)

    # 2. Write Fig 2 CSV
    all_quarters = sorted(quarter_all_excl_disnn.keys())
    f2_rows = []
    for q in all_quarters:
        tot_q = f1_total[(q, "ALL_EXCL_DIS_NN")]
        ai_q = f1_ai[(q, "ALL_EXCL_DIS_NN")]
        for pg in parent_groups:
            m_docs = f2_group_docs[(q, pg)]
            top_canons = [c for c, _ in f2_group_canons[(q, pg)].most_common(5)]
            f2_rows.append({
                "quarter": q,
                "parent_group": pg,
                "matched_papers": int(m_docs),
                "share_of_ai_papers_pct": round(100.0 * m_docs / ai_q, 3) if ai_q else 0.0,
                "share_of_all_papers_pct": round(100.0 * m_docs / tot_q, 3) if tot_q else 0.0,
                "top_canonical_terms": "; ".join(top_canons),
            })
    fig2_path = BASE_DIR / cfg["paths"]["fig2_csv"]
    pd.DataFrame(f2_rows).to_csv(fig2_path, index=False)

    # 3. Write Non-AI Physics Trends CSV
    n_recent = int(cfg["ngrams"]["recent_quarters"])
    n_base = int(cfg["ngrams"]["baseline_quarters"])
    recent_qs = set(all_quarters[-n_recent:]) if len(all_quarters) >= n_recent else set(all_quarters)
    base_slice = all_quarters[-(n_recent + n_base) : -n_recent] if len(all_quarters) > n_recent else all_quarters
    base_qs = set(base_slice)
    recent_tot = sum(f1_total[(q, "ALL_CONDMAT")] for q in recent_qs) or 1
    base_tot = sum(f1_total[(q, "ALL_CONDMAT")] for q in base_qs) or 1
    eps = float(cfg["ngrams"]["surge_smoothing_eps"])

    phys_rows = []
    for canon, q_map in phys_quarter_df.items():
        tot_df = sum(q_map.values())
        r_df = sum(q_map[q] for q in recent_qs)
        b_df = sum(q_map[q] for q in base_qs)
        if r_df < int(cfg["ngrams"]["min_recent_df_for_surge"]):
            continue
        r_rate = r_df / recent_tot
        b_rate = b_df / base_tot
        ratio = (r_rate + eps) / (b_rate + eps)
        phys_rows.append({
            "canonical": canon,
            "total_df": int(tot_df),
            "recent_df": int(r_df),
            "baseline_df": int(b_df),
            "recent_rate_pct": round(100.0 * r_rate, 4),
            "baseline_rate_pct": round(100.0 * b_rate, 4),
            "surge_ratio": round(ratio, 4),
            "sample_terms": "; ".join(sorted(canon_to_sample_terms[canon])[:5]),
        })
    phys_rows.sort(key=lambda x: (-x["surge_ratio"], -x["recent_df"]))
    col_path = BASE_DIR / cfg["paths"]["col_physics_csv"]
    pd.DataFrame(phys_rows[:50]).to_csv(col_path, index=False)

    # 4. Write Inflection Candidates JSON
    top_q_n = int(cfg["inflection"]["top_quarters"])
    papers_per_q = int(cfg["inflection"]["papers_per_quarter"])

    overall_deltas = []
    prev_pct = None
    for q in all_quarters:
        tot_q = f1_total[(q, "ALL_EXCL_DIS_NN")]
        ai_q = f1_ai[(q, "ALL_EXCL_DIS_NN")]
        pct = (100.0 * ai_q / tot_q) if tot_q else 0.0
        if prev_pct is not None:
            overall_deltas.append({
                "quarter": q,
                "ai_penetration_pct": round(pct, 3),
                "qoq_delta_pct_pt": round(pct - prev_pct, 3),
                "ai_papers": int(ai_q),
            })
        prev_pct = pct

    top_overall_q = sorted(overall_deltas, key=lambda x: -x["qoq_delta_pct_pt"])[:top_q_n]
    for item in top_overall_q:
        q = item["quarter"]
        cands = sorted(
            ai_papers_by_quarter[q],
            key=lambda p: (-p["score"], p["arxiv_id"]),
        )[:papers_per_q]
        item["representative_papers"] = cands

    group_inflections = {}
    for pg in parent_groups:
        deltas = []
        prev_c = None
        for q in all_quarters:
            c = f2_group_docs[(q, pg)]
            if prev_c is not None:
                deltas.append({"quarter": q, "matched_papers": int(c), "qoq_delta_papers": int(c - prev_c)})
            prev_c = c
        top_g = sorted(deltas, key=lambda x: -x["qoq_delta_papers"])[:3]
        for item in top_g:
            q = item["quarter"]
            cands = sorted(
                (p for p in ai_papers_by_quarter[q] if pg in p["matched_groups"]),
                key=lambda p: (-p["score"], p["arxiv_id"]),
            )[:papers_per_q]
            item["representative_papers"] = cands
        group_inflections[pg] = top_g

    inflection_payload = {
        "population": "ALL_EXCL_DIS_NN",
        "overall_top_quarters": top_overall_q,
        "by_parent_group": group_inflections,
    }
    inf_path = BASE_DIR / cfg["paths"]["inflection_json"]
    inf_path.write_text(json.dumps(inflection_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    log(f"Wrote {fig1_path.name}, {fig2_path.name}, {col_path.name}, and {inf_path.name}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())