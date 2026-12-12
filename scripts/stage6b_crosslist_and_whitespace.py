#!/usr/bin/env python3
"""Deep-Dive Track B1: 10-year bidirectional cs.* <-> cond-mat flow & 30-topic physics whitespace."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
from stage2_ngrams import extract_doc_ngrams  # noqa: E402

PARQUET_PATH = BASE_DIR / "data" / "condmat_2016_2026.parquet"
VOCAB_PATH = BASE_DIR / "out" / "vocab_map_final.json"
OUT_FLOW_CSV = BASE_DIR / "out" / "deepdive_b_cs_flow_quarterly.csv"
OUT_WHITESPACE_CSV = BASE_DIR / "out" / "deepdive_b_physics_whitespace.csv"
OUT_SUMMARY_JSON = BASE_DIR / "out" / "deepdive_b_summary.json"

SPEC_GROUPS = ["mlip", "llm_foundation", "physics_informed_opt", "gnn", "generative"]
RECENT_QUARTERS = {
    "2025-Q1", "2025-Q2", "2025-Q3", "2025-Q4",
    "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4",
}


def main() -> int:
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["entries"]
    ai_term_to_group: dict[str, str] = {}
    phys_term_to_canon: dict[str, str] = {}
    phys_canon_surge: dict[str, float] = {}

    for e in vocab:
        role = e["role"]
        term = e["term"]
        if role == "ai_method":
            ai_term_to_group[term] = e["parent_group"] or "other_ai"
        elif role == "physics_target":
            canon = (e.get("canonical") or term).strip().lower()
            phys_term_to_canon[term] = canon
            sr = float(e.get("surge_ratio") or 0.0)
            if sr > phys_canon_surge.get(canon, 0.0):
                phys_canon_surge[canon] = sr

    df = pd.read_parquet(PARQUET_PATH)
    quarters = sorted(df["quarter"].dropna().unique().tolist())

    # Flow counters per quarter
    flow: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    # Physics whitespace counters (recent 2y, all primary cond-mat + inbound cs->cond-mat)
    phys_stats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    totals = defaultdict(int)

    for row in df.itertuples(index=False):
        q = row.quarter
        pcat = str(row.primary_category or "")
        cats = list(row.categories) if row.categories is not None else []
        is_prim_cm = bool(row.is_primary_condmat)
        has_cs = bool(row.has_cs_crosslist)
        is_prim_cs = pcat.startswith("cs.")
        cm_cats = [c for c in cats if str(c).startswith("cond-mat")]
        is_dis_nn_only = (pcat == "cond-mat.dis-nn") or (not is_prim_cm and cm_cats == ["cond-mat.dis-nn"])

        is_outbound = is_prim_cm and has_cs and (pcat != "cond-mat.dis-nn")
        is_outbound_disnn = is_prim_cm and has_cs and (pcat == "cond-mat.dis-nn")
        is_inbound = is_prim_cs and bool(cm_cats) and (not is_dis_nn_only)
        is_inbound_disnn = is_prim_cs and is_dis_nn_only

        if is_outbound:
            totals["outbound_excl_disnn"] += 1
        if is_outbound_disnn:
            totals["outbound_disnn"] += 1
        if is_inbound:
            totals["inbound_excl_disnn"] += 1
        if is_inbound_disnn:
            totals["inbound_disnn"] += 1

        need_ngrams = is_outbound or is_inbound or (is_prim_cm and q in RECENT_QUARTERS)
        if not need_ngrams:
            continue

        ngrams = extract_doc_ngrams(f"{row.title or ''} {row.abstract or ''}", 1, 3)
        matched_ai_groups = {ai_term_to_group[ng] for ng in ngrams if ng in ai_term_to_group}
        is_ai = bool(matched_ai_groups)

        if is_outbound:
            d = flow[(q, "outbound_condmat_to_cs")]
            d["papers"] += 1
            if is_ai:
                d["ai_papers"] += 1
            for g in SPEC_GROUPS:
                if g in matched_ai_groups:
                    d[g] += 1
        elif is_inbound:
            d = flow[(q, "inbound_cs_to_condmat")]
            d["papers"] += 1
            if is_ai:
                d["ai_papers"] += 1
            for g in SPEC_GROUPS:
                if g in matched_ai_groups:
                    d[g] += 1

        if is_prim_cm and q in RECENT_QUARTERS:
            matched_canons = {phys_term_to_canon[ng] for ng in ngrams if ng in phys_term_to_canon}
            for canon in matched_canons:
                ps = phys_stats[canon]
                ps["recent_2y_papers"] += 1
                if is_ai:
                    ps["ai_papers"] += 1
                if has_cs:
                    ps["cs_crosslist_papers"] += 1
                for g in SPEC_GROUPS:
                    if g in matched_ai_groups:
                        ps[g] += 1

    # Write flow CSV
    flow_rows = []
    for q in quarters:
        for direction in ("outbound_condmat_to_cs", "inbound_cs_to_condmat"):
            d = flow[(q, direction)]
            p_cnt = d.get("papers", 0)
            ai_cnt = d.get("ai_papers", 0)
            row_out = {
                "quarter": q,
                "direction": direction,
                "papers": p_cnt,
                "ai_papers": ai_cnt,
                "ai_rate_pct": round(ai_cnt / p_cnt * 100, 2) if p_cnt else 0.0,
            }
            for g in SPEC_GROUPS:
                row_out[g] = d.get(g, 0)
            flow_rows.append(row_out)
    pd.DataFrame(flow_rows).to_csv(OUT_FLOW_CSV, index=False)

    # Select top 30 informative physics topics (exclude overly generic words if any, keep high-signal physics targets)
    skip_generic = {
        "magnetic", "quantum", "materials", "crystal", "electrons", "spin", "phase", "phase transition",
        "temperature", "field", "lattice", "surface", "structure", "energy", "states", "systems",
        "dynamics", "transport", "conductivity", "band", "optical", "electronic", "properties",
        "interactions", "coupling", "films", "thin films", "nanoparticles", "alloys", "metals",
        "oxides", "semiconductors", "insulators", "polymers", "liquids", "glasses", "defects",
        "phonons", "electrons", "fermions", "bosons", "models", "dft", "density functional theory",
        "first-principles", "monte carlo", "molecular dynamics", "md", "simulation", "experiments",
    }
    ranked_phys = sorted(
        (
            (canon, st)
            for canon, st in phys_stats.items()
            if st["recent_2y_papers"] >= 80 and canon not in skip_generic
        ),
        key=lambda kv: (-kv[1]["recent_2y_papers"], -phys_canon_surge.get(kv[0], 0.0)),
    )[:30]

    # Ensure key benchmark topics are included even if below top-30 volume
    must_include = {"altermagnetism", "bilayer nickelates", "batteries", "superconductivity", "graphene", "2d materials", "topology"}
    included_keys = {k for k, _ in ranked_phys}
    for mk in sorted(must_include):
        if mk in phys_stats and mk not in included_keys:
            ranked_phys.append((mk, phys_stats[mk]))

    ws_rows = []
    for canon, st in ranked_phys:
        tot = st["recent_2y_papers"]
        ai = st["ai_papers"]
        cs = st["cs_crosslist_papers"]
        ws_rows.append({
            "canonical": canon,
            "recent_2y_papers": tot,
            "max_surge_ratio": round(phys_canon_surge.get(canon, 0.0), 2),
            "ai_papers": ai,
            "ai_rate_pct": round(ai / tot * 100, 2) if tot else 0.0,
            "cs_crosslist_papers": cs,
            "cs_crosslist_pct": round(cs / tot * 100, 2) if tot else 0.0,
            **{g: st.get(g, 0) for g in SPEC_GROUPS},
        })
    ws_df = pd.DataFrame(ws_rows).sort_values(by=["ai_rate_pct", "recent_2y_papers"], ascending=[False, False])
    ws_df.to_csv(OUT_WHITESPACE_CSV, index=False)

    # Summary stats for quick verification
    flow_df = pd.DataFrame(flow_rows)
    in_recent = flow_df[(flow_df["direction"] == "inbound_cs_to_condmat") & (flow_df["quarter"].isin(RECENT_QUARTERS))]
    out_recent = flow_df[(flow_df["direction"] == "outbound_condmat_to_cs") & (flow_df["quarter"].isin(RECENT_QUARTERS))]

    summary = {
        "totals_10y": dict(totals),
        "recent_2y_inbound_excl_disnn": {
            "papers": int(in_recent["papers"].sum()),
            "ai_papers": int(in_recent["ai_papers"].sum()),
            **{g: int(in_recent[g].sum()) for g in SPEC_GROUPS},
        },
        "recent_2y_outbound_excl_disnn": {
            "papers": int(out_recent["papers"].sum()),
            "ai_papers": int(out_recent["ai_papers"].sum()),
            **{g: int(out_recent[g].sum()) for g in SPEC_GROUPS},
        },
        "whitespace_topics_count": len(ws_df),
    }
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
