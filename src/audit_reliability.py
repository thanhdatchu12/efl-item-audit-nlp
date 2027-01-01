"""Statistical comparison (Mann-Whitney U) and reliability audit (Cohen's Kappa).

Compares human-authored and AI-assisted EFL items across extracted linguistic
features, evaluates LLM-as-a-Judge test-retest reliability across two blind
passes, and provides an extensible ``compute_fleiss_kappa`` helper for Phase 2
multi-rater human teacher annotation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

FEATURE_COLS = [
    "stem_word_count",
    "avg_word_length",
    "type_token_ratio",
    "content_word_ratio",
    "long_word_ratio",
    "clause_complexity_proxy",
    "epistemic_marker_count",
    "opt_len_mean",
    "opt_len_cv",
    "key_vs_distractor_len_ratio",
]

FAILURE_MODES = [
    "obvious_distractor",
    "uniform_ai_phrasing",
    "multiple_valid_keys",
    "misaligned_difficulty",
]


def cohen_kappa_binary(y1: np.ndarray, y2: np.ndarray) -> float:
    """Compute unweighted Cohen's Kappa for two binary annotation vectors."""
    y1 = np.asarray(y1, dtype=int)
    y2 = np.asarray(y2, dtype=int)
    n = len(y1)
    if n == 0:
        return float("nan")
    po = float(np.mean(y1 == y2))
    p1_pos = float(np.mean(y1 == 1))
    p2_pos = float(np.mean(y2 == 1))
    pe = p1_pos * p2_pos + (1.0 - p1_pos) * (1.0 - p2_pos)
    if np.isclose(1.0 - pe, 0.0):
        return 1.0 if np.isclose(po, 1.0) else 0.0
    return (po - pe) / (1.0 - pe)


def compute_fleiss_kappa(ratings_matrix: np.ndarray) -> float:
    """Compute Fleiss' Kappa for an (n_items x n_categories) count matrix.

    Designed for Phase 2 multi-rater expansion when multiple EFL teachers
    independently audit the same item sample.
    """
    mat = np.asarray(ratings_matrix, dtype=float)
    n_items, _ = mat.shape
    n_raters = float(mat[0].sum())
    if n_items == 0 or n_raters <= 1:
        return float("nan")
    p_j = mat.sum(axis=0) / (n_items * n_raters)
    p_i = (np.sum(mat ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1.0))
    p_bar = float(np.mean(p_i))
    p_e = float(np.sum(p_j ** 2))
    if np.isclose(1.0 - p_e, 0.0):
        return 1.0
    return (p_bar - p_e) / (1.0 - p_e)


def run_mann_whitney(df: pd.DataFrame) -> pd.DataFrame:
    """Run two-sided Mann-Whitney U tests between human and AI-assisted items."""
    human = df[df["source_type"] == "human"]
    ai = df[df["source_type"] == "ai_assisted"]
    rows: List[Dict[str, object]] = []

    for col in FEATURE_COLS:
        if col not in df.columns:
            continue
        x = human[col].dropna().to_numpy()
        y = ai[col].dropna().to_numpy()
        res = mannwhitneyu(x, y, alternative="two-sided")
        n1, n2 = len(x), len(y)
        # Rank-biserial correlation: r = 1 - (2U)/(n1*n2)
        r_rb = 1.0 - (2.0 * res.statistic) / (n1 * n2)
        rows.append({
            "feature": col,
            "human_median": round(float(np.median(x)), 4),
            "human_iqr": round(float(np.percentile(x, 75) - np.percentile(x, 25)), 4),
            "ai_median": round(float(np.median(y)), 4),
            "ai_iqr": round(float(np.percentile(y, 75) - np.percentile(y, 25)), 4),
            "u_statistic": round(float(res.statistic), 2),
            "p_value": round(float(res.pvalue), 6),
            "rank_biserial_r": round(float(r_rb), 4),
        })
    return pd.DataFrame(rows)


def run_audit_reliability(root: Path, items_df: pd.DataFrame) -> Dict[str, object]:
    """Align Pass 1 and Pass 2 blind LLM-as-a-Judge sheets and compute Kappa."""
    p1_path = root / "data" / "processed" / "llm_judge_pass1.csv"
    p2_path = root / "data" / "processed" / "llm_judge_pass2.csv"
    p1 = pd.read_csv(p1_path)
    p2 = pd.read_csv(p2_path)

    merged = (
        p1[["item_id"] + FAILURE_MODES]
        .merge(p2[["item_id"] + FAILURE_MODES], on="item_id", suffixes=("_p1", "_p2"))
        .merge(items_df[["item_id", "source_type", "item_type"]], on="item_id", how="left")
    )

    kappa_table = []
    prevalence_table = []

    for mode in FAILURE_MODES:
        y1 = merged[f"{mode}_p1"].to_numpy(dtype=int)
        y2 = merged[f"{mode}_p2"].to_numpy(dtype=int)
        kappa = cohen_kappa_binary(y1, y2)
        agree_pct = float(np.mean(y1 == y2) * 100.0)
        kappa_table.append({
            "failure_mode": mode,
            "cohen_kappa": round(float(kappa), 4),
            "exact_agreement_pct": round(agree_pct, 2),
            "pass1_flagged": int(y1.sum()),
            "pass2_flagged": int(y2.sum()),
        })

        # Conservative consensus: item flagged in both blind passes
        consensus = ((y1 == 1) & (y2 == 1)).astype(int)
        merged[f"{mode}_consensus"] = consensus

        h_sub = merged[merged["source_type"] == "human"][f"{mode}_consensus"]
        a_sub = merged[merged["source_type"] == "ai_assisted"][f"{mode}_consensus"]
        prevalence_table.append({
            "failure_mode": mode,
            "human_count": int(h_sub.sum()),
            "human_pct": round(float(h_sub.mean() * 100.0), 2),
            "ai_assisted_count": int(a_sub.sum()),
            "ai_assisted_pct": round(float(a_sub.mean() * 100.0), 2),
        })

    mean_kappa = round(float(np.mean([r["cohen_kappa"] for r in kappa_table])), 4)
    mean_agree = round(float(np.mean([r["exact_agreement_pct"] for r in kappa_table])), 2)

    return {
        "audit_protocol": "LLM-as-a-Judge Test-Retest Blind Audit (2 independent shuffled passes)",
        "n_audited_items": int(len(merged)),
        "n_human_audited": int((merged["source_type"] == "human").sum()),
        "n_ai_audited": int((merged["source_type"] == "ai_assisted").sum()),
        "mean_cohen_kappa": mean_kappa,
        "mean_exact_agreement_pct": mean_agree,
        "kappa_by_mode": kappa_table,
        "prevalence_by_source_consensus": prevalence_table,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    feat_df = pd.read_csv(root / "data" / "processed" / "items_features.csv")

    mw_df = run_mann_whitney(feat_df)
    mw_df.to_csv(root / "data" / "processed" / "mann_whitney_results.csv", index=False)

    audit_summary = run_audit_reliability(root, feat_df)
    summary_payload = {
        "dataset": {
            "total_items": int(len(feat_df)),
            "human_items": int((feat_df["source_type"] == "human").sum()),
            "ai_assisted_items": int((feat_df["source_type"] == "ai_assisted").sum()),
        },
        "mann_whitney_u": mw_df.to_dict(orient="records"),
        "reliability_audit": audit_summary,
    }

    out_json = root / "data" / "processed" / "audit_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    print("Saved Mann-Whitney U table -> data/processed/mann_whitney_results.csv")
    print("Saved Audit Summary -> data/processed/audit_summary.json")
    print(f"Mean LLM-as-a-Judge Test-Retest Cohen's Kappa: {audit_summary['mean_cohen_kappa']:.4f} "
          f"(Mean Agreement: {audit_summary['mean_exact_agreement_pct']:.2f}%)")


if __name__ == "__main__":
    main()
