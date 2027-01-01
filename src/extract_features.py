"""Extract linguistic and distractor-balance features from cleaned EFL MCQ items.

Outputs ``data/processed/items_features.csv`` for statistical comparison between
human-authored and AI-assisted secondary EFL assessment items.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

# Closed-class English function words used for content-word ratio calculation
FUNCTION_WORDS = {
    "a", "an", "the", "and", "or", "but", "nor", "for", "yet", "so",
    "in", "on", "at", "to", "from", "by", "with", "about", "against",
    "between", "into", "through", "during", "before", "after", "above",
    "below", "of", "off", "over", "under", "up", "down", "out", "as",
    "i", "me", "my", "mine", "you", "your", "yours", "he", "him", "his",
    "she", "her", "hers", "it", "its", "we", "us", "our", "ours",
    "they", "them", "their", "theirs", "this", "that", "these", "those",
    "who", "whom", "whose", "which", "what", "where", "when", "why", "how",
    "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "not", "no", "if", "unless", "until", "while", "although", "though",
    "because", "since", "than", "then", "there", "here", "all", "any",
    "both", "each", "either", "every", "some", "such", "many", "much",
    "more", "most", "other", "another", "one", "own", "same", "too", "very",
}

# Lexicon of epistemic stance markers (hedging, certainty, and evidentiality)
EPISTEMIC_MARKERS = {
    "might", "may", "could", "must", "should", "would",
    "likely", "unlikely", "probably", "possibly", "perhaps", "maybe",
    "certainly", "definitely", "clearly", "obviously", "apparently",
    "evidently", "presumably", "supposedly", "arguably", "frankly",
    "vaguely", "seem", "seems", "seemed", "appear", "appears", "appeared",
    "suggest", "suggests", "suggested", "believe", "believed", "doubt",
    "suspect", "suspected", "afraid", "sure", "certain", "tend", "tends",
    "tended", "usually", "frequently", "rarely", "seldom", "hardly",
}

SUBORDINATORS = {
    "although", "though", "whereas", "while", "unless", "until", "because",
    "since", "before", "after", "whether", "lest", "that", "which", "who",
    "whom", "whose", "where", "when", "if",
}


def tokenise_alpha(text: str) -> List[str]:
    """Return lowercased alphabetic word tokens from text, ignoring blanks."""
    cleaned = re.sub(r"_+", " ", str(text))
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", cleaned.lower())


def extract_row_features(row: pd.Series) -> Dict[str, float]:
    """Compute lexical, syntactic-proxy, epistemic, and distractor metrics."""
    stem = str(row["stem"])
    tokens = tokenise_alpha(stem)
    n_tokens = len(tokens)
    stem_clean = re.sub(r"_+", "", stem).strip()

    char_count = len(stem_clean)
    avg_word_len = float(np.mean([len(t) for t in tokens])) if n_tokens else 0.0
    ttr = len(set(tokens)) / n_tokens if n_tokens else 0.0
    content_tokens = [t for t in tokens if t not in FUNCTION_WORDS]
    content_ratio = len(content_tokens) / n_tokens if n_tokens else 0.0
    long_word_ratio = sum(1 for t in tokens if len(t) >= 7) / n_tokens if n_tokens else 0.0

    # Clause complexity proxy: subordinators + internal clause punctuation
    sub_count = sum(1 for t in tokens if t in SUBORDINATORS)
    punct_clauses = len(re.findall(r"[,;:]", stem_clean))
    clause_complexity = 1 + sub_count + punct_clauses

    epistemic_count = sum(1 for t in tokens if t in EPISTEMIC_MARKERS)

    # MCQ distractor balance features
    opt_map = {
        "A": str(row.get("option_a", "")).strip(),
        "B": str(row.get("option_b", "")).strip(),
        "C": str(row.get("option_c", "")).strip(),
        "D": str(row.get("option_d", "")).strip(),
    }
    opt_lens = [len(v) for v in opt_map.values() if v]
    opt_len_mean = float(np.mean(opt_lens)) if opt_lens else np.nan
    opt_len_std = float(np.std(opt_lens, ddof=1)) if len(opt_lens) > 1 else 0.0
    opt_len_cv = (opt_len_std / opt_len_mean) if opt_len_mean and opt_len_mean > 0 else 0.0

    key = str(row.get("answer_key", "")).strip().upper()
    if key in opt_map and opt_map[key]:
        key_len = len(opt_map[key])
        dist_lens = [len(v) for k, v in opt_map.items() if k != key and v]
        mean_dist_len = float(np.mean(dist_lens)) if dist_lens else np.nan
        key_vs_dist_ratio = key_len / mean_dist_len if mean_dist_len and mean_dist_len > 0 else np.nan
    else:
        key_vs_dist_ratio = np.nan

    # Lexical overlap between stem and each option (surface clue check)
    stem_set = set(tokens)
    overlaps = []
    for opt_text in opt_map.values():
        opt_tokens = set(tokenise_alpha(opt_text))
        if opt_tokens and stem_set:
            overlaps.append(len(opt_tokens & stem_set) / len(opt_tokens))
        else:
            overlaps.append(0.0)
    max_overlap = max(overlaps) if overlaps else 0.0

    return {
        "stem_word_count": n_tokens,
        "stem_char_count": char_count,
        "avg_word_length": round(avg_word_len, 4),
        "type_token_ratio": round(ttr, 4),
        "content_word_ratio": round(content_ratio, 4),
        "long_word_ratio": round(long_word_ratio, 4),
        "clause_complexity_proxy": clause_complexity,
        "epistemic_marker_count": epistemic_count,
        "opt_len_mean": round(opt_len_mean, 4) if not math.isnan(opt_len_mean) else np.nan,
        "opt_len_std": round(opt_len_std, 4),
        "opt_len_cv": round(opt_len_cv, 4),
        "key_vs_distractor_len_ratio": round(key_vs_dist_ratio, 4) if not math.isnan(key_vs_dist_ratio) else np.nan,
        "max_opt_stem_lexical_overlap": round(max_overlap, 4),
    }


def maybe_add_spacy_features(df: pd.DataFrame) -> pd.DataFrame:
    """Optionally enrich with spaCy dependency distance and POS ratios if installed."""
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
    except Exception:
        return df

    dep_dists, noun_ratios, verb_ratios, adj_ratios = [], [], [], []
    for stem in df["stem"].astype(str):
        doc = nlp(re.sub(r"_+", "blank", stem))
        toks = [t for t in doc if not t.is_space and not t.is_punct]
        n = len(toks)
        if n == 0:
            dep_dists.append(0.0)
            noun_ratios.append(0.0)
            verb_ratios.append(0.0)
            adj_ratios.append(0.0)
            continue
        dists = [abs(t.i - t.head.i) for t in toks if t.head != t]
        dep_dists.append(round(float(np.mean(dists)) if dists else 0.0, 4))
        noun_ratios.append(round(sum(1 for t in toks if t.pos_ == "NOUN") / n, 4))
        verb_ratios.append(round(sum(1 for t in toks if t.pos_ == "VERB") / n, 4))
        adj_ratios.append(round(sum(1 for t in toks if t.pos_ == "ADJ") / n, 4))

    df["mean_dep_distance"] = dep_dists
    df["noun_ratio"] = noun_ratios
    df["verb_ratio"] = verb_ratios
    df["adj_ratio"] = adj_ratios
    return df


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    in_path = root / "data" / "processed" / "items_clean.csv"
    out_path = root / "data" / "processed" / "items_features.csv"

    df = pd.read_csv(in_path)
    feat_rows = [extract_row_features(row) for _, row in df.iterrows()]
    feat_df = pd.DataFrame(feat_rows)
    full_df = pd.concat([df, feat_df], axis=1)
    full_df = maybe_add_spacy_features(full_df)
    full_df.to_csv(out_path, index=False)
    print(f"Extracted {feat_df.shape[1]} linguistic features for {len(full_df)} items -> {out_path}")


if __name__ == "__main__":
    main()
