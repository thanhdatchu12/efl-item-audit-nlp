"""Generate publication-grade 300-DPI figures for efl-item-audit-nlp."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {"human": "#2B5B84", "ai_assisted": "#D96B27"}
LABELS = {"human": "Human-authored (n=77)", "ai_assisted": "AI-assisted (n=77)"}


def make_fig1(df: pd.DataFrame, out_path: Path) -> None:
    """2x2 distribution comparison of key linguistic features."""
    metrics = [
        ("avg_word_length", "Mean Word Length (characters)", "p < 0.001, r = 0.61"),
        ("long_word_ratio", "Long-Word Ratio (>= 7 chars)", "p < 0.001, r = 0.56"),
        ("stem_word_count", "Stem Word Count (tokens)", "p = 0.007, r = -0.25"),
        ("content_word_ratio", "Content-Word Ratio", "p < 0.001, r = 0.34"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), dpi=300)
    for ax, (col, title, stat_txt) in zip(axes.flat, metrics):
        sns.boxplot(
            data=df,
            x="source_type",
            y=col,
            hue="source_type",
            order=["human", "ai_assisted"],
            palette=PALETTE,
            width=0.45,
            legend=False,
            showfliers=False,
            ax=ax,
        )
        sns.stripplot(
            data=df,
            x="source_type",
            y=col,
            order=["human", "ai_assisted"],
            color="#222222",
            alpha=0.35,
            size=3.5,
            jitter=0.15,
            ax=ax,
        )
        ax.set_title(f"{title}\n({stat_txt})", fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Human-authored", "AI-assisted"], fontsize=9.5)

    fig.suptitle(
        "Linguistic Feature Profiles: Human-Authored vs. AI-Assisted EFL Items (N = 154)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(df: pd.DataFrame, out_path: Path) -> None:
    """Distractor balance: key-vs-distractor length ratio & option length CV."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=300)

    # Panel A: Key vs distractor length ratio
    for src, color in PALETTE.items():
        sub = df[df["source_type"] == src]["key_vs_distractor_len_ratio"].dropna()
        sns.kdeplot(sub, fill=True, alpha=0.28, linewidth=2, color=color, label=LABELS[src], ax=axes[0])
    axes[0].axvline(1.0, color="#444444", linestyle="--", linewidth=1.2, label="Equal length (ratio = 1.0)")
    axes[0].set_title("Key-to-Distractor Length Ratio\n(p = 0.015, r = 0.23)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Correct Option Length / Mean Distractor Length")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=True, fontsize=8.5)

    # Panel B: Option length coefficient of variation
    sns.violinplot(
        data=df,
        x="source_type",
        y="opt_len_cv",
        hue="source_type",
        order=["human", "ai_assisted"],
        palette=PALETTE,
        legend=False,
        inner="quartile",
        ax=axes[1],
    )
    axes[1].set_title("Option Length Variability (CV)\n(p < 0.001, r = -0.52)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Coefficient of Variation (SD / Mean)")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Human-authored", "AI-assisted"], fontsize=9.5)

    fig.suptitle(
        "MCQ Option & Distractor Balance Analysis (N = 154)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(summary: dict, out_path: Path) -> None:
    """Grouped bar chart of failure-mode prevalence across blind audit consensus."""
    prev = pd.DataFrame(summary["reliability_audit"]["prevalence_by_source_consensus"])
    mode_labels = {
        "obvious_distractor": "Obvious\nDistractor",
        "uniform_ai_phrasing": "Uniform AI\nPhrasing",
        "multiple_valid_keys": "Multiple\nValid Keys",
        "misaligned_difficulty": "Misaligned\nDifficulty",
    }
    prev["label"] = prev["failure_mode"].map(mode_labels)

    x = np.arange(len(prev))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=300)

    bars_h = ax.bar(x - width / 2, prev["human_pct"], width, label="Human-authored (n=25)", color=PALETTE["human"])
    bars_a = ax.bar(x + width / 2, prev["ai_assisted_pct"], width, label="AI-assisted (n=25)", color=PALETTE["ai_assisted"])

    for bars in (bars_h, bars_a):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    mean_k = summary["reliability_audit"]["mean_cohen_kappa"]
    ax.set_ylabel("Consensus Prevalence (%)")
    ax.set_ylim(0, 92)
    ax.set_xticks(x)
    ax.set_xticklabels(prev["label"], fontsize=10)
    ax.set_title(
        f"Audit Failure-Mode Prevalence (LLM-as-a-Judge 2-Pass Consensus, n = 50; Mean Kappa = {mean_k:.2f})",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, fontsize=9.5)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    df = pd.read_csv(root / "data" / "processed" / "items_features.csv")
    with open(root / "data" / "processed" / "audit_summary.json", encoding="utf-8") as f:
        summary = json.load(f)

    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_fig1(df, fig_dir / "fig1_feature_distributions.png")
    make_fig2(df, fig_dir / "fig2_distractor_length_balance.png")
    make_fig3(summary, fig_dir / "fig3_failure_modes_comparison.png")
    print("Generated 3 figures (300 DPI) in figures/")


if __name__ == "__main__":
    main()
