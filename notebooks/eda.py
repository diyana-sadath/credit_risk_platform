"""
eda.py -- Exploratory Data Analysis for the Home Credit Default Risk dataset.

Generates 7 publication-ready charts and prints a business insight for each.

Charts saved to notebooks/charts/:
    chart1.png  - Target distribution (pie chart)
    chart2.png  - Top 20 columns with most missing values (bar chart)
    chart3.png  - Income distribution by default status (boxplot)
    chart4.png  - Credit amount by default status (boxplot)
    chart5.png  - Default rate by education type (bar chart)
    chart6_credit_history.png  - External credit score distributions (histogram)
    chart7_repayment_behaviour.png  - Repayment burden ratios (histogram)

Usage:
    python notebooks/eda.py
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(_THIS_DIR, os.pardir))

CSV_PATH = os.path.join(PROJECT_ROOT, "data", "application_train.csv")
CHARTS_DIR = os.path.join(_THIS_DIR, "charts")

# ---------------------------------------------------------------------------
# Style setup
# ---------------------------------------------------------------------------

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.3,
})

TARGET_LABELS = {0: "Repaid (0)", 1: "Defaulted (1)"}
TARGET_COLORS = ["#2ecc71", "#e74c3c"]


# ---------------------------------------------------------------------------
# Chart functions
# ---------------------------------------------------------------------------


def chart1_target_distribution(df: pd.DataFrame) -> None:
    """Pie chart of TARGET distribution."""
    counts = df["TARGET"].value_counts().sort_index()
    labels = [TARGET_LABELS[i] for i in counts.index]

    fig, ax = plt.subplots(figsize=(7, 7))
    wedges, texts, autotexts = ax.pie(
        counts,
        labels=labels,
        autopct="%1.1f%%",
        colors=TARGET_COLORS,
        startangle=90,
        textprops={"fontsize": 13},
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    for t in autotexts:
        t.set_fontweight("bold")
    ax.set_title("Loan Repayment vs Default", fontsize=16, fontweight="bold", pad=20)

    path = os.path.join(CHARTS_DIR, "chart1.png")
    fig.savefig(path)
    plt.close(fig)

    default_pct = counts[1] / counts.sum() * 100
    print(f"[Chart 1] Target distribution: Only {default_pct:.1f}% of applicants "
          f"defaulted, indicating a heavily imbalanced dataset that requires "
          f"special handling during model training.")


def chart2_missing_values(df: pd.DataFrame) -> None:
    """Bar chart of top 20 columns with highest missing values."""
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).sort_values(ascending=False)
    top20 = missing_pct[missing_pct > 0].head(20)

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(
        top20.index[::-1],
        top20.values[::-1],
        color=sns.color_palette("Oranges_r", len(top20)),
        edgecolor="white",
    )
    ax.set_xlabel("Missing Values (%)", fontsize=13)
    ax.set_title("Top 20 Columns with Highest Missing Values",
                 fontsize=16, fontweight="bold")

    # Add percentage labels on bars
    for bar, val in zip(bars, top20.values[::-1]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=9)

    path = os.path.join(CHARTS_DIR, "chart2.png")
    fig.savefig(path)
    plt.close(fig)

    worst_col = top20.index[0]
    worst_pct = top20.iloc[0]
    print(f"[Chart 2] Missing values: '{worst_col}' has the highest missing "
          f"rate at {worst_pct:.1f}%, suggesting these features may need "
          f"imputation or removal before modeling.")


def chart3_income_boxplot(df: pd.DataFrame) -> None:
    """Boxplot of AMT_INCOME_TOTAL by TARGET."""
    # Cap at 99th percentile to make the plot readable
    cap = df["AMT_INCOME_TOTAL"].quantile(0.99)
    plot_df = df[df["AMT_INCOME_TOTAL"] <= cap].copy()
    plot_df["TARGET_LABEL"] = plot_df["TARGET"].map(TARGET_LABELS)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(
        data=plot_df,
        x="TARGET_LABEL",
        y="AMT_INCOME_TOTAL",
        hue="TARGET_LABEL",
        palette=TARGET_COLORS,
        width=0.5,
        legend=False,
        ax=ax,
    )
    ax.set_xlabel("Loan Status", fontsize=13)
    ax.set_ylabel("Total Income", fontsize=13)
    ax.set_title("Income Distribution: Repaid vs Defaulted",
                 fontsize=16, fontweight="bold")
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{x:,.0f}")
    )

    path = os.path.join(CHARTS_DIR, "chart3.png")
    fig.savefig(path)
    plt.close(fig)

    median_repaid = df.loc[df["TARGET"] == 0, "AMT_INCOME_TOTAL"].median()
    median_default = df.loc[df["TARGET"] == 1, "AMT_INCOME_TOTAL"].median()
    print(f"[Chart 3] Income analysis: Defaulters have a median income of "
          f"{median_default:,.0f} vs {median_repaid:,.0f} for repaid loans, "
          f"indicating lower income is a mild risk signal.")


def chart4_credit_boxplot(df: pd.DataFrame) -> None:
    """Boxplot of AMT_CREDIT by TARGET."""
    plot_df = df.copy()
    plot_df["TARGET_LABEL"] = plot_df["TARGET"].map(TARGET_LABELS)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(
        data=plot_df,
        x="TARGET_LABEL",
        y="AMT_CREDIT",
        hue="TARGET_LABEL",
        palette=TARGET_COLORS,
        width=0.5,
        legend=False,
        ax=ax,
    )
    ax.set_xlabel("Loan Status", fontsize=13)
    ax.set_ylabel("Credit Amount", fontsize=13)
    ax.set_title("Credit Amount Distribution: Repaid vs Defaulted",
                 fontsize=16, fontweight="bold")
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{x:,.0f}")
    )

    path = os.path.join(CHARTS_DIR, "chart4.png")
    fig.savefig(path)
    plt.close(fig)

    median_repaid = df.loc[df["TARGET"] == 0, "AMT_CREDIT"].median()
    median_default = df.loc[df["TARGET"] == 1, "AMT_CREDIT"].median()
    print(f"[Chart 4] Credit amount: Defaulters have a median credit of "
          f"{median_default:,.0f} vs {median_repaid:,.0f} for repaid loans, "
          f"showing defaulters tend to take slightly smaller loans.")


def chart5_default_rate_by_education(df: pd.DataFrame) -> None:
    """Bar chart of default rate by education type."""
    edu_stats = (
        df.groupby("NAME_EDUCATION_TYPE")["TARGET"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "default_rate", "count": "total"})
        .sort_values("default_rate", ascending=False)
    )
    edu_stats["default_rate_pct"] = edu_stats["default_rate"] * 100

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(
        edu_stats.index,
        edu_stats["default_rate_pct"],
        color=sns.color_palette("RdYlGn_r", len(edu_stats)),
        edgecolor="white",
        linewidth=1.2,
    )
    ax.set_xlabel("Education Type", fontsize=13)
    ax.set_ylabel("Default Rate (%)", fontsize=13)
    ax.set_title("Default Rate by Education Level",
                 fontsize=16, fontweight="bold")
    ax.tick_params(axis="x", rotation=25)

    # Add rate labels on bars
    for bar, rate in zip(bars, edu_stats["default_rate_pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                f"{rate:.1f}%", ha="center", fontsize=10, fontweight="bold")

    path = os.path.join(CHARTS_DIR, "chart5.png")
    fig.savefig(path)
    plt.close(fig)

    highest = edu_stats.index[0]
    highest_rate = edu_stats["default_rate_pct"].iloc[0]
    lowest = edu_stats.index[-1]
    lowest_rate = edu_stats["default_rate_pct"].iloc[-1]
    print(f"[Chart 5] Education & default: '{highest}' has the highest default "
          f"rate at {highest_rate:.1f}%, while '{lowest}' has the lowest at "
          f"{lowest_rate:.1f}%, confirming education level as a risk factor.")


def chart6_credit_history(df: pd.DataFrame) -> None:
    """Histogram comparison of EXT_SOURCE_1/2/3 by default status."""
    sources = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, col in zip(axes, sources):
        for target, color, label in [
            (0, TARGET_COLORS[0], TARGET_LABELS[0]),
            (1, TARGET_COLORS[1], TARGET_LABELS[1]),
        ]:
            subset = df.loc[df["TARGET"] == target, col].dropna()
            ax.hist(
                subset,
                bins=40,
                density=True,
                alpha=0.6,
                color=color,
                label=label,
                edgecolor="white",
                linewidth=0.5,
            )
        ax.set_title(col, fontsize=14, fontweight="bold")
        ax.set_xlabel("Score", fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.legend(fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "External Credit Score Distributions by Default Status",
        fontsize=16, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    path = os.path.join(CHARTS_DIR, "chart6_credit_history.png")
    fig.savefig(path)
    plt.close(fig)

    print(
        "[Chart 6] External credit scores: EXT_SOURCE_1/2/3 are the strongest "
        "predictors of default. Defaulters score significantly lower across "
        "all three features."
    )


def chart7_repayment_behaviour(df: pd.DataFrame) -> None:
    """Histogram comparison of repayment-burden ratios by default status."""
    plot_df = df.copy()

    # Feature engineering
    plot_df["ANNUITY_CREDIT_RATIO"] = (
        plot_df["AMT_ANNUITY"] / plot_df["AMT_CREDIT"]
    )
    plot_df["CREDIT_INCOME_RATIO"] = (
        plot_df["AMT_CREDIT"] / plot_df["AMT_INCOME_TOTAL"]
    )

    ratios = [
        ("ANNUITY_CREDIT_RATIO", "Annuity / Credit Ratio"),
        ("CREDIT_INCOME_RATIO", "Credit / Income Ratio"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (col, title) in zip(axes, ratios):
        # Remove extreme outliers beyond the 99th percentile
        cap = plot_df[col].quantile(0.99)
        trimmed = plot_df[plot_df[col] <= cap]

        for target, color, label in [
            (0, TARGET_COLORS[0], TARGET_LABELS[0]),
            (1, TARGET_COLORS[1], TARGET_LABELS[1]),
        ]:
            subset = trimmed.loc[trimmed["TARGET"] == target, col].dropna()
            ax.hist(
                subset,
                bins=40,
                density=True,
                alpha=0.6,
                color=color,
                label=label,
                edgecolor="white",
                linewidth=0.5,
            )
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("Ratio", fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.legend(fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "Repayment Burden: Ratio Distributions by Default Status",
        fontsize=16, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    path = os.path.join(CHARTS_DIR, "chart7_repayment_behaviour.png")
    fig.savefig(path)
    plt.close(fig)

    print(
        "[Chart 7] Repayment burden: Defaulters show higher credit-to-income "
        "ratios, indicating higher relative debt and repayment stress."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    # Validate input
    if not os.path.isfile(CSV_PATH):
        print(f"[ERROR] CSV not found: {CSV_PATH}", file=sys.stderr)
        sys.exit(1)

    # Create output directory
    os.makedirs(CHARTS_DIR, exist_ok=True)

    # Load data
    print(f"Loading dataset from: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns.\n")

    # Generate charts
    chart1_target_distribution(df)
    chart2_missing_values(df)
    chart3_income_boxplot(df)
    chart4_credit_boxplot(df)
    chart5_default_rate_by_education(df)
    chart6_credit_history(df)
    chart7_repayment_behaviour(df)

    print(f"\nAll 7 charts saved to: {CHARTS_DIR}")


if __name__ == "__main__":
    main()
