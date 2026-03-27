from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from preprocess import NUMERIC_COLUMNS, TARGET_COLUMN

BASE_DIR = Path(__file__).resolve().parent
PLOT_DIR = BASE_DIR / "static" / "generated"

sns.set_theme(style="whitegrid", context="talk")


def _save_figure(figure: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Charts are stored as static assets so the notebook can render them directly.
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def create_age_distribution_plot(dataframe: pd.DataFrame) -> str:
    figure, axis = plt.subplots(figsize=(10, 5.5))
    sns.histplot(
        dataframe[TARGET_COLUMN],
        bins=24,
        kde=True,
        color="#0f766e",
        edgecolor="#dff7f3",
        ax=axis,
    )
    axis.set_title("Distribution of estimated age")
    axis.set_xlabel("Age (Rings + 1.5)")
    axis.set_ylabel("Frequency")
    output_path = PLOT_DIR / "age_distribution.png"
    _save_figure(figure, output_path)
    return "generated/age_distribution.png"


def create_correlation_heatmap(dataframe: pd.DataFrame) -> str:
    correlation_columns = NUMERIC_COLUMNS + [TARGET_COLUMN]
    correlation_matrix = dataframe[correlation_columns].corr(numeric_only=True)

    figure, axis = plt.subplots(figsize=(10, 7))
    sns.heatmap(
        correlation_matrix,
        cmap="YlGnBu",
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=axis,
    )
    axis.set_title("Correlation among physical measures and age")
    output_path = PLOT_DIR / "correlation_heatmap.png"
    _save_figure(figure, output_path)
    return "generated/correlation_heatmap.png"


def create_age_by_sex_plot(dataframe: pd.DataFrame) -> str:
    figure, axis = plt.subplots(figsize=(8.5, 5.5))
    sns.boxplot(
        data=dataframe,
        x="Sex",
        y=TARGET_COLUMN,
        palette=["#0f766e", "#f59e0b", "#ef4444"],
        ax=axis,
    )
    axis.set_title("Age comparison by Sex group")
    axis.set_xlabel("Sex")
    axis.set_ylabel("Age")
    output_path = PLOT_DIR / "age_by_sex.png"
    _save_figure(figure, output_path)
    return "generated/age_by_sex.png"


def create_age_correlation_bar_plot(dataframe: pd.DataFrame) -> str:
    correlation_series = (
        dataframe[NUMERIC_COLUMNS + [TARGET_COLUMN]]
        .corr(numeric_only=True)[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .sort_values(key=np.abs, ascending=False)
    )

    figure, axis = plt.subplots(figsize=(9, 5.5))
    sns.barplot(
        x=correlation_series.values,
        y=correlation_series.index,
        palette="crest",
        orient="h",
        ax=axis,
    )
    axis.set_title("Correlation strength with age")
    axis.set_xlabel("Correlation coefficient")
    axis.set_ylabel("Attribute")
    output_path = PLOT_DIR / "age_correlations.png"
    _save_figure(figure, output_path)
    return "generated/age_correlations.png"


def create_top_relationships_plot(dataframe: pd.DataFrame) -> str:
    correlation_series = (
        dataframe[NUMERIC_COLUMNS + [TARGET_COLUMN]]
        .corr(numeric_only=True)[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
    )
    top_features = (
        correlation_series.abs().sort_values(ascending=False).head(3).index.tolist()
    )

    figure, axes = plt.subplots(1, len(top_features), figsize=(18, 5.2), sharey=True)
    if len(top_features) == 1:
        axes = [axes]

    for index, feature_name in enumerate(top_features):
        sns.scatterplot(
            data=dataframe,
            x=feature_name,
            y=TARGET_COLUMN,
            hue="Sex",
            alpha=0.65,
            palette=["#0f766e", "#f59e0b", "#ef4444"],
            ax=axes[index],
        )
        axes[index].set_title(f"{feature_name} x Age")
        axes[index].set_xlabel(feature_name)
        axes[index].set_ylabel("Age" if index == 0 else "")
        if index > 0:
            axes[index].get_legend().remove()

    axes[0].legend(title="Sex", loc="best")
    figure.suptitle("Relationship between the most influential measures and age", y=1.02)
    output_path = PLOT_DIR / "top_relationships.png"
    _save_figure(figure, output_path)
    return "generated/top_relationships.png"


def get_sex_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    summary = (
        dataframe.groupby("Sex")
        .agg(
            count=("Sex", "size"),
            average_age=(TARGET_COLUMN, "mean"),
            average_length=("Length", "mean"),
            average_weight=("Whole weight", "mean"),
        )
        .reset_index()
    )
    numeric_columns = ["average_age", "average_length", "average_weight"]
    summary[numeric_columns] = summary[numeric_columns].round(3)
    return summary


def build_eda_assets(dataframe: pd.DataFrame) -> List[Dict[str, str]]:
    return [
        {
            "title": "Age distribution",
            "description": "Histogram of the age derived from Rings + 1.5.",
            "file": create_age_distribution_plot(dataframe),
        },
        {
            "title": "Correlation heatmap",
            "description": "Linear relationships among numeric measures and age.",
            "file": create_correlation_heatmap(dataframe),
        },
        {
            "title": "Age by Sex",
            "description": "Comparison among the categorical groups in the dataset.",
            "file": create_age_by_sex_plot(dataframe),
        },
        {
            "title": "Correlation with age",
            "description": "Ranking of the physical attributes most connected to the target.",
            "file": create_age_correlation_bar_plot(dataframe),
        },
        {
            "title": "Top relationships",
            "description": "Scatter plots of the three strongest physical relationships with age.",
            "file": create_top_relationships_plot(dataframe),
        },
    ]
