from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from preprocess import FEATURE_COLUMNS, build_preprocessor, load_dataset, prepare_training_data

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static" / "generated"
BEST_MODEL_PATH = MODEL_DIR / "best_model.pkl"
RESULTS_PATH = MODEL_DIR / "training_results.json"

sns.set_theme(style="whitegrid", context="talk")


def build_regressors() -> Dict[str, object]:
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            random_state=42,
            max_depth=10,
            min_samples_leaf=6,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=350,
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1,
        ),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=9, weights="distance"),
        "SVR": SVR(kernel="rbf", C=25.0, epsilon=0.35),
    }


def evaluate_regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def _save_figure(figure: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def create_metrics_comparison_plot(results_frame: pd.DataFrame) -> str:
    metric_plan = [
        ("MAE", "Lower is better", True),
        ("MSE", "Lower is better", True),
        ("RMSE", "Lower is better", True),
        ("R2", "Higher is better", False),
    ]

    figure, axes = plt.subplots(2, 2, figsize=(15, 11))
    palette = sns.color_palette("crest", n_colors=len(results_frame))

    for axis, (metric_name, subtitle, ascending) in zip(axes.flat, metric_plan):
        ordered = results_frame.sort_values(metric_name, ascending=ascending)
        sns.barplot(data=ordered, x="Model", y=metric_name, palette=palette, ax=axis)
        axis.set_title(f"{metric_name} ({subtitle})")
        axis.set_xlabel("")
        axis.tick_params(axis="x", rotation=18)

    figure.suptitle("Model comparison across regression metrics", y=1.01)
    output_path = STATIC_DIR / "model_metrics_comparison.png"
    _save_figure(figure, output_path)
    return "generated/model_metrics_comparison.png"


def create_actual_vs_predicted_plot(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
) -> str:
    figure, axis = plt.subplots(figsize=(7.5, 6.5))
    axis.scatter(y_true, y_pred, alpha=0.65, color="#0f766e", edgecolors="white")
    min_value = float(min(y_true.min(), y_pred.min()))
    max_value = float(max(y_true.max(), y_pred.max()))
    axis.plot([min_value, max_value], [min_value, max_value], "--", color="#ef4444")
    axis.set_title(f"Actual vs predicted - {model_name}")
    axis.set_xlabel("Actual age")
    axis.set_ylabel("Predicted age")
    output_path = STATIC_DIR / "actual_vs_predicted.png"
    _save_figure(figure, output_path)
    return "generated/actual_vs_predicted.png"


def create_feature_importance_plot(pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> str:
    importance_result = permutation_importance(
        pipeline,
        x_test,
        y_test,
        n_repeats=8,
        random_state=42,
        scoring="r2",
    )
    importance_frame = (
        pd.DataFrame(
            {
                "Feature": FEATURE_COLUMNS,
                "Importance": importance_result.importances_mean,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    figure, axis = plt.subplots(figsize=(8.5, 5.8))
    sns.barplot(data=importance_frame, x="Importance", y="Feature", palette="mako", ax=axis)
    axis.set_title("Feature importance of the best model")
    axis.set_xlabel("Average R2 drop after feature permutation")
    axis.set_ylabel("Feature")
    output_path = STATIC_DIR / "feature_importance.png"
    _save_figure(figure, output_path)
    return "generated/feature_importance.png"


def _build_training_payload(
    results_frame: pd.DataFrame,
    best_model_name: str,
    train_size: int,
    test_size: int,
    artifacts: Dict[str, str],
) -> Dict[str, object]:
    best_row = results_frame.loc[results_frame["Model"] == best_model_name].iloc[0]
    metrics_records = json.loads(results_frame.round(4).to_json(orient="records"))
    return {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "best_model": best_model_name,
        "train_size": train_size,
        "test_size": test_size,
        "metrics": metrics_records,
        "best_metrics": {
            "MAE": round(float(best_row["MAE"]), 4),
            "MSE": round(float(best_row["MSE"]), 4),
            "RMSE": round(float(best_row["RMSE"]), 4),
            "R2": round(float(best_row["R2"]), 4),
        },
        "artifacts": artifacts,
        "notes": [
            "Rings is used only to create Age and is excluded from the feature set.",
            "The best model is selected by highest R2 and, on ties, by lowest RMSE.",
        ],
    }


def save_training_results(payload: Dict[str, object]) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", encoding="utf-8") as file_pointer:
        json.dump(payload, file_pointer, indent=2)


def load_training_results() -> Dict[str, object] | None:
    if not RESULTS_PATH.exists():
        return None

    with RESULTS_PATH.open("r", encoding="utf-8") as file_pointer:
        return json.load(file_pointer)


def train_and_save_models(dataframe: pd.DataFrame) -> Dict[str, object]:
    x_data, y_data = prepare_training_data(dataframe)
    x_train, x_test, y_train, y_test = train_test_split(
        x_data,
        y_data,
        test_size=0.2,
        random_state=42,
    )

    results: List[Dict[str, float | str]] = []
    fitted_models: Dict[str, Pipeline] = {}
    predictions_by_model: Dict[str, np.ndarray] = {}

    # All regressors share the same preprocessing so the comparison remains fair.
    for model_name, model in build_regressors().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", model),
            ]
        )
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        metrics = evaluate_regression_metrics(y_test, predictions)

        results.append({"Model": model_name, **metrics})
        fitted_models[model_name] = pipeline
        predictions_by_model[model_name] = predictions

    results_frame = pd.DataFrame(results)
    ordered_results = results_frame.sort_values(
        by=["R2", "RMSE", "MAE"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    best_model_name = str(ordered_results.iloc[0]["Model"])
    best_pipeline = fitted_models[best_model_name]
    best_predictions = predictions_by_model[best_model_name]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, BEST_MODEL_PATH)

    artifacts = {
        "metrics_chart": create_metrics_comparison_plot(ordered_results),
        "prediction_chart": create_actual_vs_predicted_plot(
            y_true=y_test,
            y_pred=best_predictions,
            model_name=best_model_name,
        ),
        # Permutation importance keeps the explanation at the raw feature level.
        "feature_importance_chart": create_feature_importance_plot(
            pipeline=best_pipeline,
            x_test=x_test,
            y_test=y_test,
        ),
    }

    payload = _build_training_payload(
        results_frame=ordered_results,
        best_model_name=best_model_name,
        train_size=len(x_train),
        test_size=len(x_test),
        artifacts=artifacts,
    )
    save_training_results(payload)
    return payload


def main() -> None:
    dataframe = load_dataset()
    payload = train_and_save_models(dataframe)
    best_metrics = payload["best_metrics"]
    print(f"Best model: {payload['best_model']}")
    print(
        "Metrics -> "
        f"MAE: {best_metrics['MAE']:.4f}, "
        f"MSE: {best_metrics['MSE']:.4f}, "
        f"RMSE: {best_metrics['RMSE']:.4f}, "
        f"R2: {best_metrics['R2']:.4f}"
    )


if __name__ == "__main__":
    main()
