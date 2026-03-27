from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import pandas as pd

from train_model import BEST_MODEL_PATH

FORM_FIELD_MAP = {
    "sex": "Sex",
    "length": "Length",
    "diameter": "Diameter",
    "height": "Height",
    "whole_weight": "Whole weight",
    "shucked_weight": "Shucked weight",
    "viscera_weight": "Viscera weight",
    "shell_weight": "Shell weight",
}

NUMERIC_FORM_FIELDS = [
    "length",
    "diameter",
    "height",
    "whole_weight",
    "shucked_weight",
    "viscera_weight",
    "shell_weight",
]


def get_default_form_values() -> Dict[str, str]:
    return {
        "sex": "M",
        "length": "0.55",
        "diameter": "0.43",
        "height": "0.14",
        "whole_weight": "0.89",
        "shucked_weight": "0.36",
        "viscera_weight": "0.18",
        "shell_weight": "0.27",
    }


def validate_manual_input(form_data: Dict[str, str]) -> Tuple[Dict[str, float | str], Dict[str, str]]:
    cleaned: Dict[str, float | str] = {}
    errors: Dict[str, str] = {}

    sex = str(form_data.get("sex", "")).strip().upper()
    if sex not in {"M", "F", "I"}:
        errors["sex"] = "Use a valid value for Sex: M, F or I."
    else:
        cleaned["Sex"] = sex

    # The manual form mirrors the same raw feature names expected by the pipeline.
    for field_name in NUMERIC_FORM_FIELDS:
        raw_value = str(form_data.get(field_name, "")).strip().replace(",", ".")
        if not raw_value:
            errors[field_name] = "This field is required."
            continue

        try:
            numeric_value = float(raw_value)
        except ValueError:
            errors[field_name] = "Enter a valid numeric value."
            continue

        if numeric_value <= 0:
            errors[field_name] = "Enter a positive value."
            continue

        cleaned[FORM_FIELD_MAP[field_name]] = numeric_value

    return cleaned, errors


def load_saved_model(model_path: Path | str = BEST_MODEL_PATH):
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(
            "No trained model was found. Train the models before requesting a prediction."
        )
    return joblib.load(model_file)


def predict_age(cleaned_input: Dict[str, float | str]) -> float:
    model = load_saved_model()
    input_frame = pd.DataFrame([cleaned_input])
    prediction = model.predict(input_frame)[0]
    return float(prediction)
