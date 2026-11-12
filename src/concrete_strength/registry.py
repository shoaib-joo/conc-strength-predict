"""Saving, loading and querying trained models.

A trained model is two files in ``models/``:

* ``<dataset>.joblib`` - the fitted scikit-learn pipeline (preprocessing + regressor)
* ``<dataset>.json``   - its model card: feature schema, hyperparameters, metrics and
  the split-conformal quantile used to turn point predictions into intervals
"""

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from concrete_strength.paths import MODELS_DIR

DATASETS = ("uci", "uhpc")


def feature_schema(X: pd.DataFrame, required: bool):
    """Describe each training feature so inputs can be validated and forms generated."""
    schema = []
    for col in X.columns:
        s = X[col]
        if pd.api.types.is_numeric_dtype(s):
            schema.append({
                "name": col, "kind": "numeric", "required": required,
                "min": float(s.min()), "max": float(s.max()), "default": float(s.median()),
            })
        else:
            schema.append({
                "name": col, "kind": "categorical", "required": required,
                "categories": sorted(s.dropna().unique().tolist()),
                "default": s.mode().iat[0],
            })
    return schema


@dataclass
class ModelBundle:
    pipeline: object
    card: dict

    @property
    def feature_names(self):
        return [f["name"] for f in self.card["features"]]

    def to_frame(self, records) -> pd.DataFrame:
        """Validate records (list of dicts or DataFrame) and order/type the columns."""
        df = pd.DataFrame(records)
        unknown = sorted(set(df.columns) - set(self.feature_names))
        if unknown:
            raise ValueError(f"Unknown feature(s): {unknown}")
        for f in self.card["features"]:
            name = f["name"]
            if name not in df.columns:
                df[name] = np.nan
            if f["kind"] == "numeric":
                try:
                    df[name] = pd.to_numeric(df[name]).astype(float)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Feature '{name}' must be numeric") from exc
            else:
                df[name] = df[name].astype(object).where(df[name].notna(), np.nan)
            if f["required"] and df[name].isna().any():
                raise ValueError(f"Missing required feature: '{name}'")
        return df[self.feature_names]

    def predict(self, records) -> pd.DataFrame:
        """Point prediction plus a split-conformal interval, in MPa."""
        X = self.to_frame(records)
        pred = self.pipeline.predict(X)
        q = self.card["conformal"]["quantile"]
        return pd.DataFrame({
            "prediction": pred,
            "lower": np.maximum(pred - q, 0.0),
            "upper": pred + q,
        })


def save_bundle(bundle: ModelBundle, dataset: str, models_dir=MODELS_DIR):
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle.pipeline, models_dir / f"{dataset}.joblib")
    with open(models_dir / f"{dataset}.json", "w") as f:
        json.dump(bundle.card, f, indent=2)
    return models_dir / f"{dataset}.joblib"


def load_bundle(dataset: str, models_dir=MODELS_DIR) -> ModelBundle:
    model_path = models_dir / f"{dataset}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"No trained model at {model_path}. Run `concrete-strength train {dataset}` first."
        )
    with open(models_dir / f"{dataset}.json") as f:
        card = json.load(f)
    return ModelBundle(joblib.load(model_path), card)


def available_models(models_dir=MODELS_DIR):
    return [d for d in DATASETS if (models_dir / f"{d}.joblib").exists()]
