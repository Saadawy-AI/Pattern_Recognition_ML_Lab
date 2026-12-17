"""Deterministic domain features for UCI Forest CoverType rows."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class ForestFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add interpretable terrain, aspect, hydrology and categorical-count features.

    Input must be a pandas DataFrame containing the original Covertype columns.
    The original columns are preserved, so the transformer can be placed inside
    a scikit-learn Pipeline and safely used by cross-validation.
    """

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ForestFeatureEngineer expects a pandas DataFrame.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_in_")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ForestFeatureEngineer expects a pandas DataFrame.")
        missing = [name for name in self.feature_names_in_ if name not in X.columns]
        if missing:
            raise ValueError(f"Missing original Covertype columns: {missing}")

        out = X.loc[:, list(self.feature_names_in_)].copy()
        numeric = lambda name: pd.to_numeric(out[name], errors="coerce") if name in out else None

        h = numeric("Horizontal_Distance_To_Hydrology")
        v = numeric("Vertical_Distance_To_Hydrology")
        if h is not None and v is not None:
            out["Hydrology_Euclidean_Distance"] = np.hypot(h, v)
            out["Hydrology_Absolute_Vertical_Distance"] = v.abs()

        hillshade = [name for name in ("Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm") if name in out]
        if hillshade:
            shade = out[hillshade].apply(pd.to_numeric, errors="coerce")
            out["Hillshade_Mean"] = shade.mean(axis=1)
            out["Hillshade_Range"] = shade.max(axis=1) - shade.min(axis=1)
            out["Hillshade_Std"] = shade.std(axis=1).fillna(0.0)

        aspect = numeric("Aspect")
        slope = numeric("Slope")
        if aspect is not None:
            radians = np.deg2rad(aspect % 360.0)
            out["Aspect_Sin"] = np.sin(radians)
            out["Aspect_Cos"] = np.cos(radians)
            if slope is not None:
                out["Slope_Aspect_Interaction"] = slope * np.sin(radians)

        road = numeric("Horizontal_Distance_To_Roadways")
        fire = numeric("Horizontal_Distance_To_Fire_Points")
        if road is not None and fire is not None:
            out["Road_to_Fire_Distance_Ratio"] = road / (fire.abs() + 1.0)

        soil = [name for name in out.columns if name.startswith("Soil_Type_")]
        wilderness = [name for name in out.columns if name.startswith("Wilderness_Area_")]
        if soil:
            out["Active_Soil_Type_Count"] = out[soil].sum(axis=1)
        if wilderness:
            out["Active_Wilderness_Area_Count"] = out[wilderness].sum(axis=1)

        return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        names = list(self.feature_names_in_)
        extra = [
            "Hydrology_Euclidean_Distance",
            "Hydrology_Absolute_Vertical_Distance",
            "Hillshade_Mean",
            "Hillshade_Range",
            "Hillshade_Std",
            "Aspect_Sin",
            "Aspect_Cos",
            "Slope_Aspect_Interaction",
            "Road_to_Fire_Distance_Ratio",
            "Active_Soil_Type_Count",
            "Active_Wilderness_Area_Count",
        ]
        return np.asarray(names + extra, dtype=object)
