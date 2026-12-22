"""Leakage-safe domain feature engineering for the UCI Forest CoverType dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


class ForestFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add deterministic terrain, hydrology, illumination and land-cover interactions.

    feature_set='basic' keeps a compact engineered representation; 'terrain'
    adds nonlinear/cyclic terrain and distance descriptors; 'landcover'
    additionally adds soil/wilderness interactions with elevation and slope.
    Operations are row-wise and deterministic, so they are safe inside CV.
    """

    VALID_FEATURE_SETS = ("basic", "terrain", "landcover")

    def __init__(self, feature_set: str = "basic"):
        self.feature_set = feature_set

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ForestFeatureEngineer expects a pandas DataFrame.")
        if self.feature_set not in self.VALID_FEATURE_SETS:
            raise ValueError(
                f"feature_set must be one of {self.VALID_FEATURE_SETS}; "
                f"got {self.feature_set!r}."
            )
        if X.columns.duplicated().any():
            raise ValueError("Input feature names must be unique.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    @staticmethod
    def _generated_names(columns: list[str]) -> list[str]:
        names = []
        has = set(columns)
        if {"Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology"}.issubset(has):
            names += [
                "Hydrology_Euclidean_Distance",
                "Hydrology_Absolute_Vertical_Distance",
            ]
        hillshade = [
            name for name in ("Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm")
            if name in has
        ]
        if hillshade:
            names += ["Hillshade_Mean", "Hillshade_Range", "Hillshade_Std"]
        if "Aspect" in has:
            names += ["Aspect_Sin", "Aspect_Cos"]
            if "Slope" in has:
                names += ["Slope_Aspect_Interaction"]
        if {
            "Horizontal_Distance_To_Roadways",
            "Horizontal_Distance_To_Fire_Points",
        }.issubset(has):
            names += ["Road_to_Fire_Distance_Ratio"]
        if any(name.startswith("Soil_Type_") for name in columns):
            names.append("Active_Soil_Type_Count")
        if any(name.startswith("Wilderness_Area_") for name in columns):
            names.append("Active_Wilderness_Area_Count")
        return names

    def _all_generated_names(self, columns: list[str]) -> list[str]:
        # Older serialized pipelines predate feature_set; preserve their basic
        # transform contract when those artifacts are loaded after an upgrade.
        feature_set = getattr(self, "feature_set", "basic")
        has = set(columns)
        names = self._generated_names(columns)
        if feature_set in {"terrain", "landcover"}:
            if {"Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology"}.issubset(has):
                names += [
                    "Hydrology_Vertical_Gradient",
                    "Hydrology_Horizontal_Gradient",
                    "Log1p_Hydrology_Euclidean_Distance",
                ]
            for source, generated in (
                ("Horizontal_Distance_To_Hydrology", "Log1p_Horizontal_Distance_To_Hydrology"),
                ("Horizontal_Distance_To_Roadways", "Log1p_Horizontal_Distance_To_Roadways"),
                ("Horizontal_Distance_To_Fire_Points", "Log1p_Horizontal_Distance_To_Fire_Points"),
            ):
                if source in has:
                    names.append(generated)
            if "Slope" in has:
                names += ["Slope_Sin", "Slope_Cos"]
            if {"Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"}.issubset(has):
                names += ["Hillshade_Morning_Evening_Difference", "Hillshade_Noon_Deviation"]
            if {"Elevation", "Vertical_Distance_To_Hydrology"}.issubset(has):
                names.append("Elevation_Relative_To_Hydrology")
            if {"Elevation", "Slope"}.issubset(has):
                names.append("Elevation_x_Slope")
            if {"Horizontal_Distance_To_Hydrology", "Slope"}.issubset(has):
                names.append("Hydrology_Distance_x_Slope")
            if {"Slope", "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"}.issubset(has):
                names.append("Slope_x_Hillshade_Range")
            if {"Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Hydrology"}.issubset(has):
                names.append("Road_to_Hydrology_Distance_Ratio")
            if {"Horizontal_Distance_To_Fire_Points", "Horizontal_Distance_To_Hydrology"}.issubset(has):
                names.append("Fire_to_Hydrology_Distance_Ratio")
            if {"Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points"}.issubset(has):
                names += ["Road_Fire_Distance_Mean", "Road_Fire_Distance_Difference"]
        if feature_set == "landcover":
            interaction_sources = [name for name in ("Elevation", "Slope") if name in has]
            categorical = sorted(
                name for name in columns
                if name.startswith("Soil_Type_") or name.startswith("Wilderness_Area_")
            )
            for category in categorical:
                for source in interaction_sources:
                    names.append(f"{category}__x__{source}")
        return names

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_in_")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ForestFeatureEngineer expects a pandas DataFrame.")
        missing = [name for name in self.feature_names_in_ if name not in X.columns]
        if missing:
            raise ValueError(f"Missing original Covertype columns: {missing}")

        feature_set = getattr(self, "feature_set", "basic")
        out = X.loc[:, list(self.feature_names_in_)].copy()
        numeric = lambda name: pd.to_numeric(out[name], errors="coerce") if name in out else None

        horizontal = numeric("Horizontal_Distance_To_Hydrology")
        vertical = numeric("Vertical_Distance_To_Hydrology")
        hydrology_distance = None
        if horizontal is not None and vertical is not None:
            hydrology_distance = np.hypot(horizontal, vertical)
            out["Hydrology_Euclidean_Distance"] = hydrology_distance
            out["Hydrology_Absolute_Vertical_Distance"] = vertical.abs()

        hillshade_names = [
            name for name in ("Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm")
            if name in out
        ]
        shade = None
        if hillshade_names:
            shade = out[hillshade_names].apply(pd.to_numeric, errors="coerce")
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

        soil_columns = [
            name for name in self.feature_names_in_
            if str(name).startswith("Soil_Type_")
        ]
        wilderness_columns = [
            name for name in self.feature_names_in_
            if str(name).startswith("Wilderness_Area_")
        ]
        if soil_columns:
            out["Active_Soil_Type_Count"] = out[soil_columns].sum(axis=1)
        if wilderness_columns:
            out["Active_Wilderness_Area_Count"] = out[wilderness_columns].sum(axis=1)

        road = numeric("Horizontal_Distance_To_Roadways")
        fire = numeric("Horizontal_Distance_To_Fire_Points")
        if road is not None and fire is not None:
            out["Road_to_Fire_Distance_Ratio"] = road / (fire.abs() + 1.0)

        if feature_set in {"terrain", "landcover"}:
            if hydrology_distance is not None:
                denominator = hydrology_distance + 1.0
                out["Hydrology_Vertical_Gradient"] = vertical / denominator
                out["Hydrology_Horizontal_Gradient"] = horizontal / denominator
                out["Log1p_Hydrology_Euclidean_Distance"] = np.log1p(
                    np.maximum(hydrology_distance, 0.0)
                )

            for source, generated in (
                ("Horizontal_Distance_To_Hydrology", "Log1p_Horizontal_Distance_To_Hydrology"),
                ("Horizontal_Distance_To_Roadways", "Log1p_Horizontal_Distance_To_Roadways"),
                ("Horizontal_Distance_To_Fire_Points", "Log1p_Horizontal_Distance_To_Fire_Points"),
            ):
                values = numeric(source)
                if values is not None:
                    out[generated] = np.log1p(np.maximum(values, 0.0))

            if slope is not None:
                slope_radians = np.deg2rad(slope)
                out["Slope_Sin"] = np.sin(slope_radians)
                out["Slope_Cos"] = np.cos(slope_radians)

            if shade is not None and {
                "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"
            }.issubset(shade.columns):
                out["Hillshade_Morning_Evening_Difference"] = (
                    shade["Hillshade_9am"] - shade["Hillshade_3pm"]
                )
                out["Hillshade_Noon_Deviation"] = (
                    shade["Hillshade_Noon"]
                    - (shade["Hillshade_9am"] + shade["Hillshade_3pm"]) / 2.0
                )

            elevation = numeric("Elevation")
            if elevation is not None and vertical is not None:
                out["Elevation_Relative_To_Hydrology"] = elevation - vertical
            if elevation is not None and slope is not None:
                out["Elevation_x_Slope"] = elevation * slope
            if horizontal is not None and slope is not None:
                out["Hydrology_Distance_x_Slope"] = hydrology_distance * slope
            if slope is not None and shade is not None and "Hillshade_Range" in out:
                out["Slope_x_Hillshade_Range"] = slope * out["Hillshade_Range"]

            if road is not None and horizontal is not None:
                out["Road_to_Hydrology_Distance_Ratio"] = road / (horizontal + 1.0)
            if fire is not None and horizontal is not None:
                out["Fire_to_Hydrology_Distance_Ratio"] = fire / (horizontal + 1.0)
            if road is not None and fire is not None:
                out["Road_Fire_Distance_Mean"] = (road + fire) / 2.0
                out["Road_Fire_Distance_Difference"] = road - fire

        if feature_set == "landcover":
            interaction_sources = [
                name for name in ("Elevation", "Slope") if name in out.columns
            ]
            category_columns = [
                name for name in self.feature_names_in_
                if name.startswith("Soil_Type_") or name.startswith("Wilderness_Area_")
            ]
            interaction_features = {}
            for category in category_columns:
                indicator = pd.to_numeric(out[category], errors="coerce")
                for source in interaction_sources:
                    interaction_features[f"{category}__x__{source}"] = (
                        indicator * pd.to_numeric(out[source], errors="coerce")
                    )
            if interaction_features:
                interaction_frame = pd.DataFrame(
                    interaction_features, index=out.index
                )
                out = pd.concat([out, interaction_frame], axis=1)

        generated = self._all_generated_names(list(self.feature_names_in_))
        out = out.loc[:, list(self.feature_names_in_) + generated]
        if not np.isfinite(out.to_numpy(dtype=float)).all():
            raise ValueError("Feature engineering produced NaN or infinite values.")
        return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return np.asarray(
            list(self.feature_names_in_)
            + self._all_generated_names(list(self.feature_names_in_)),
            dtype=object,
        )


class FeatureGroupScaler(BaseEstimator, TransformerMixin):
    """Scale numeric columns while controlling combined One-Hot group influence.

    Soil and wilderness indicators remain 0/1 values and are divided by the
    square root of their group width, then multiplied by tunable weights.
    This avoids letting a 40-column soil block dominate Euclidean distance
    solely because it has more indicators than the numeric feature groups.
    """

    def __init__(
        self,
        numeric_scaler=None,
        soil_weight: float = 1.5,
        wilderness_weight: float = 1.0,
    ):
        self.numeric_scaler = numeric_scaler
        self.soil_weight = soil_weight
        self.wilderness_weight = wilderness_weight

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureGroupScaler expects a pandas DataFrame.")
        if X.columns.duplicated().any():
            raise ValueError("Input feature names must be unique.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.soil_columns_ = [
            name for name in X.columns if str(name).startswith("Soil_Type_")
        ]
        self.wilderness_columns_ = [
            name for name in X.columns if str(name).startswith("Wilderness_Area_")
        ]
        grouped = set(self.soil_columns_) | set(self.wilderness_columns_)
        self.numeric_columns_ = [
            name for name in X.columns if name not in grouped
        ]
        scaler = self.numeric_scaler if self.numeric_scaler is not None else StandardScaler()
        self.numeric_scaler_ = clone(scaler) if self.numeric_columns_ else None
        if self.numeric_scaler_ is not None:
            self.numeric_scaler_.fit(X.loc[:, self.numeric_columns_])
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_in_")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureGroupScaler expects a pandas DataFrame.")
        missing = [name for name in self.feature_names_in_ if name not in X.columns]
        if missing:
            raise ValueError(f"Missing fitted feature columns: {missing}")
        out = X.loc[:, list(self.feature_names_in_)].astype(float).copy()
        if self.numeric_scaler_ is not None:
            out.loc[:, self.numeric_columns_] = self.numeric_scaler_.transform(
                out.loc[:, self.numeric_columns_]
            )
        if self.soil_columns_:
            out.loc[:, self.soil_columns_] = (
                out.loc[:, self.soil_columns_].to_numpy()
                * float(self.soil_weight) / np.sqrt(len(self.soil_columns_))
            )
        if self.wilderness_columns_:
            out.loc[:, self.wilderness_columns_] = (
                out.loc[:, self.wilderness_columns_].to_numpy()
                * float(self.wilderness_weight) / np.sqrt(len(self.wilderness_columns_))
            )
        if not np.isfinite(out.to_numpy(dtype=float)).all():
            raise ValueError("FeatureGroupScaler received non-finite transformed values.")
        return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return np.asarray(self.feature_names_in_, dtype=object)


class NumericScaler(BaseEstimator, TransformerMixin):
    """Standardise continuous columns only; 0/1 indicators are multiplied by a weight."""

    def __init__(self, binary_weight: float = 1.0):
        self.binary_weight = binary_weight

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=np.float64)
        self.binary_ = np.all((values == 0) | (values == 1), axis=0)
        self.mean_ = np.where(self.binary_, 0.0, values.mean(axis=0))
        std = values.std(axis=0)
        self.scale_ = np.where(self.binary_ | (std == 0), 1.0, std)
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "scale_")
        values = (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_
        values[:, self.binary_] *= self.binary_weight
        return values
