import unittest
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.feature_engineering import FeatureGroupScaler, ForestFeatureEngineer


def _sample_frame():
    return pd.DataFrame({
        "Elevation": [2500, 2800, 3100, 2200],
        "Aspect": [0, 90, 180, 270],
        "Slope": [4, 12, 25, 8],
        "Horizontal_Distance_To_Hydrology": [100, 250, 40, 500],
        "Vertical_Distance_To_Hydrology": [10, -30, 15, 60],
        "Horizontal_Distance_To_Roadways": [500, 1200, 80, 2200],
        "Horizontal_Distance_To_Fire_Points": [900, 600, 1500, 400],
        "Hillshade_9am": [180, 210, 120, 200],
        "Hillshade_Noon": [220, 240, 180, 230],
        "Hillshade_3pm": [190, 170, 210, 150],
        "Wilderness_Area_0": [1, 0, 0, 0],
        "Wilderness_Area_1": [0, 1, 0, 0],
        "Wilderness_Area_2": [0, 0, 1, 0],
        "Wilderness_Area_3": [0, 0, 0, 1],
        "Soil_Type_0": [1, 0, 0, 0],
        "Soil_Type_1": [0, 1, 0, 1],
    })


class ForestFeatureEngineerTests(unittest.TestCase):
    def test_feature_sets_are_nested_deterministic_and_finite(self):
        X = _sample_frame()
        original = X.copy(deep=True)
        basic = ForestFeatureEngineer("basic").fit(X).transform(X)
        terrain = ForestFeatureEngineer("terrain").fit(X).transform(X)
        landcover = ForestFeatureEngineer("landcover").fit(X).transform(X)

        self.assertEqual(list(basic.columns[:X.shape[1]]), list(X.columns))
        self.assertTrue(set(basic.columns).issubset(terrain.columns))
        self.assertTrue(set(terrain.columns).issubset(landcover.columns))
        self.assertGreater(landcover.shape[1], terrain.shape[1])
        self.assertTrue(np.isfinite(landcover.to_numpy(dtype=float)).all())
        pd.testing.assert_frame_equal(X, original)
        pd.testing.assert_frame_equal(
            landcover,
            ForestFeatureEngineer("landcover").fit(X).transform(X),
        )
        self.assertIn("Active_Soil_Type_Count", landcover.columns)
        self.assertIn("Active_Wilderness_Area_Count", landcover.columns)

    def test_landcover_interactions_are_correct_and_names_match_output(self):
        X = _sample_frame()
        transformer = ForestFeatureEngineer("landcover").fit(X)
        transformed = transformer.transform(X)
        names = transformer.get_feature_names_out()
        self.assertEqual(list(names), list(transformed.columns))
        self.assertAlmostEqual(
            transformed.loc[0, "Soil_Type_0__x__Elevation"], 2500.0
        )
        self.assertAlmostEqual(
            transformed.loc[1, "Wilderness_Area_1__x__Slope"], 12.0
        )

    def test_landcover_interactions_are_batched_without_fragmentation_warnings(self):
        X = _sample_frame().drop(
            columns=[
                name for name in _sample_frame().columns
                if name.startswith("Soil_Type_") or name.startswith("Wilderness_Area_")
            ]
        )
        categories = {}
        for index in range(40):
            categories[f"Soil_Type_{index}"] = [
                int((row + index) % 7 == 0) for row in range(len(X))
            ]
        for index in range(4):
            categories[f"Wilderness_Area_{index}"] = [
                int(row % 4 == index) for row in range(len(X))
            ]
        X = pd.concat([X, pd.DataFrame(categories, index=X.index)], axis=1)

        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.PerformanceWarning)
            transformed = ForestFeatureEngineer("landcover").fit_transform(X)

        interaction_columns = [
            name for name in transformed.columns if "__x__" in name
        ]
        self.assertEqual(len(interaction_columns), 88)
        self.assertEqual(
            list(transformed.columns),
            list(ForestFeatureEngineer("landcover").fit(X).get_feature_names_out()),
        )
        self.assertAlmostEqual(
            transformed.loc[0, "Soil_Type_0__x__Elevation"], 2500.0
        )

    def test_terrain_features_work_when_target_elevation_is_not_a_predictor(self):
        X = _sample_frame().drop(columns=["Elevation"])
        transformed = ForestFeatureEngineer("terrain").fit_transform(X)
        self.assertNotIn("Elevation_Relative_To_Hydrology", transformed.columns)
        self.assertNotIn("Elevation_x_Slope", transformed.columns)
        self.assertIn("Hydrology_Vertical_Gradient", transformed.columns)
        self.assertTrue(np.isfinite(transformed.to_numpy(dtype=float)).all())

    def test_invalid_feature_set_and_missing_schema_are_rejected(self):
        with self.assertRaises(ValueError):
            ForestFeatureEngineer("unknown").fit(_sample_frame())
        fitted = ForestFeatureEngineer().fit(_sample_frame())
        with self.assertRaises(ValueError):
            fitted.transform(_sample_frame().drop(columns=["Slope"]))

    def test_legacy_serialized_transformer_without_feature_set_uses_basic_contract(self):
        X = _sample_frame()
        expected = ForestFeatureEngineer("basic").fit_transform(X)
        legacy = ForestFeatureEngineer("basic").fit(X)
        del legacy.feature_set  # matches pre-upgrade joblib objects
        actual = legacy.transform(X)
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(list(legacy.get_feature_names_out()), list(expected.columns))

    def test_feature_engineer_is_sklearn_clone_compatible(self):
        transformer = clone(ForestFeatureEngineer("landcover"))
        self.assertEqual(transformer.feature_set, "landcover")


class FeatureGroupScalerTests(unittest.TestCase):
    def test_numeric_scaling_and_group_weights_are_applied_separately(self):
        X = _sample_frame().drop(columns=["Aspect", "Slope", "Hillshade_9am",
                                           "Hillshade_Noon", "Hillshade_3pm",
                                           "Horizontal_Distance_To_Hydrology",
                                           "Vertical_Distance_To_Hydrology",
                                           "Horizontal_Distance_To_Roadways",
                                           "Horizontal_Distance_To_Fire_Points"])
        scaler = FeatureGroupScaler(
            numeric_scaler=StandardScaler(),
            soil_weight=2.0,
            wilderness_weight=1.0,
        ).fit(X)
        transformed = scaler.transform(X)
        self.assertAlmostEqual(transformed["Elevation"].mean(), 0.0, places=10)
        self.assertAlmostEqual(
            transformed.loc[0, "Soil_Type_0"], 2.0 / np.sqrt(2.0)
        )
        self.assertAlmostEqual(
            transformed.loc[0, "Wilderness_Area_0"], 1.0 / np.sqrt(4.0)
        )
        self.assertTrue(np.isfinite(transformed.to_numpy(dtype=float)).all())
        self.assertEqual(list(scaler.get_feature_names_out()), list(X.columns))

    def test_group_scaler_is_clone_compatible_and_preserves_dataframe_contract(self):
        scaler = FeatureGroupScaler(
            numeric_scaler=RobustScaler(),
            soil_weight=1.25,
            wilderness_weight=0.75,
        )
        cloned = clone(scaler)
        self.assertEqual(cloned.soil_weight, 1.25)
        transformed = cloned.fit_transform(_sample_frame())
        self.assertIsInstance(transformed, pd.DataFrame)
        self.assertEqual(list(transformed.columns), list(_sample_frame().columns))


if __name__ == "__main__":
    unittest.main()
