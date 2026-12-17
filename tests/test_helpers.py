import sys
from pathlib import Path
import unittest
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data_validation import validate_feature_frame, target_free_features
from src.evaluation import classification_metrics, regression_metrics
from src.feature_engineering import ForestFeatureEngineer
from src.imbalance import RandomOverSamplerClassifier
from src.monitoring import population_stability_index, categorical_prediction_drift, feature_drift_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

class HelperTests(unittest.TestCase):
    def test_feature_validation_orders_columns(self):
        frame=pd.DataFrame({"b":[2,3],"a":[1,4],"extra":[9,9]})
        out=validate_feature_frame(frame,["a","b"])
        self.assertEqual(list(out.columns),["a","b"])
    def test_feature_validation_rejects_missing(self):
        with self.assertRaises(ValueError):
            validate_feature_frame(pd.DataFrame({"a":[1]}),["a","b"])
    def test_feature_validation_rejects_non_numeric_values(self):
        with self.assertRaises(ValueError):
            validate_feature_frame(pd.DataFrame({"a": [1, "bad"]}), ["a"])

    def test_feature_validation_rejects_infinite_values(self):
        with self.assertRaises(ValueError):
            validate_feature_frame(pd.DataFrame({"a": [1, float("inf")]}), ["a"])

    def test_feature_validation_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            validate_feature_frame(pd.DataFrame({"a": []}), ["a"])

    def test_target_free_features(self):
        frame=pd.DataFrame({"Elevation":[1],"Cover_Type":[2],"x":[3]})
        self.assertEqual(list(target_free_features(frame).columns),["x"])
    def test_feature_engineering_adds_expected_columns(self):
        frame = pd.DataFrame({
            "Aspect": [0, 90], "Slope": [10, 20],
            "Horizontal_Distance_To_Hydrology": [3, 4],
            "Vertical_Distance_To_Hydrology": [4, 3],
            "Hillshade_9am": [100, 120], "Hillshade_Noon": [110, 130],
            "Hillshade_3pm": [90, 140], "Horizontal_Distance_To_Roadways": [100, 200],
            "Horizontal_Distance_To_Fire_Points": [50, 100],
            "Soil_Type_1": [1, 0], "Soil_Type_2": [0, 1],
            "Wilderness_Area_1": [1, 0],
        })
        transformed = ForestFeatureEngineer().fit_transform(frame)
        self.assertAlmostEqual(transformed.loc[0, "Hydrology_Euclidean_Distance"], 5.0)
        self.assertIn("Aspect_Sin", transformed.columns)
        self.assertIn("Hillshade_Range", transformed.columns)
        self.assertIn("Active_Soil_Type_Count", transformed.columns)

    def test_random_oversampler_balances_training_rows(self):
        X = pd.DataFrame({"x": [0, 1, 2, 3], "z": [0, 1, 0, 1]})
        y = [0, 0, 0, 1]
        model = RandomOverSamplerClassifier(DecisionTreeClassifier(random_state=42), random_state=42)
        model.fit(X, y)
        self.assertEqual(model.n_samples_after_resampling_, 6)
        self.assertEqual(set(model.classes_), {0, 1})
        self.assertEqual(len(model.predict(X)), 4)

    def test_random_oversampler_works_inside_cross_validation(self):
        X = pd.DataFrame({"x": range(12), "z": [0, 1] * 6})
        y = [0] * 8 + [1] * 4
        model = RandomOverSamplerClassifier(DecisionTreeClassifier(random_state=42), random_state=42)
        scores = cross_val_score(
            model, X, y,
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            scoring="f1_macro",
        )
        self.assertEqual(len(scores), 3)
        self.assertTrue(all(0.0 <= score <= 1.0 for score in scores))

    def test_drift_metrics_identical_and_shifted(self):
        same = population_stability_index([1, 2, 3, 4], [1, 2, 3, 4])
        shifted = population_stability_index([1, 2, 3, 4], [10, 11, 12, 13])
        self.assertAlmostEqual(same, 0.0, places=5)
        self.assertGreater(shifted, same)
        psi, table = categorical_prediction_drift([1, 1, 2, 2], [1, 1, 1, 2])
        self.assertGreaterEqual(psi, 0.0)
        self.assertEqual(len(table), 2)

    def test_metric_helpers(self):
        c=classification_metrics([1,1,2,2],[1,2,2,2])
        self.assertIn("f1_macro",c)
        r=regression_metrics([1,2,3],[1,2,2])
        self.assertAlmostEqual(r["RMSE"],(1/3)**0.5)

if __name__=="__main__": unittest.main()
