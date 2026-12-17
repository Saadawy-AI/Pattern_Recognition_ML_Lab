"""Model-agnostic feature importance and SHAP explanations for ForestIQ."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def permutation_importance_report(
    model,
    X: pd.DataFrame,
    y,
    task: str = "classification",
    n_repeats: int = 3,
    random_state: int = 42,
) -> pd.DataFrame:
    """Calculate held-out permutation importance using task-appropriate scoring."""
    if X.empty:
        raise ValueError("The evaluation feature sample is empty.")
    if len(X) != len(y):
        raise ValueError("Features and target must have the same number of rows.")
    scoring = "f1_macro" if task == "classification" else "neg_root_mean_squared_error"
    result = permutation_importance(
        model, X, y, scoring=scoring, n_repeats=n_repeats,
        random_state=random_state, n_jobs=1,
    )
    report = pd.DataFrame({
        "feature": X.columns.astype(str),
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })
    return report.sort_values("importance_mean", ascending=False, ignore_index=True)


def shap_local_explanation(model, background: pd.DataFrame, row: pd.DataFrame):
    """Return model-agnostic SHAP values for one row.

    For classifiers with probabilities, explains the predicted-class probability.
    For margin-based classifiers, explains the predicted class's decision margin.
    """
    try:
        import shap
    except ImportError as exc:
        raise ImportError("SHAP is not installed. Install it with: pip install shap") from exc

    if background.empty or row.empty or len(row) != 1:
        raise ValueError("Provide a non-empty background and exactly one row to explain.")

    predicted_label = np.asarray(model.predict(row)).reshape(-1)[0]
    classes = getattr(model, "classes_", None)
    output_index = None

    if hasattr(model, "predict_proba"):
        prediction_fn = model.predict_proba
        raw_output = np.asarray(prediction_fn(row))
        output_index = int(np.argmax(raw_output[0]))
        if classes is not None:
            predicted_label = classes[output_index]
        explanation_target = "predicted class probability"
    elif hasattr(model, "decision_function"):
        raw_output = np.asarray(model.decision_function(row))
        if raw_output.ndim == 2:
            output_index = int(np.argmax(raw_output[0]))
            if classes is not None:
                predicted_label = classes[output_index]
            prediction_fn = model.decision_function
        elif raw_output.ndim == 1 and classes is not None:
            output_index = int(np.where(classes == predicted_label)[0][0])
            sign = 1.0 if output_index == 1 else -1.0
            prediction_fn = lambda values: sign * np.asarray(model.decision_function(values))
        else:
            prediction_fn = model.decision_function
        explanation_target = "predicted class decision margin"
    else:
        prediction_fn = model.predict
        explanation_target = "model prediction"

    explainer = shap.Explainer(
        prediction_fn,
        shap.maskers.Independent(background),
        algorithm="permutation",
    )
    explanation = explainer(row, max_evals=2 * row.shape[1] + 1)
    values = np.asarray(explanation.values)

    if values.ndim == 3:
        values = values[0, :, output_index]
    elif values.ndim == 2:
        values = values[0]
    else:
        values = values.reshape(-1)

    report = pd.DataFrame({
        "feature": row.columns.astype(str),
        "shap_value": values.astype(float),
    })
    report["abs_shap_value"] = report["shap_value"].abs()
    report = report.sort_values("abs_shap_value", ascending=False, ignore_index=True)
    return report, predicted_label, explanation_target


def local_perturbation_explanation(model, background: pd.DataFrame, row: pd.DataFrame) -> pd.DataFrame:
    """Fast one-feature-at-a-time sensitivity explanation against a reference row.

    Each feature is replaced by its median (numeric) or mode (categorical) in the
    background data. This is a sensitivity analysis, not an additive attribution.
    """
    if background.empty or row.empty or len(row) != 1:
        raise ValueError("Provide a non-empty background and exactly one row to explain.")

    numeric_columns = row.select_dtypes(include=np.number).columns
    row = row.astype({column: float for column in numeric_columns})
    background = background.astype({column: float for column in numeric_columns})
    reference = background.reindex(columns=row.columns)
    baseline = row.copy()
    for feature in row.columns:
        if pd.api.types.is_numeric_dtype(reference[feature]):
            baseline.loc[:, feature] = reference[feature].median()
        else:
            modes = reference[feature].mode(dropna=True)
            baseline.loc[:, feature] = modes.iloc[0] if not modes.empty else row.iloc[0][feature]

    predicted_label = np.asarray(model.predict(row)).reshape(-1)[0]
    classes = getattr(model, "classes_", None)

    def target_score(values):
        if hasattr(model, "predict_proba"):
            class_index = int(np.where(classes == predicted_label)[0][0])
            return float(np.asarray(model.predict_proba(values))[0, class_index])
        if hasattr(model, "decision_function"):
            decision = np.asarray(model.decision_function(values))
            if decision.ndim == 2:
                class_index = int(np.where(classes == predicted_label)[0][0])
                return float(decision[0, class_index])
            class_index = int(np.where(classes == predicted_label)[0][0])
            return float(decision.reshape(-1)[0] * (1.0 if class_index == 1 else -1.0))
        return float(np.asarray(model.predict(values)).reshape(-1)[0])

    actual_score = target_score(row)
    rows = []
    for feature in row.columns:
        perturbed = row.copy()
        perturbed.loc[:, feature] = baseline.iloc[0][feature]
        changed_score = target_score(perturbed)
        rows.append({
            "feature": str(feature),
            "score_change_when_replaced": actual_score - changed_score,
            "abs_effect": abs(actual_score - changed_score),
        })
    return pd.DataFrame(rows).sort_values("abs_effect", ascending=False, ignore_index=True)
