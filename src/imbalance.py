"""Leakage-safe random oversampling classifier wrapper.

Oversampling happens inside estimator.fit(), so when used by cross-validation
only the training fold is resampled. Validation and test rows remain untouched.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted


def _take_rows(X, indices):
    if hasattr(X, "iloc"):
        return X.iloc[indices]
    return X[indices]


class RandomOverSamplerClassifier(ClassifierMixin, BaseEstimator):
    """Wrap any sklearn classifier and randomly oversample minority classes."""

    def __init__(self, estimator, random_state: int = 42):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        y_array = np.asarray(y)
        if y_array.ndim != 1:
            raise ValueError("y must be one-dimensional.")
        classes, counts = np.unique(y_array, return_counts=True)
        if len(classes) < 2:
            raise ValueError("At least two target classes are required.")
        target_count = int(counts.max())
        rng = np.random.default_rng(self.random_state)
        sampled = []
        for label, count in zip(classes, counts):
            class_indices = np.flatnonzero(y_array == label)
            if count < target_count:
                extra = rng.choice(class_indices, size=target_count - int(count), replace=True)
                class_indices = np.concatenate([class_indices, extra])
            sampled.append(class_indices)
        indices = np.concatenate(sampled)
        rng.shuffle(indices)

        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(_take_rows(X, indices), y_array[indices])
        self.classes_ = np.asarray(getattr(self.estimator_, "classes_", classes))
        self.n_features_in_ = getattr(self.estimator_, "n_features_in_", getattr(X, "shape", [None, None])[1])
        self.sampled_class_counts_ = {str(label): target_count for label in classes}
        self.original_class_counts_ = {str(label): int(count) for label, count in zip(classes, counts)}
        self.n_samples_after_resampling_ = len(indices)
        return self

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        if not hasattr(self.estimator_, "predict_proba"):
            raise AttributeError(f"{type(self.estimator_).__name__} does not support predict_proba.")
        return self.estimator_.predict_proba(X)

    def decision_function(self, X):
        check_is_fitted(self, "estimator_")
        if not hasattr(self.estimator_, "decision_function"):
            raise AttributeError(f"{type(self.estimator_).__name__} does not support decision_function.")
        return self.estimator_.decision_function(X)
