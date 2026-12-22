# Feature Engineering and Preprocessing Guide

## What changed

The supervised algorithm notebooks now compare three fold-local feature representations:
- **basic**: hydrology distance, hillshade summaries, circular aspect encoding, road/fire distance ratio, and active soil/wilderness counts.
- **terrain**: basic features plus log-distance transforms, terrain gradients, slope cyclic encoding, elevation/hydrology relationships, and distance interactions.
- **landcover**: terrain features plus soil/wilderness interactions with elevation and slope.

The transformation is deterministic and row-wise. It is placed inside each scikit-learn Pipeline, so the same logic is applied during cross-validation, validation, and final inference without fitting transformations on held-out rows.

## Algorithm-specific search

| Notebook | Preprocessing / extraction choices |
|---|---|
| Linear Regression | Standard, Robust, and MinMax scaling; SelectKBest; PCA |
| Logistic Regression | Standard and Robust scaling; SelectKBest; PCA |
| SVM | StandardScaler and NumericScaler representations; variance filtering; SelectKBest; PCA; optional Nystroem RBF map |
| KNN | Standard, MinMax, and Robust scaling; variance filtering; SelectKBest; PCA |
| Naive Bayes | Distribution-appropriate Gaussian, non-negative, binary, and discretized representations; SelectKBest; PCA |
| Decision Tree / ensembles | Variance filtering; SelectKBest; PCA; scaling intentionally omitted for tree-based estimators |
| K-Means | Fold-local feature engineering, group-aware soil/wilderness scaling, variance filtering, and optional PCA |

## K-Means group-aware scaling

Soil and wilderness one-hot blocks are scaled separately from continuous numeric columns. Each categorical block is normalized by the square root of its width and receives a tunable group weight. This avoids letting the wide soil indicator block dominate Euclidean distance only because it contains more columns. The group weights and feature representation are searched using the training folds.

## Leakage and evaluation protocol

- Feature engineering, scaling, feature selection, and PCA are all pipeline steps.
- Any learned transformation is fitted only on the training portion of each CV fold.
- Hyperparameter/representation selection uses CV within the training split.
- Model-family selection uses the existing validation split.
- The final test split remains untouched until final evaluation.
- K-Means is unsupervised: Cover_Type is excluded from predictors and is used only for post-hoc external diagnostics, never for fitting or selecting clusters.

## Important interpretation

These changes expand the experiment search space; they do not establish that accuracy has improved. The new pipelines must be run in Full mode and compared against the previous saved results using the same held-out row IDs. Report Macro F1 and per-class recall alongside accuracy for classification, RMSE/MAE/R² for regression, and Silhouette/stability for clustering. Do not claim a gain until fresh Full-run metrics confirm it.