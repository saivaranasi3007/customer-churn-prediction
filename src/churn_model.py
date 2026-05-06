"""
Reusable training and evaluation helpers for the churn project.

The notebook imports from this module so the three models (Logistic
Regression, Random Forest, XGBoost) share the same fit/score path.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)


@dataclass
class ModelResult:
    name: str
    model: object
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    y_pred: np.ndarray
    y_proba: np.ndarray

    def as_row(self) -> dict:
        return {
            "model": self.name,
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "roc_auc": round(self.roc_auc, 4),
        }


def train_and_evaluate(name, model, X_train, y_train, X_test, y_test):
    """Fit a model, run it on the test set, and return all the metrics
    we care about in one struct.

    The model only needs to expose .fit, .predict, and .predict_proba —
    that covers sklearn estimators and XGBoost's sklearn wrapper.
    """
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return ModelResult(
        name=name,
        model=model,
        accuracy=accuracy_score(y_test, y_pred),
        precision=precision_score(y_test, y_pred),
        recall=recall_score(y_test, y_pred),
        f1=f1_score(y_test, y_pred),
        roc_auc=roc_auc_score(y_test, y_proba),
        y_pred=y_pred,
        y_proba=y_proba,
    )


def results_table(results):
    """Turn a list of ModelResult into a tidy comparison DataFrame."""
    return pd.DataFrame([r.as_row() for r in results]).set_index("model")


def roc_points(y_test, y_proba):
    """Thin wrapper so the notebook can plot ROC curves without
    importing sklearn directly."""
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    return fpr, tpr


def confusion(y_test, y_pred):
    return confusion_matrix(y_test, y_pred)


def feature_importance(model, feature_names, top_n=15):
    """Return a sorted DataFrame of the top N features for any
    tree-based model that exposes .feature_importances_."""
    importances = model.feature_importances_
    df = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    )
    return df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
