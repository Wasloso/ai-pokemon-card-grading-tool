from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LABELS = ("clean", "worn")
C_VALUES = (0.01, 0.1, 1.0, 10.0)

def build_classifier(c=1.0, balanced=False):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=c, class_weight="balanced" if balanced else None,
            solver="lbfgs", max_iter=2000, random_state=42,
        )),
    ])

def worn_probability(model, features):
    return model.predict_proba(features)[:, list(model.classes_).index("worn")]

def evaluate_classifier(model, features, labels):
    predicted = model.predict(features)
    probability = worn_probability(model, features)
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, labels=LABELS, average="macro", zero_division=0)),
        "worn_precision": float(precision_score(labels, predicted, pos_label="worn", zero_division=0)),
        "worn_recall": float(recall_score(labels, predicted, pos_label="worn", zero_division=0)),
        "worn_f1": float(f1_score(labels, predicted, pos_label="worn", zero_division=0)),
        "roc_auc": float(roc_auc_score(labels == "worn", probability)),
        "average_precision": float(average_precision_score(labels == "worn", probability)),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=LABELS).tolist(),
    }

def fit_candidates(x_train, y_train, x_valid, y_valid):
    for labels in (y_train, y_valid):
        if set(labels) != set(LABELS):
            raise ValueError("Training and validation must each contain both classes")
    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    baseline_metrics = evaluate_classifier(baseline, x_valid, y_valid)
    candidates = []
    best_model, best = None, None
    for balanced in (False, True):
        for c in C_VALUES:
            model = build_classifier(c, balanced).fit(x_train, y_train)
            result = {
                "C": c,
                "class_weight": "balanced" if balanced else None,
                "iterations": int(model.named_steps["classifier"].n_iter_.max()),
                "validation": evaluate_classifier(model, x_valid, y_valid),
            }
            candidates.append(result)
            if best is None or result["validation"]["macro_f1"] > best["validation"]["macro_f1"]:
                best, best_model = result, model
    return best_model, best, candidates, baseline_metrics
