"""Class order and probability lookup shared with offline training."""
LABELS = ("clean", "worn")


def worn_probability(model, features):
    return model.predict_proba(features)[:, list(model.classes_).index("worn")]
