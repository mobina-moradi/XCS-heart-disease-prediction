import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score

CLASS_NAMES = ["Healthy", "Heart Disease"]          # label 0, label 1 (after data_loader re-coding)

# The meaning of the category codes depends on the dataset; it lives in the DatasetProfile
# (data_loader.py) that the Preprocessor carries, and decode_rule reads it from there.
CATEGORY_LABEL = {'sex': 'Sex', 'cp': 'ChestPain', 'fbs': 'FBS', 'restecg': 'RestECG',
                  'exang': 'ExAngina', 'slope': 'Slope', 'ca': 'Vessels', 'thal': 'Thal'}

CONTINUOUS_FMT = {          # name -> (label, unit, decimals)
    'age': ("Age", " yrs", 0), 'trestbps': ("BP", " mmHg", 0), 'chol': ("Chol", " mg/dl", 0),
    'thalach': ("MaxHR", " bpm", 0), 'oldpeak': ("ST-dep", "", 1),
}


def decode_rule(rule, feature_names, scaler=None):
    """Human-readable form of one XCS rule, in real (un-scaled) units."""
    categories = getattr(scaler, 'categories', None) or {}

    default_ranges = {
        'age':      [29.0,  77.0],  'sex':      [0.0,  1.0],
        'cp':       [0.0,   3.0],   'trestbps': [94.0, 200.0],
        'chol':     [126.0, 564.0], 'fbs':      [0.0,  1.0],
        'restecg':  [0.0,   2.0],   'thalach':  [71.0, 202.0],
        'exang':    [0.0,   1.0],   'oldpeak':  [0.0,  6.2],
        'slope':    [0.0,   2.0],   'ca':       [0.0,  3.0],
        'thal':     [0.0,   3.0],
    }

    if scaler is not None:
        feature_ranges = {
            name: [float(scaler.data_min_[i]), float(scaler.data_max_[i])]
            for i, name in enumerate(feature_names)
        }
    else:
        feature_ranges = default_ranges

    parts = []
    for name, cond in zip(feature_names, rule.condition):
        if cond is None:
            continue
        lo_n, hi_n = cond
        if lo_n <= 1e-9 and hi_n >= 1 - 1e-9:
            continue                                   # covers the whole range: no restriction
        mn, mx = feature_ranges.get(name, [0.0, 1.0])
        lo = mn + lo_n * (mx - mn)
        hi = mn + hi_n * (mx - mn)

        if name in categories:
            # list every category whose code lies inside [lo, hi]
            inside = [lbl for code, lbl in categories[name].items()
                      if lo - 1e-6 <= code <= hi + 1e-6]
            if not inside or len(inside) == len(categories[name]):
                continue
            parts.append(f"{CATEGORY_LABEL.get(name, name)}: " + " / ".join(inside))
        elif name in CONTINUOUS_FMT:
            label, unit, dec = CONTINUOUS_FMT[name]
            parts.append(f"{label}: {lo:.{dec}f}–{hi:.{dec}f}{unit}")
        else:
            parts.append(f"{name}: [{lo:.2f}–{hi:.2f}]")

    cond_text = " | ".join(parts) if parts else "(General)"
    diag = "🔴 HEART DISEASE" if rule.action == 1 else "🟢 HEALTHY"

    return (
        f"{diag}  [fit={rule.fitness:.3f} "
        f"acc={rule.accuracy()*100:.1f}% "
        f"exp={rule.experience}]\n"
        f"   IF {cond_text}\n"
        f"{'─'*65}"
    )


def compute_metrics(y_true, y_pred):
    """Accuracy, precision, recall (sensitivity), specificity, F1 for the DISEASE class + confusion matrix."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1], zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": float(p[0]), "recall": float(r[0]), "f1": float(f1[0]),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "confusion_matrix": cm,
    }


def format_metrics(y_true, y_pred, title="XCS"):
    """Text block with the metrics above (positive class = Heart Disease)."""
    m = compute_metrics(y_true, y_pred)
    cm = m["confusion_matrix"]
    return (
        f"[{title}]  n = {len(y_true)}\n"
        f"  Accuracy               : {m['accuracy']*100:6.2f}%\n"
        f"  Precision (disease)    : {m['precision']*100:6.2f}%\n"
        f"  Recall / Sensitivity   : {m['recall']*100:6.2f}%\n"
        f"  Specificity            : {m['specificity']*100:6.2f}%\n"
        f"  F1-score (disease)     : {m['f1']*100:6.2f}%\n"
        f"\n  Confusion matrix            predicted\n"
        f"                         Healthy   Disease\n"
        f"  true Healthy         {cm[0,0]:8d}  {cm[0,1]:8d}\n"
        f"  true Heart Disease   {cm[1,0]:8d}  {cm[1,1]:8d}\n"
    )
