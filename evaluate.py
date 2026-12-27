"""
Leak-free evaluation of the XCS model (headless, no GUI). Works with any supported dataset.

    python evaluate.py holdout [file]   # held-out test split (the one the GUI uses), several seeds
    python evaluate.py cv      [file]   # repeated stratified 5-fold CV on all unique patients

`file` defaults to heart.csv next to this script. Protocol: duplicates are removed first;
imputation/scaling are fitted on the TRAINING part of every split/fold only; the test part
is used once, for scoring.
"""
import os, sys, random
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold

from data_loader import load_data, load_frame, Preprocessor
from xcs import XCS
from utils import compute_metrics, format_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = next((p for p in (os.path.join(HERE, "data", "heart.csv"), os.path.join(HERE, "heart.csv")) if os.path.exists(p)), None)
EPOCHS, POP = 70, 300


def train_xcs(A, y, seed, epochs=EPOCHS, pop=POP):
    random.seed(seed); np.random.seed(seed)
    m = XCS(A.shape[1], pop)
    for _ in range(epochs):
        for i in np.random.permutation(len(A)):
            m.train_on_sample(A[i], y[i])
    return m


def cross_validate_xcs(X, y, profile, n_splits=5, n_repeats=2, progress=None):
    """XCS only. Returns (list of metric dicts per fold, confusion matrix summed over folds)."""
    rows, cms = [], np.zeros((2, 2), int)
    folds = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=0).split(X, y)
    for k, (tr, te) in enumerate(folds):
        prep = Preprocessor(X.columns, profile=profile).fit(X.iloc[tr])     # fitted on the training fold only
        A, B = prep.transform(X.iloc[tr]), prep.transform(X.iloc[te])
        m = train_xcs(A, y[tr], seed=k)
        rows.append(compute_metrics(y[te], [m.predict(s) for s in B]))
        cms += rows[-1]["confusion_matrix"]
        if progress:
            progress(k, n_splits * n_repeats, rows[-1]["accuracy"])
    return rows, cms


def summarize(rows, keys=("accuracy", "precision", "recall", "f1")):
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in keys}


def holdout(path, seeds=range(10)):
    Xtr, Xte, ytr, yte, names, prep = load_data(path)
    print(f"Dataset: {os.path.basename(path)} | {prep.profile.summary()}")
    rows, shown = [], None
    for s in seeds:
        m = train_xcs(Xtr, ytr, s)
        p = [m.predict(x) for x in Xte]
        rows.append(compute_metrics(yte, p))
        shown = shown or (s, p)
    print(f"HELD-OUT TEST SET: {len(Xte)} unique patients never used in training ({EPOCHS} epochs, {len(list(seeds))} seeds)")
    for k in ("accuracy", "precision", "recall", "specificity", "f1"):
        v = np.array([r[k] for r in rows])
        print(f"  {k:<12} mean {v.mean():.3f}  std {v.std():.3f}  min {v.min():.3f}  max {v.max():.3f}")
    print(f"\nSeed {shown[0]} in detail:\n" + format_metrics(yte, shown[1], "XCS"))
    print(f"majority-class baseline accuracy: {max(yte.mean(), 1 - yte.mean()):.3f}")
    print(f"NOTE: with only {len(yte)} test patients one accuracy figure has a standard error of about "
          f"±{np.sqrt(.8 * .2 / len(yte)):.2f}; prefer `cv` for judging the model.")


def cv(path, n_splits=5, n_repeats=2):
    X, y, profile = load_frame(path)
    print(f"Dataset: {os.path.basename(path)} | {len(y)} unique patients | {profile.summary()}")
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    ref = {"majority class": None,
           "Decision Tree (reference)": lambda: DecisionTreeClassifier(max_depth=6, random_state=0),
           "Random Forest (reference)": lambda: RandomForestClassifier(100, random_state=0),
           "Logistic Regression (reference)": lambda: LogisticRegression(max_iter=1000)}
    res = {"XCS": []}; res.update({k: [] for k in ref})
    cms = np.zeros((2, 2), int)
    folds = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=0).split(X, y)
    for k, (tr, te) in enumerate(folds):
        prep = Preprocessor(X.columns, profile=profile).fit(X.iloc[tr])
        A, B = prep.transform(X.iloc[tr]), prep.transform(X.iloc[te])
        m = train_xcs(A, y[tr], seed=k)
        res["XCS"].append(compute_metrics(y[te], [m.predict(s) for s in B])); cms += res["XCS"][-1]["confusion_matrix"]
        for name, mk in ref.items():
            pred = np.full(len(te), int(y[tr].mean() >= .5)) if mk is None else mk().fit(A, y[tr]).predict(B)
            res[name].append(compute_metrics(y[te], pred))
        print(f"  fold {k}: XCS acc={res['XCS'][-1]['accuracy']:.3f}", flush=True)
    print(f"\nREPEATED STRATIFIED {n_splits}-FOLD CV x{n_repeats} (positive class = heart disease)")
    print(f"{'model':<34}{'accuracy':>16}{'precision':>16}{'recall':>16}{'F1':>16}")
    for name, rows in res.items():
        s = summarize(rows)
        print(f"{name:<34}" + "".join(f"{s[k][0]:.3f} ± {s[k][1]:.3f}".rjust(16) for k in s))
    print(f"\nXCS confusion matrix summed over the {n_splits*n_repeats} test folds [rows = true, cols = predicted; healthy, disease]:\n  {cms[0].tolist()}\n  {cms[1].tolist()}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "holdout"
    path = sys.argv[2] if len(sys.argv) > 2 else CSV
    holdout(path) if mode == "holdout" else cv(path)
