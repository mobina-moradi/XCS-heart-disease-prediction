"""
Data loading and preprocessing for the XCS heart-disease project.

The project works with the Cleveland heart-disease data in several published
versions. They contain the same patients but use DIFFERENT CODES, e.g.

                         heart.csv (1025 rows)        heart_cleveland_upload.csv (297 rows)
    target               0 = disease                  1 = disease
    thal                 1 fixed 2 normal 3 reversible    0 normal 1 fixed 2 reversible   (0 is VALID here)
    cp                   0 = asymptomatic             3 = asymptomatic
    slope                0 = downsloping              0 = upsloping

Nothing about a particular file is hard-coded any more. `load_frame` looks at the data
and builds a `DatasetProfile` (coding of the categorical columns, which codes mean
"missing", and which target value means disease). The profile travels with the
`Preprocessor`, so training, testing and the GUI "Predict" window all use it.

Common to every dataset
-----------------------
1. Exact duplicate rows are removed BEFORE the train/test split (heart.csv has 1025 rows
   but only 302 different patients; copies of one patient in both halves inflate accuracy).
2. Labels are returned as 1 = heart disease, 0 = healthy.
3. Imputation and scaling are fitted on the TRAINING split only.
4. One `Preprocessor.transform` is used for everything; values outside the training range
   are clipped to [0, 1].
"""
import os
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

TEST_SIZE  = 0.2
SPLIT_SEED = 42

# Manual override of the label direction. None = detect it from the data (recommended).
# Set to the raw target value that means "disease" if the automatic choice is wrong.
DISEASE_TARGET_VALUE = None

TARGET_NAMES = ("target", "condition", "num", "output")

# ─── categorical codings ──────────────────────────────────────────────────────
_BINARY = {
    'sex':   {0: "Female", 1: "Male"},
    'fbs':   {0: "≤120 mg/dl", 1: ">120 mg/dl"},
    'exang': {0: "No", 1: "Yes"},
}

# Kaggle "heart.csv" (1025 rows). Names inferred from category frequencies, which match
# the UCI codebook with a reversed coding (cp 0 -> 144 patients = UCI "asymptomatic").
_CATEGORIES_KAGGLE = {
    **_BINARY,
    'cp':      {0: "Asymptomatic", 1: "Atypical angina", 2: "Non-anginal pain", 3: "Typical angina"},
    'restecg': {0: "LV hypertrophy", 1: "Normal", 2: "ST-T abnormality"},
    'slope':   {0: "Downsloping", 1: "Flat", 2: "Upsloping"},
    'ca':      {0: "0", 1: "1", 2: "2", 3: "3"},
    'thal':    {1: "Fixed defect", 2: "Normal", 3: "Reversible defect"},
}
# "heart_cleveland_upload.csv" (297 rows): UCI codes shifted down by one.
_CATEGORIES_CLEVELAND = {
    **_BINARY,
    'cp':      {0: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 3: "Asymptomatic"},
    'restecg': {0: "Normal", 1: "ST-T abnormality", 2: "LV hypertrophy"},
    'slope':   {0: "Upsloping", 1: "Flat", 2: "Downsloping"},
    'ca':      {0: "0", 1: "1", 2: "2", 3: "3"},
    'thal':    {0: "Normal", 1: "Fixed defect", 2: "Reversible defect"},
}

# Two real patients of each file (13 features, same column order), picked by clinical
# profile for the GUI's "example" buttons: young / high max-HR / no exercise angina vs.
# older / low max-HR / exercise angina / 2 blocked vessels / reversible defect.
_EXAMPLES_KAGGLE = {
    'healthy': [44, 1, 1, 120, 220, 0, 1, 170, 0, 0.0, 2, 0, 2],
    'sick':    [58, 1, 0, 128, 259, 0, 0, 130, 1, 3.0, 1, 2, 3],
}
_EXAMPLES_CLEVELAND = {
    'healthy': [46, 0, 1, 105, 204, 0, 0, 172, 0, 0.0, 0, 0, 0],
    'sick':    [67, 1, 3, 120, 229, 0, 2, 129, 1, 2.6, 1, 2, 2],
}


@dataclass
class DatasetProfile:
    name: str
    categories: dict                                   # feature -> {code: label}
    invalid_codes: dict = field(default_factory=dict)  # feature -> codes that mean "missing"
    examples: dict = field(default_factory=dict)       # {'healthy': [...], 'sick': [...]} or empty
    label_note: str = ""                               # how the label direction was chosen

    def summary(self):
        return f"{self.name}; {self.label_note}" if self.label_note else self.name


def detect_profile(X):
    """Recognise the coding of the categorical columns from the data itself."""
    if {'cp', 'thal'} <= set(X.columns):
        thal_codes = set(X['thal'].dropna().unique())
        cp_mode    = X['cp'].value_counts().idxmax()          # asymptomatic is the most common type
        if 3 in thal_codes and cp_mode == 0:
            # thal 1/2/3; the 2 rows with thal = 0 and ca = 4 are UCI "missing" values
            return DatasetProfile("heart.csv coding (Kaggle, 1025 rows)", _CATEGORIES_KAGGLE,
                                  {'ca': [4], 'thal': [0]}, _EXAMPLES_KAGGLE)
        if thal_codes <= {0, 1, 2} and cp_mode == 3:
            # thal 0 = normal is a REAL value here, only ca = 4 would be missing
            return DatasetProfile("Cleveland upload coding (297 rows)", _CATEGORIES_CLEVELAND,
                                  {'ca': [4]}, _EXAMPLES_CLEVELAND)
    return DatasetProfile("unknown coding (generic mode: no code is treated as missing)", dict(_BINARY))


# Expected direction of (mean | positive) - (mean | negative) when "positive" = disease
_DISEASE_INDICATORS = {'thalach': -1, 'oldpeak': +1, 'exang': +1, 'ca': +1}


def infer_disease_is_high(X, y_high):
    """
    Which of the two target values means disease? Disease patients have a LOWER max heart rate
    and HIGHER ST depression, exercise angina and number of blocked vessels. Returns
    (is_high_value_disease or None, score, number_of_indicators); |score| == n is unanimous.
    """
    score = n = 0
    for col, sign in _DISEASE_INDICATORS.items():
        if col in X.columns:
            diff = X.loc[y_high == 1, col].mean() - X.loc[y_high == 0, col].mean()
            if np.isfinite(diff) and diff != 0:
                score += sign * (1 if diff > 0 else -1)
            n += 1
    if n >= 2 and score >= 2:
        return True, score, n
    if n >= 2 and score <= -2:
        return False, score, n
    return None, score, n


class Preprocessor:
    """
    invalid code -> NaN -> median imputation -> MinMax scaling to [0, 1].
    Every statistic is learned in `fit` (training data only). Exposes `data_min_` /
    `data_max_` (for utils.decode_rule) and the dataset `profile`.
    """

    def __init__(self, feature_names, invalid_codes=None, profile=None):
        self.feature_names = list(feature_names)
        self.invalid_codes = dict(invalid_codes if invalid_codes is not None
                                  else (profile.invalid_codes if profile else {}))
        self.profile = profile
        self.medians_ = None
        self._scaler = MinMaxScaler(clip=True)

    @property
    def categories(self):
        return self.profile.categories if self.profile else {}

    def _as_frame(self, X):
        if isinstance(X, pd.DataFrame):
            frame = X[self.feature_names].astype(float).copy()
        else:
            frame = pd.DataFrame(np.asarray(X, dtype=float), columns=self.feature_names)
        for col, bad in self.invalid_codes.items():
            if col in frame.columns:
                frame.loc[frame[col].isin(bad), col] = np.nan
        return frame

    def fit(self, X):
        frame = self._as_frame(X)
        self.medians_ = frame.median()
        self._scaler.fit(frame.fillna(self.medians_))
        return self

    def transform(self, X):
        return self._scaler.transform(self._as_frame(X).fillna(self.medians_))

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    @property
    def data_min_(self):
        return self._scaler.data_min_

    @property
    def data_max_(self):
        return self._scaler.data_max_


def read_table(path):
    """Read the dataset from .csv or Excel (.xlsx / .xls)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path)


def load_frame(path, verbose=False):
    """
    Read a dataset and return (X: DataFrame of features, y: array with 1 = disease, profile).
    No scaling and no splitting happens here.
    """
    df = read_table(path)
    tcol = next((c for c in TARGET_NAMES if c in df.columns), None)
    if tcol is None:
        raise ValueError(f"No target column found. Expected one of {TARGET_NAMES}; columns: {list(df.columns)}")

    n_raw = len(df)
    df = df.drop_duplicates().reset_index(drop=True)             # FIX: copies of a patient must not straddle train/test
    if verbose:
        print(f"[DATA] Rows: {n_raw} -> {len(df)} after removing {n_raw - len(df)} exact duplicates")

    X = df.drop(columns=[tcol])
    bad = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if bad:
        raise ValueError(f"Non-numeric feature columns are not supported: {bad}")
    if X.isnull().any().any() and verbose:
        print("[DATA] Missing values found; they are imputed with training medians.")

    profile = detect_profile(X)
    t = df[tcol]

    if DISEASE_TARGET_VALUE is not None:                          # manual override
        y = (t == DISEASE_TARGET_VALUE).astype(int)
        profile.label_note = f"{tcol}={DISEASE_TARGET_VALUE} = disease (set manually)"
    elif t.nunique() > 2:                                         # UCI 'num': 0 = none, 1-4 = disease
        y = (t > 0).astype(int)
        profile.label_note = f"{tcol}>0 = disease"
    else:
        low, high = sorted(t.unique())
        y_high = (t == high).astype(int)
        is_high, score, n = infer_disease_is_high(X, y_high)
        if is_high is None:
            is_high = True
            profile.label_note = (f"{tcol}={high} = disease (ASSUMED: clinical indicators are inconclusive, "
                                  f"set data_loader.DISEASE_TARGET_VALUE if wrong)")
        else:
            profile.label_note = (f"{tcol}={high if is_high else low} = disease "
                                  f"(detected: {abs(score)}/{n} clinical indicators agree)")
        y = y_high if is_high else 1 - y_high

    if verbose:
        print("[DATA] Profile:", profile.summary())
        print("[DATA] Class distribution (1 = disease):", y.value_counts().sort_index().to_dict())
    return X, y.values, profile


def load_data(path, verbose=False):
    """
    Returns (X_train, X_test, y_train, y_test, feature_names, preprocessor).
    X_* are scaled to [0, 1]; y_* use 1 = heart disease, 0 = healthy.
    """
    X, y, profile = load_frame(path, verbose=verbose)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y
    )

    # imputation/scaling learned from the training split only
    prep = Preprocessor(X.columns, profile=profile).fit(X_train)
    X_train_s = prep.transform(X_train)
    X_test_s  = prep.transform(X_test)

    # keep a copy next to the data for external use (non-fatal if the folder is read-only)
    try:
        path_out = os.path.join(os.path.dirname(os.path.abspath(path)), "preprocessor.pkl")
        joblib.dump(prep, path_out)
        if verbose:
            print(f"[DATA] Preprocessor saved: {path_out}")
    except OSError as e:
        if verbose:
            print(f"[DATA] Could not save preprocessor ({e}); continuing.")

    return X_train_s, X_test_s, y_train, y_test, X.columns, prep
