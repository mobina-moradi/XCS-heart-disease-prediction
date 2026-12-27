"""
Regression tests for the bugs diagnosed in the original project.
Run:  python test_xcs.py        (or: pytest -q test_xcs.py)
"""
import os, random
import numpy as np
import pandas as pd

import xcs as X
from xcs import XCS
from rule import Rule
from genetic_algorithm import crossover, FITNESS_REDUCTION
import tempfile
import data_loader as D
from data_loader import load_data, load_frame, Preprocessor, read_table

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = next(p for p in (os.path.join(HERE, "data", "heart.csv"), os.path.join(HERE, "heart.csv")) if os.path.exists(p))


def _rule(action=1, cond=None, **kw):
    r = Rule.covering_rule(np.full(13, .5), action)
    r.condition = cond if cond is not None else [None] * 13
    for k, v in kw.items():
        setattr(r, k, v)
    return r


# ============================== DATA ==========================================
def test_no_identical_rows_between_train_and_test():
    Xtr, Xte, *_ = load_data(CSV)
    train = {tuple(np.round(r, 9)) for r in Xtr}
    assert not any(tuple(np.round(r, 9)) in train for r in Xte)          # was 98.5 % before the fix


def test_duplicates_removed_and_sizes():
    Xtr, Xte, ytr, yte, *_ = load_data(CSV)
    assert len(Xtr) + len(Xte) == len(read_table(CSV).drop_duplicates()) == 302


def test_labels_recoded_so_that_1_is_disease():
    *_, ytr, yte, _, _ = load_data(CSV)
    raw = read_table(CSV).drop_duplicates()
    disease_share = (raw["target"] == 0).mean()
    assert abs(np.concatenate([ytr, yte]).mean() - disease_share) < 1e-9


def test_preprocessor_is_fitted_on_training_data_only():
    Xtr, Xte, ytr, yte, names, prep = load_data(CSV)
    assert np.allclose(Xtr.min(0), 0) and np.allclose(Xtr.max(0), 1)        # train spans exactly [0,1]
    assert Xte.min() >= 0 and Xte.max() <= 1                                 # test is clipped, never rescaled
    # the stored statistics must be reproducible from the training rows alone
    raw = read_table(CSV).drop_duplicates().reset_index(drop=True)
    from sklearn.model_selection import train_test_split
    y = (raw.target == 0).astype(int)
    tr, _ = train_test_split(raw.drop("target", axis=1), test_size=.2, random_state=42, stratify=y)
    p2 = Preprocessor(names, profile=prep.profile).fit(tr)
    assert np.allclose(p2.data_min_, prep.data_min_) and np.allclose(p2.data_max_, prep.data_max_)


def test_single_patient_goes_through_the_same_pipeline_as_the_batch():
    *_, names, prep = load_data(CSV)
    raw = read_table(CSV).drop_duplicates().drop("target", axis=1)
    batch = prep.transform(raw)
    for i in (0, 7, 100):
        assert np.allclose(prep.transform([raw.iloc[i].tolist()])[0], batch[i])


def test_invalid_codes_are_treated_as_missing():
    *_, names, prep = load_data(CSV)
    row = [55, 1, 0, 130, 240, 0, 1, 150, 0, 1.0, 1, 4, 0]                  # ca=4, thal=0
    ok  = [55, 1, 0, 130, 240, 0, 1, 150, 0, 1.0, 1, float(prep.medians_["ca"]), float(prep.medians_["thal"])]
    assert np.allclose(prep.transform([row]), prep.transform([ok]))


def test_out_of_range_values_are_clipped_into_0_1():
    *_, names, prep = load_data(CSV)
    z = prep.transform([[200, 1, 0, 400, 900, 0, 1, 300, 0, 9.0, 1, 0, 2]])[0]
    assert z.min() >= 0 and z.max() <= 1


# ============================== XCS ===========================================
def _train(n_steps=3000, seed=0, N=100):
    random.seed(seed); np.random.seed(seed)
    Xtr, Xte, ytr, yte, *_ = load_data(CSV)
    m = XCS(13, N)
    for k in range(n_steps):
        i = k % len(Xtr)
        m.train_on_sample(Xtr[i], ytr[i])
    return m


def test_population_limit_is_respected_and_no_object_is_listed_twice():
    m = _train(N=100)
    assert m.micro_size() <= 100                                              # was 32 552 vs 300
    ids = [id(r) for r in m.population]
    assert len(ids) == len(set(ids))                                          # was 3 934 duplicates


def test_covering_represents_both_actions():
    m = XCS(13, 50)
    ms = m.get_match_set(np.full(13, .5))
    assert {r.action for r in ms} == {0, 1}                                   # was: only the true label, only if [M] empty
    assert all(r.matches(np.full(13, .5)) for r in ms)


def test_ga_offspring_is_a_new_classifier():
    random.seed(0)
    p = _rule(1, experience=99, numerosity=7, fitness=.9, correct_predictions=80)
    for _ in range(300):                                                      # covers crossover and no-crossover branches
        c = crossover(p, p, np.full(13, .5))
        assert c.experience == 0 and c.numerosity == 1 and c.correct_predictions == 0
        assert c.fitness <= .9 * FITNESS_REDUCTION + 1e-12


def test_subsumption_increments_numerosity_and_does_not_insert_a_second_entry():
    m = XCS(13, 100)
    general = _rule(1, experience=50, error=0.0, numerosity=1, timestamp=-1000)
    m.population = [general]
    m.time_step = 1000
    random.seed(1)
    X_cross = X.crossover
    X.crossover = lambda a, b, s: _rule(1, cond=[(0.2, 0.8)] + [None] * 12)   # a more specific child
    try:
        m._run_ga([general], np.full(13, .5))
    finally:
        X.crossover = X_cross
    assert len(m.population) == 1 and general.numerosity == 2


def test_ga_is_rate_limited_by_timestamps_not_by_experience():
    # parents are inaccurate (error > eps0) so they cannot subsume: a GA event => a new rule
    m = XCS(13, 100)
    m.time_step = 1000
    recent  = [_rule(1, timestamp=995, experience=0,   error=500.0) for _ in range(2)]
    m.population = list(recent)
    m._run_ga(recent, np.full(13, .5))
    assert len(m.population) == 2                                             # niche visited 5 steps ago: no GA
    old = [_rule(1, timestamp=0, experience=999, error=500.0) for _ in range(2)]   # huge experience, GA long overdue
    m.population = list(old)
    m._run_ga(old, np.full(13, .5))
    assert len(m.population) == 3 and all(r.timestamp == 1000 for r in old)   # old code compared time with experience


def test_ga_frequency_stays_bounded_over_a_long_run():
    random.seed(0); np.random.seed(0)
    Xtr, Xte, ytr, yte, *_ = load_data(CSV)
    m = XCS(13, 300); calls = []
    orig = X.crossover
    X.crossover = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    try:
        for ep in range(30):
            for i in np.random.permutation(len(Xtr)):
                m.train_on_sample(Xtr[i], ytr[i])
    finally:
        X.crossover = orig
    assert len(calls) / m.time_step < .65                                     # grew without bound before (13 % -> 47 % -> ...)


def test_fitness_is_relative_accuracy_within_the_action_set():
    m = XCS(13, 100)
    A = [_rule(1, error=0.0, prediction=1000.0, experience=100) for _ in range(4)]
    for _ in range(200):
        m._update_action_set(A, 1000.0, 1)
    assert abs(sum(r.fitness for r in A) - 1.0) < 1e-6                        # absolute accuracy gave 4 x 1.0
    good = _rule(1, error=0.0, prediction=1000.0, experience=100)
    bad  = _rule(1, error=0.0, prediction=1000.0, experience=100)
    B = [good, bad]
    rewards = iter([1000.0, 0.0] * 500)
    for _ in range(300):                                                      # `bad` is right only half of the time
        m._update_action_set([good], 1000.0, 1)
        m._update_action_set(B, next(rewards), 1)
    assert good.fitness > bad.fitness


def test_error_is_updated_with_the_old_prediction():
    m = XCS(13, 10)
    r = _rule(1, prediction=10.0, error=0.0, experience=0)
    m._update_action_set([r], 1000.0, 1)
    assert abs(r.error - 990.0) < 1e-9 and abs(r.prediction - 1000.0) < 1e-9  # first update: plain average


def test_predict_only_uses_rules_that_match():
    m = XCS(13, 10)
    m.class_counts = {0: 10, 1: 3}
    far = _rule(1, cond=[(0.0, 0.1)] * 13, fitness=1.0, prediction=1000.0, experience=99)
    m.population = [far]
    assert m.predict(np.ones(13)) == 0                                        # majority class; old code answered 1


def test_absent_action_is_not_read_as_zero_payoff():
    m = XCS(13, 10)
    hi = _rule(1, fitness=1.0, prediction=900.0, experience=99)
    lo = _rule(1, fitness=1.0, prediction=100.0, experience=99)
    m.population = [hi]
    assert m.predict(np.full(13, .5)) == 1
    m.population = [lo]
    assert m.predict(np.full(13, .5)) == 0                                    # "1 pays 100" => 0 is the better bet


def test_training_is_reproducible_with_a_seed():
    a, b = _train(1500, seed=5, N=80), _train(1500, seed=5, N=80)
    _, Xte, *_ = load_data(CSV)
    assert [a.predict(s) for s in Xte] == [b.predict(s) for s in Xte]


def test_xcs_learns_a_simple_synthetic_concept():
    random.seed(0); rng = np.random.RandomState(0)
    Xs = rng.rand(600, 13); ys = ((Xs[:, 0] > .5) & (Xs[:, 3] < .6)).astype(int)
    m = XCS(13, 200)
    for ep in range(15):
        for i in rng.permutation(400):
            m.train_on_sample(Xs[i], ys[i])
    assert m.evaluate(Xs[400:], ys[400:]) > .88


def test_xcs_clearly_beats_majority_class_on_held_out_unique_patients():
    random.seed(42); np.random.seed(42)
    Xtr, Xte, ytr, yte, *_ = load_data(CSV)
    m = XCS(13, 300)
    for ep in range(70):
        for i in np.random.permutation(len(Xtr)):
            m.train_on_sample(Xtr[i], ytr[i])
    majority = max(yte.mean(), 1 - yte.mean())
    assert m.evaluate(Xte, yte) > majority + 0.15


# ====================== DIFFERENT DATASET CODINGS ==============================
# The same patients are published with different codes (heart.csv vs the 297-row Cleveland
# upload). Nothing may be hard-coded for one of them: label direction, which codes mean
# "missing" and the category names must all follow the data.
def _to_cleveland_coding(df):
    """heart.csv -> the coding of heart_cleveland_upload.csv (same patients, other codes)."""
    d = df[df.thal != 0].copy()                        # the 2 'missing' rows (thal = 0)
    d["cp"]      = d.cp.map({0: 3, 1: 1, 2: 2, 3: 0})
    d["slope"]   = d.slope.map({0: 2, 1: 1, 2: 0})
    d["restecg"] = d.restecg.map({0: 2, 1: 0, 2: 1})
    d["thal"]    = d.thal.map({1: 1, 2: 0, 3: 2})      # normal becomes code 0 !
    d["target"]  = 1 - d.target                        # 1 = disease
    return d


def _write(df, name="d.csv"):
    p = os.path.join(tempfile.mkdtemp(), name)
    df.to_csv(p, index=False)
    return p


def test_heart_csv_profile_and_label_direction_are_detected():
    X, y, prof = load_frame(CSV)
    assert "heart.csv" in prof.name and prof.invalid_codes == {"ca": [4], "thal": [0]}
    raw = read_table(CSV).drop_duplicates()
    assert np.array_equal(y, (raw.target == 0).astype(int).values)            # 0 = disease in this file


def test_cleveland_coding_is_detected_and_thal_zero_is_a_real_value():
    conv = _to_cleveland_coding(read_table(CSV))
    X, y, prof = load_frame(_write(conv))
    assert "Cleveland" in prof.name and prof.invalid_codes == {"ca": [4]}      # thal = 0 is NOT missing
    assert prof.categories["thal"][0] == "Normal" and prof.categories["cp"][3] == "Asymptomatic"
    prep = Preprocessor(X.columns, profile=prof).fit(X)
    assert prep._as_frame(X)["thal"].isna().sum() == 0                         # old code: ~55 % of the rows
    assert (X["thal"] == 0).sum() > 100


def test_same_patients_get_the_same_disease_label_in_both_codings():
    orig = read_table(CSV).drop_duplicates().reset_index(drop=True)
    _, y1, _ = load_frame(_write(orig))
    conv = _to_cleveland_coding(read_table(CSV))
    _, y2, _ = load_frame(_write(conv))
    keep = orig.index[orig.thal != 0]
    assert np.array_equal(y1[keep], y2)                                        # old code: all labels inverted


def test_category_names_follow_the_profile():
    _, _, kag = load_frame(CSV)
    _, _, cle = load_frame(_write(_to_cleveland_coding(read_table(CSV))))
    assert kag.categories["thal"][2] == "Normal" and cle.categories["thal"][0] == "Normal"
    assert kag.categories["cp"][0] == "Asymptomatic" and cle.categories["cp"][3] == "Asymptomatic"


def test_unknown_coding_runs_in_generic_mode_without_imputing_anything():
    d = _to_cleveland_coding(read_table(CSV))
    d["cp"] = d.cp + 1                                                         # UCI-style 1..4
    d["thal"] = d.thal.map({0: 3, 1: 6, 2: 7})                                 # UCI-style 3 / 6 / 7
    X, y, prof = load_frame(_write(d))
    assert "unknown" in prof.name and prof.invalid_codes == {}
    prep = Preprocessor(X.columns, profile=prof).fit(X)
    assert np.isfinite(prep.transform(X)).all() and y.sum() > 100              # label direction still found


def test_target_column_may_be_called_condition_and_may_be_multiclass():
    d = _to_cleveland_coding(read_table(CSV)).rename(columns={"target": "condition"})
    X, y, _ = load_frame(_write(d))
    assert len(y) == len(X) and "condition" not in X.columns
    num = read_table(CSV).drop_duplicates().copy()
    num["target"] = np.where(num.target == 0, np.random.RandomState(0).randint(1, 5, len(num)), 0)   # UCI "num": 0 or 1-4
    _, y3, p3 = load_frame(_write(num))
    assert np.array_equal(y3, (num.target > 0).astype(int).values) and ">0" in p3.label_note


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print(f"PASS  {name}")
        except Exception as e:
            failed += 1; print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests)-failed}/{len(tests)} tests passed")
    raise SystemExit(1 if failed else 0)
