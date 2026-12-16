import os, subprocess, sys
import numpy as np
from keiba.features import build_dataset, read_races, FEATURES
from keiba.model import ConditionalLogit, softmax

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "synthetic_history.csv")

def test_softmax_sums_to_one():
    assert abs(softmax(np.array([1.0, 2.0, 3.0])).sum() - 1) < 1e-9

def test_features_standardized():
    _, rows, X, win = build_dataset(read_races(FIX))[0]
    assert X.shape == (len(rows), len(FEATURES)) and win is not None
    assert np.allclose(X.mean(axis=0), 0, atol=1e-9)

def test_fit_beats_random():
    ds = [(X, w) for _, _, X, w in build_dataset(read_races(FIX))]
    m = ConditionalLogit(1.0).fit(ds)
    hits = sum(int(np.argmax(m.predict_proba(X)) == w) for X, w in ds)
    assert hits / len(ds) > 1 / 14

def test_backtest_smoke():
    from keiba.backtest import run
    assert run(FIX) is not None
