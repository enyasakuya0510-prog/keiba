import numpy as np
from keiba.bets import bet_probs, is_hit

def test_probabilities_sum():
    p = np.array([0.4, 0.3, 0.2, 0.1, 0.0 + 1e-9])
    p = p / p.sum()
    b = bet_probs(p, gates=[1, 1, 2, 3, 4])
    for bet in ("単勝", "馬単", "馬連", "3連単", "3連複", "枠連"):
        assert abs(sum(b[bet].values()) - 1) < 1e-6, bet
    assert abs(sum(b["複勝"].values()) - 2) < 1e-6   # 5頭立て: 2着まで
    assert abs(sum(b["ワイド"].values()) - 3) < 1e-6  # 3着内の2頭組は3通り

def test_is_hit():
    fin = [2, 1, 3, 4]
    assert is_hit("馬単", (1, 0), fin) and not is_hit("馬単", (0, 1), fin)
    assert is_hit("3連複", (0, 1, 2), fin) and is_hit("ワイド", (0, 2), fin)
    assert is_hit("枠連", (1, 1), fin, gates=[1, 1, 2, 2])
