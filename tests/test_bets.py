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


def test_payout_outcomes_estimated_and_real():
    import numpy as np
    from keiba.bets import bet_probs, estimated_odds, payout_outcomes
    p = np.array([0.5, 0.3, 0.2])
    runners = [dict(num="1", tan="1.8", fuku="1.1"), dict(num="2", tan="3.5", fuku="1.4"), dict(num="3", tan="5.0", fuku="1.9")]
    bp = bet_probs(p)
    est = payout_outcomes("単勝", (0,), 0.5, runners, bp, False)
    assert est["src"] == "目安" and est["list"][0][2] == estimated_odds("単勝", 0.5) == 1.6
    real = payout_outcomes("単勝", (0,), 0.5, runners, bp, True)
    assert real["src"] == "実際" and real["list"][0][2] == 1.8
    cheer = payout_outcomes("応援馬券", (0,), 0.9, runners, bp, True)
    assert [o[0] for o in cheer["list"]] == ["1着", "2・3着"] and abs(cheer["list"][0][2] - (1.8 + 1.1) / 2) < 1e-9
    pair = payout_outcomes("馬連", (1, 0), 0.4, runners, bp, True, {"馬連": {(1, 2): 4.2}})
    assert pair["src"] == "実際" and pair["list"][0][2] == 4.2
