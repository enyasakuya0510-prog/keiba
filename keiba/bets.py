"""勝率から各券種の的中確率を計算する。

2・3着は Benter 補正つきの Harville 法: 2着は残りの馬の 勝率^λ2、3着は 勝率^λ3 に比例。
λ<1 は人気馬の2・3着を控えめに見る補正(素の Harville 法は人気馬を高めに見積もる)。
λ は過去の重賞1,915レースの実際の2・3着から推定した値(keiba/calib.json)。"""
import json
import os
from itertools import combinations, permutations

import numpy as np

try:
    with open(os.path.join(os.path.dirname(__file__), "calib.json"), encoding="utf-8") as _f:
        CALIB = json.load(_f)["market"]
except (OSError, KeyError, ValueError):
    CALIB = dict(lam2=1.0, lam3=1.0)

BET_TYPES = ["単勝", "複勝", "応援馬券", "枠連", "馬連", "馬単", "ワイド", "3連複", "3連単"]


def order_probs(p, lam2=None, lam3=None):
    """-> (P1[i], P12[i,j], P123[i,j,k]) 着順の同時確率。"""
    lam2 = CALIB["lam2"] if lam2 is None else lam2
    lam3 = CALIB["lam3"] if lam3 is None else lam3
    p = np.asarray(p, float)
    n = len(p)
    q2, q3 = p ** lam2, p ** lam3
    rest1 = np.clip(q2.sum() - q2, 1e-12, None)
    P12 = p[:, None] * q2[None, :] / rest1[:, None]
    np.fill_diagonal(P12, 0)
    rest2 = np.clip(q3.sum() - q3[:, None] - q3[None, :], 1e-12, None)
    P123 = P12[:, :, None] * q3[None, None, :] / rest2[:, :, None]
    idx = np.arange(n)
    P123[idx, :, idx] = 0
    P123[:, idx, idx] = 0
    P123[idx, idx, :] = 0
    return p, P12, P123


def bet_probs(p, gates=None, lam2=None, lam3=None):
    """券種 -> {組(馬のindexのtuple, 枠連は枠番のtuple): 的中確率}。"""
    n = len(p)
    P1, P12, P123 = order_probs(p, lam2, lam3)
    places = 2 if n <= 7 else 3  # 7頭以下は複勝2着まで
    top3 = P123.sum(axis=(1, 2)) + P123.sum(axis=(0, 2)) + P123.sum(axis=(0, 1))
    top2 = P12.sum(axis=1) + P12.sum(axis=0)
    out = {
        "単勝": {(i,): P1[i] for i in range(n)},
        "複勝": {(i,): (top3 if places == 3 else top2)[i] for i in range(n)},
        "馬単": {(i, j): P12[i, j] for i, j in permutations(range(n), 2)},
        "馬連": {(i, j): P12[i, j] + P12[j, i] for i, j in combinations(range(n), 2)},
        "3連単": {(i, j, k): P123[i, j, k] for i, j, k in permutations(range(n), 3)},
        "3連複": {c: sum(P123[a, b, d] for a, b, d in permutations(c)) for c in combinations(range(n), 3)},
    }
    wide = {}
    for i, j in combinations(range(n), 2):
        # i と j が両方3着以内: 3連の同時確率のうち i, j を含むもの
        m = P123[[i, j]][:, [i, j]].sum() + P123[i, :, j].sum() + P123[j, :, i].sum() \
            + P123[:, i, j].sum() + P123[:, j, i].sum()
        wide[(i, j)] = m
    out["ワイド"] = wide
    # 応援馬券 = 同じ馬の単勝+複勝。「当たり」は複勝が当たること(単勝も当たれば両方)
    out["応援馬券"] = dict(out["複勝"])
    if gates is not None and all(g for g in gates):
        wk = {}
        for (i, j), v in out["馬連"].items():
            key = tuple(sorted((int(gates[i]), int(gates[j]))))
            wk[key] = wk.get(key, 0) + v
        out["枠連"] = wk
    return out


def top_picks(probs, k=3):
    return sorted(probs.items(), key=lambda kv: -kv[1])[:k]


def is_hit(bet, combo, finish, gates=None):
    """finish: 各馬の着順(int または None)。combo は index の tuple(枠連は枠番)。"""
    pos = {f: i for i, f in enumerate(finish) if f}
    first, second, third = pos.get(1), pos.get(2), pos.get(3)
    places = 2 if len(finish) <= 7 else 3
    if bet == "単勝":
        return combo[0] == first
    if bet in ("複勝", "応援馬券"):
        return finish[combo[0]] is not None and finish[combo[0]] <= places
    if bet == "馬単":
        return combo == (first, second)
    if bet == "馬連":
        return set(combo) == {first, second}
    if bet == "ワイド":
        return all(finish[i] is not None and finish[i] <= 3 for i in combo)
    if bet == "3連単":
        return combo == (first, second, third)
    if bet == "3連複":
        return set(combo) == {first, second, third}
    if bet == "枠連":
        return gates is not None and tuple(sorted((int(gates[first]), int(gates[second])))) == tuple(combo)
    raise ValueError(bet)


# JRAの払戻率(控除後に払い戻される割合)
RETURN_RATE = {"単勝": 0.80, "複勝": 0.80, "応援馬券": 0.80, "枠連": 0.775, "馬連": 0.775, "ワイド": 0.775,
               "馬単": 0.75, "3連複": 0.75, "3連単": 0.725}


def estimated_odds(bet, prob):
    """確率から見たオッズの目安(払戻率 / 確率)。実際のオッズは人気の偏りで上下する。"""
    if not prob:
        return None
    return max(1.0, round(RETURN_RATE[bet] / prob, 1))


def payout_outcomes(bet, c, prob, runners, bp, has_odds, pair_odds=None):
    """賭け金1円あたりの払戻 -> dict(src=実際/目安, list=[(場合, 確率, 倍率)])。
    応援馬券は賭け金を単勝と複勝に半分ずつ。"""
    def real(i, key):
        try:
            return float(runners[i][key]) if has_odds and runners[i].get(key) else None
        except (TypeError, ValueError):
            return None
    if bet in ("単勝", "複勝", "応援馬券"):
        i = c[0]
        pw = float(bp["単勝"][(i,)])
        pp = float(bp["複勝"][(i,)])
        tan, fuku = real(i, "tan"), real(i, "fuku")
        src = "実際" if (tan if bet == "単勝" else fuku) else "目安"
        tan = tan or estimated_odds("単勝", pw)
        fuku = fuku or estimated_odds("複勝", pp)
        if bet == "単勝":
            return dict(src=src, list=[("当たり", pw, tan)])
        if bet == "複勝":
            return dict(src=src, list=[("当たり", pp, fuku)])
        return dict(src=src, list=[("1着", pw, (tan + fuku) / 2), ("2・3着", max(pp - pw, 0), fuku / 2)])
    o = None
    if pair_odds and bet in pair_odds and has_odds:
        nums = tuple(sorted(int(runners[i]["num"]) for i in c))
        o = pair_odds[bet].get(nums)
    return dict(src="実際" if o else "目安", list=[("当たり", prob, o or estimated_odds(bet, prob))])
