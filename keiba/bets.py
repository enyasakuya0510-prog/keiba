"""勝率から各券種の的中確率を計算する(Harville法: 2着以下は残りの馬の勝率を比例配分)。

注意: Harville法は人気馬の2・3着確率をやや高めに見積もる傾向がある。"""
from itertools import combinations, permutations

import numpy as np

BET_TYPES = ["単勝", "複勝", "応援馬券", "枠連", "馬連", "馬単", "ワイド", "3連複", "3連単"]


def order_probs(p):
    """-> (P1[i], P12[i,j], P123[i,j,k]) 着順の同時確率。"""
    p = np.asarray(p, float)
    n = len(p)
    rest1 = np.clip(1 - p, 1e-12, None)
    P12 = p[:, None] * p[None, :] / rest1[:, None]
    np.fill_diagonal(P12, 0)
    rest2 = np.clip(1 - p[:, None] - p[None, :], 1e-12, None)
    P123 = P12[:, :, None] * p[None, None, :] / rest2[:, :, None]
    idx = np.arange(n)
    P123[idx, :, idx] = 0
    P123[:, idx, idx] = 0
    P123[idx, idx, :] = 0
    return p, P12, P123


def bet_probs(p, gates=None):
    """券種 -> {組(馬のindexのtuple, 枠連は枠番のtuple): 的中確率}。"""
    n = len(p)
    P1, P12, P123 = order_probs(p)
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
