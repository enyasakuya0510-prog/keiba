"""期待値買いのバックテスト。

モデルの確率が「市場の確率(人気順位ごとの過去の実績)」より十分高い馬だけを買う。
- 年ごとに、その年より前の全重賞で学習し直したモデルで予想する(未来の情報は使わない)
- 買う条件(閾値)は調整期間で選び、検証期間(まだ見ていない年)で成績を確かめる
- 払戻は実際の払戻金(data/payouts.csv)。払戻データのあるレース(主に2021年〜)だけで評価する
注意: 人気は最終人気を使う。実際の購入時点の人気とは少しずれる。
使い方: python -m keiba.value_backtest"""
import argparse
import itertools
from collections import defaultdict

import numpy as np

from .bet_backtest import load_payouts
from .bets import order_probs
from .features import build_dataset, read_races
from .model import ConditionalLogit

TUNE = (2021, 2022, 2023)
TEST = (2024, 2025, 2026)
GRID_RATIO = (1.0, 1.2, 1.5, 2.0, 3.0)
GRID_MINP = (0.02, 0.05, 0.10)


def market_tables(ds):
    """人気順位 -> (勝率, 3着内率)。学習期間のレースから。"""
    win, top3, n = defaultdict(int), defaultdict(int), defaultdict(int)
    for _, rows, _, _ in ds:
        for r in rows:
            k = min(int(r["popularity"]), 18)
            n[k] += 1
            win[k] += r["finish"] == "1"
            top3[k] += r["finish"] in ("1", "2", "3")
    return ({k: (win[k] + 0.5) / (n[k] + 1) for k in n}, {k: (top3[k] + 0.5) / (n[k] + 1) for k in n})


def market_probs(rows, tw, t3):
    pop = [min(int(r["popularity"]), 18) for r in rows]
    w = np.array([tw.get(k, 0.005) for k in pop])
    p3 = np.array([t3.get(k, 0.02) for k in pop])
    places = 2 if len(rows) <= 7 else 3
    return w / w.sum(), p3 / p3.sum() * places


def predictions(path, years, use_market=True, l2=30.0):
    """年ごとに学習し直し、各レースの (rows, p_model, top3_model, p_mkt, top3_mkt) を返す。"""
    ds = [d for d in build_dataset(read_races(path)) if d[3] is not None]
    out = []
    for y in years:
        train = [d for d in ds if d[1][0]["year"] < y]
        m = ConditionalLogit(l2, use_market).fit([(x, w) for _, _, x, w in train])
        tw, t3 = market_tables(train)
        for rid, rows, X, win in ds:
            if rows[0]["year"] != y:
                continue
            p = m.predict_proba(X)
            _, P12, P123 = order_probs(p)
            top3 = P123.sum(axis=(1, 2)) + P123.sum(axis=(0, 2)) + P123.sum(axis=(0, 1))
            if len(rows) <= 7:
                top3 = P12.sum(axis=1) + P12.sum(axis=0)
            pw, p3 = market_probs(rows, tw, t3)
            out.append((rid, rows, p, top3, pw, p3))
    return out


def simulate(preds, pay, years, bet, ratio, minp):
    """-> (投資, 払戻, 購入数, 的中数, 対象レース数)"""
    stake = ret = nb = nh = nr = 0
    for rid, rows, p, top3, pw, p3 in preds:
        if rows[0]["year"] not in years or rid not in pay:
            continue
        nr += 1
        mp, mk = (p, pw) if bet == "単勝" else (top3, p3)
        for i, r in enumerate(rows):
            if mp[i] >= minp and mp[i] / mk[i] >= ratio:
                stake += 100
                nb += 1
                y = pay[rid].get(bet, {}).get((int(r["num"]),), 0)
                ret += y
                nh += y > 0
    return stake, ret, nb, nh, nr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="data/train_all.csv")
    ap.add_argument("--no-market", action="store_true")
    a = ap.parse_args()
    pay = load_payouts()
    preds = predictions(a.path, TUNE + TEST, use_market=not a.no_market)
    for bet in ("単勝", "複勝"):
        print(f"\n===== {bet} =====")
        print("閾値(モデル/市場)  最低確率 | 調整期間2021-23: 回収率 購入数 的中 | 検証期間2024-26: 回収率 購入数 的中")
        best = None
        for ratio, minp in itertools.product(GRID_RATIO, GRID_MINP):
            s, r, nb, nh, _ = simulate(preds, pay, TUNE, bet, ratio, minp)
            s2, r2, nb2, nh2, _ = simulate(preds, pay, TEST, bet, ratio, minp)
            roi = r / s if s else 0
            print(f"  {ratio:>4.1f}倍     {minp:>5.0%}   |   {roi:>6.0%} {nb:>6} {nh:>5}   |   {(r2 / s2 if s2 else 0):>6.0%} {nb2:>6} {nh2:>5}")
            if nb >= 50 and (best is None or roi > best[0]):
                best = (roi, ratio, minp, r2 / s2 if s2 else 0, nb2)
        s, r, nb, nh, nr = simulate(preds, pay, TEST, bet, 0.0, 0.0)
        print(f"  (参考: 全頭買い 検証期間 回収率 {r / s:.0%}, {nr}レース)")
        if best:
            print(f"  → 調整期間で最良: {best[1]}倍・最低{best[2]:.0%} (調整 {best[0]:.0%}) / 検証期間では {best[3]:.0%} ({best[4]}点)")


if __name__ == "__main__":
    main()
