"""券種別バックテスト: 各レースを「それより前のレースだけ」で学習したモデルで予想し、
各券種の本命1点(的中確率が最も高い組)を100円ずつ買ったとして的中率と回収率を出す。
回収率は払戻金データがあるレース(主に2021年〜)のみで計算する。
使い方: python -m keiba.bet_backtest [--start 2010] [--year 2026]"""
import argparse
import csv
from collections import defaultdict

import numpy as np

from .bets import BET_TYPES, bet_probs, is_hit, top_picks
from .features import build_dataset, read_races
from .model import ConditionalLogit

UNORDERED = {"馬連", "ワイド", "3連複", "枠連"}


def load_payouts(path="data/payouts.csv"):
    pay = defaultdict(lambda: defaultdict(dict))
    try:
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                combo = tuple(int(x) for x in r["combo"].split("-"))
                if r["bet"] in UNORDERED:
                    combo = tuple(sorted(combo))
                pay[r["race_id"]][r["bet"]][combo] = int(r["yen"])
    except FileNotFoundError:
        pass
    return pay


def payout(pay, bet, combo, rows):
    """100円あたりの払戻(外れは0)。応援馬券は単勝+複勝の合計(200円分)。"""
    if bet == "応援馬券":
        return payout(pay, "単勝", combo, rows) + payout(pay, "複勝", combo, rows)
    if bet == "枠連":
        key = tuple(combo)
    else:
        key = tuple(int(rows[i]["num"]) for i in combo)
        if bet in UNORDERED:
            key = tuple(sorted(key))
    return pay.get(bet, {}).get(key, 0)


def picks_for(p, rows):
    gates = [r.get("gate") for r in rows]
    return {bet: top_picks(pr, 1)[0][0] for bet, pr in bet_probs(p, gates).items()}


def run(path="data/train_races.csv", start=2010, use_market=True, l2=30.0, show_year=2026):
    ds = [d for d in build_dataset(read_races(path)) if d[3] is not None]
    ds.sort(key=lambda d: d[1][0]["date"])
    pay = load_payouts()
    stats = {k: defaultdict(lambda: [0, 0, 0, 0, 0]) for k in ("model", "pop")}  # hit, n, 払戻, 投資, 払戻ありレース数
    detail = []
    for k, (rid, rows, X, win) in enumerate(ds):
        if rows[0]["year"] < start:
            continue
        m = ConditionalLogit(l2, use_market).fit([(x, w) for _, _, x, w in ds[:k]])
        pm = m.predict_proba(X)
        pop = np.array([float(r["popularity"]) for r in rows])
        pp = (1 / pop) / (1 / pop).sum()
        fin = [int(r["finish"]) if r["finish"] else None for r in rows]
        gates = [r.get("gate") for r in rows]
        has_pay = rid in pay
        line = {}
        for name, p in (("model", pm), ("pop", pp)):
            for bet, combo in picks_for(p, rows).items():
                h = is_hit(bet, combo, fin, gates)
                s = stats[name][bet]
                s[0] += h
                s[1] += 1
                if has_pay:
                    s[2] += payout(pay[rid], bet, combo, rows)
                    s[3] += 200 if bet == "応援馬券" else 100
                    s[4] += 1
                if name == "model":
                    line[bet] = (h, combo, payout(pay[rid], bet, combo, rows) if has_pay else None)
        if rows[0]["year"] == show_year:
            detail.append((rows[0]["date"], rows[0]["race"], rows, pm, win, line))
    return stats, detail


def fmt_combo(bet, combo, rows):
    if bet == "枠連":
        return "枠" + "-".join(map(str, combo))
    return "-".join(rows[i]["horse"] for i in combo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2010)
    ap.add_argument("--year", type=int, default=2026, help="レースごとの結果を表示する年")
    ap.add_argument("--no-market", action="store_true")
    a = ap.parse_args()
    stats, detail = run(start=a.start, use_market=not a.no_market, show_year=a.year)
    label = "人気なし" if a.no_market else "人気あり"
    print(f"[{a.start}年〜 対象G1 / モデル={label}] 各券種の本命1点を購入した場合")
    print(f"{'券種':<6}  {'モデル的中':>12}  {'人気基準的中':>12}  {'モデル回収率':>10}  {'人気基準回収率':>12}  (回収率の対象レース数)")
    for bet in BET_TYPES:
        s, b = stats["model"][bet], stats["pop"][bet]
        if s[1] == 0:
            continue
        roi = f"{s[2] / s[3]:.0%}" if s[3] else "-"
        broi = f"{b[2] / b[3]:.0%}" if b[3] else "-"
        print(f"{bet:<6}  {s[0]:>4}/{s[1]:<4}{s[0] / s[1]:>5.0%}  {b[0]:>4}/{b[1]:<4}{b[0] / b[1]:>5.0%}  {roi:>10}  {broi:>12}  ({s[4]})")
    if detail:
        print(f"\n[{a.year}年のレース別(モデル={label})]  ○=的中 ×=外れ  (払戻は100円あたり)")
        for dt, race, rows, p, win, line in detail:
            top = rows[int(np.argmax(p))]["horse"]
            print(f"\n{dt} {race}: 勝ち馬 {rows[win]['horse']} / 予想1位 {top} ({p.max():.0%})")
            for bet in BET_TYPES:
                if bet not in line:
                    continue
                h, combo, y = line[bet]
                ys = "" if y is None else (f" 払戻 {y:,}円" if h else "")
                print(f"  {'○' if h else '×'} {bet:<5} {fmt_combo(bet, combo, rows)}{ys}")


if __name__ == "__main__":
    main()
