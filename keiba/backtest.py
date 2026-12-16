"""時系列バックテスト: 各年の有馬記念を、それより前のレースだけで学習して予測する。
学習データ「有馬のみ」と「G1拡張(芝2000m以上のG1)」を比べ、1番人気基準とも比較する。
使い方: python -m keiba.backtest [data/train_races.csv]"""
import sys

import numpy as np

from .features import build_dataset, read_races
from .model import ConditionalLogit

DEFAULT_L2 = {True: 30.0, False: 30.0}


def evaluate(path="data/train_races.csv", use_market=True, l2=None, extended=True, start=2006, verbose=False,
             arima_only=True):
    l2 = l2 if l2 is not None else DEFAULT_L2[use_market]
    ds = [d for d in build_dataset(read_races(path)) if d[3] is not None]
    ds.sort(key=lambda d: d[1][0].get("date", str(d[1][0]["year"])))
    hit = n = 0
    ll = 0.0
    for k, (rid, rows, X, win) in enumerate(ds):
        r0 = rows[0]
        if (arima_only and r0.get("is_arima", "1") != "1") or r0["year"] < start:
            continue
        train = [(x, w) for _, rr, x, w in ds[:k] if extended or rr[0].get("is_arima", "1") == "1"]
        p = ConditionalLogit(l2, use_market).fit(train).predict_proba(X)
        rank = int((p > p[win]).sum()) + 1
        hit += rank == 1
        ll += np.log(p[win] + 1e-12)
        n += 1
        if verbose:
            print(f"  {r0['year']}  {rows[win]['horse']:<12} 予想1位 {rows[int(np.argmax(p))]['horse']:<12} 勝ち馬の順位 {rank:>2}  学習 {len(train)}レース")
    return hit, n, ll / n


def baseline(path="data/train_races.csv", start=2006, arima_only=True):
    hit = n = 0
    ll = 0.0
    for _, rows, X, win in build_dataset(read_races(path)):
        if win is None or (arima_only and rows[0].get("is_arima", "1") != "1") or rows[0]["year"] < start:
            continue
        pop = np.array([float(r["popularity"]) for r in rows])
        bp = (1 / pop) / (1 / pop).sum()
        hit += int(np.argmax(bp) == win)
        ll += np.log(bp[win] + 1e-12)
        n += 1
    return hit, n, ll / n


def run(path="data/train_races.csv", verbose=True):
    res = {}
    for arima_only, start, title in ((False, 2010, "評価: 対象G1全体(2010年〜)"), (True, 2006, "評価: 有馬記念のみ(2006年〜)")):
        print(f"\n[{title}]")
        h, n, ll = baseline(path, start, arima_only)
        print(f"  1番人気基準            : 的中 {h}/{n}  平均対数尤度 {ll:.3f}")
        for um in (True, False):
            for ext in (False, True):
                h, n, ll = evaluate(path, um, extended=ext, start=start, arima_only=arima_only)
                res[(arima_only, um, ext)] = (h, n, ll)
                print(f"  人気{'あり' if um else 'なし'} / 学習{'G1拡張' if ext else '有馬のみ'}{'' if ext else '  '} : 的中 {h}/{n}  平均対数尤度 {ll:.3f}")
    if verbose:
        print("\n有馬記念 年別(人気なし / G1拡張):")
        evaluate(path, False, extended=True, verbose=True)
    return res


if __name__ == "__main__":
    run(*(sys.argv[1:2]))
