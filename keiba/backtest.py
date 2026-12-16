"""leave-one-year-out バックテストと人気1位ベースライン比較。"""
import sys

import numpy as np

from .features import build_dataset, read_races
from .model import ConditionalLogit, softmax


def run(path="data/arima_history.csv", l2=3.0):
    ds = [d for d in build_dataset(read_races(path)) if d[3] is not None]
    if len(ds) < 5:
        print(f"勝ち馬付きのレースが{len(ds)}件しかありません(5件以上必要)。data/arima_history.csv を埋めてください。")
        return None
    hit = base_hit = 0
    ll = base_ll = 0.0
    print("year  勝ち馬        モデル予想1位   勝ち馬の予測順位")
    for k, (year, rows, X, win) in enumerate(ds):
        m = ConditionalLogit(l2).fit([(x, w) for j, (_, _, x, w) in enumerate(ds) if j != k])
        p = m.predict_proba(X)
        rank = int((p > p[win]).sum()) + 1
        hit += rank == 1
        ll += np.log(p[win] + 1e-12)
        # ベースライン: 人気順の逆数
        pop = np.array([float(r["popularity"]) for r in rows])
        bp = (1 / pop) / (1 / pop).sum()  # 人気順の逆数
        base_hit += int(np.argmax(bp) == win)
        base_ll += np.log(bp[win] + 1e-12)
        print(f"{year}  {rows[win]['horse']:<12}  {rows[int(np.argmax(p))]['horse']:<12}  {rank}")
    n = len(ds)
    print(f"\nモデル     : 的中 {hit}/{n} ({hit/n:.0%}), 平均対数尤度 {ll/n:.3f}")
    print(f"1番人気基準: 的中 {base_hit}/{n} ({base_hit/n:.0%}), 平均対数尤度 {base_ll/n:.3f}")
    print(f"ランダム   : 的中率 約{1/np.mean([len(d[1]) for d in ds]):.0%}")
    return hit / n, base_hit / n


if __name__ == "__main__":
    run(*(sys.argv[1:2]))
