"""結果を見ずに過去のレースを予測する検証(ウォークフォワード)。

各レースについて、そのレースの前日までに分かっていたデータだけで学習・予測し、最後に結果と照らし合わせる。
- 特徴量は data/train_*.csv の時点で「そのレースより前の成績」だけから作られている
- モデルの学習も「そのレースより前のレース」だけ
- 当時のオッズは無いので、市場の情報は確定人気で代用(当日オッズとほぼ同じだが少し有利)

使い方:
  python tools/blind_test.py                 # 有馬記念 2010〜2025 の予測と結果
  python tools/blind_test.py --target g1     # 芝2000m以上の古馬G1 全部(2010〜)
  python tools/blind_test.py --no-market     # 人気を使わない(成績だけ)"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from keiba.features import FEATURES, MARKET, build_dataset, read_races  # noqa: E402
from keiba.ensemble import TEMP  # noqa: E402
from keiba.model import ConditionalLogit  # noqa: E402

GBM_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=7, min_data_in_leaf=30, bagging_fraction=0.8,
                  bagging_freq=1, feature_fraction=0.8, verbose=-1, seed=1)


def load(path):
    ds = [d for d in build_dataset(read_races(path)) if d[3] is not None]
    ds.sort(key=lambda d: d[1][0]["date"])
    return ds


def is_target(rows, target):
    r0 = rows[0]
    if target == "arima":
        return r0.get("is_arima") == "1"
    return True  # train_races.csv は芝2000m以上の古馬G1だけ


def predict_all(train_g1, train_all, target="arima", use_market=True, start=2010, end=9999, w_logit=0.5,
                weight_fn=None, l2=30.0, gbm=True, temp=None):
    """-> [(race_id, rows, p, winner)]。gbm=True かつ use_market のとき LightGBM と平均。"""
    out = []
    boosters = {}
    for k, (rid, rows, X, win) in enumerate(train_g1):
        y = rows[0]["year"]
        if not (start <= y <= end) or not is_target(rows, target):
            continue
        day = rows[0]["date"]
        hist = [(x, w) for _, rr, x, w in train_g1 if rr[0]["date"] < day]
        sw = [weight_fn(rr, rows) for _, rr, _, _ in train_g1 if rr[0]["date"] < day] if weight_fn else None
        p = ConditionalLogit(l2, use_market).fit(hist, sample_weight=sw).predict_proba(X)
        if gbm and use_market and w_logit < 1:
            import lightgbm as lgb
            if day not in boosters:
                tr = [d for d in train_all if d[1][0]["date"] < day]
                Xa = np.vstack([d[2] for d in tr])
                ya = np.concatenate([(np.arange(len(d[2])) == d[3]).astype(int) for d in tr])
                boosters[day] = lgb.train(GBM_PARAMS, lgb.Dataset(Xa, ya), 200)
            q = boosters[day].predict(X)
            q = q / q.sum()
            t = TEMP if temp is None else temp
            e = np.exp(t * (w_logit * np.log(p + 1e-12) + (1 - w_logit) * np.log(q + 1e-12)))
            p = e / e.sum()
        out.append((rid, rows, p, win))
    return out


def score(preds):
    n = len(preds)
    hit = sum(int(np.argmax(p) == w) for _, _, p, w in preds)
    top3 = sum(int((p > p[w]).sum() < 3) for _, _, p, w in preds)
    ll = float(np.mean([np.log(p[w] + 1e-12) for _, _, p, w in preds]))
    return dict(n=n, hit=hit, top3=top3, ll=ll)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="arima", choices=["arima", "g1"])
    ap.add_argument("--no-market", action="store_true")
    a = ap.parse_args()
    g1, al = load("data/train_races.csv"), load("data/train_all.csv")
    preds = predict_all(g1, al, a.target, not a.no_market)
    for rid, rows, p, w in preds:
        order = np.argsort(-p)
        rank = int((p > p[w]).sum()) + 1
        top = rows[order[0]]
        print(f'{rows[0]["date"]} {rows[0]["race"]:<10} 本命 {top["horse"]:<12}({p[order[0]]:.0%}, {top["popularity"]}番人気)'
              f'  勝ち馬 {rows[w]["horse"]:<12}({rows[w]["popularity"]}番人気) 予想{rank}位 {"◎的中" if rank == 1 else ""}')
    s = score(preds)
    print(f'\n{s["n"]}レース: 本命的中 {s["hit"]}  勝ち馬が予想3位以内 {s["top3"]}  平均対数尤度 {s["ll"]:.3f}')


if __name__ == "__main__":
    main()
