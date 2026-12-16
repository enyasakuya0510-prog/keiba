"""人気ありモデルの LightGBM 併用。

時系列検証(2010年以降の対象G1 195レース、年ごとに過去だけで学習)の平均対数尤度:
  条件付きロジット -1.948 / LightGBM(全重賞で学習) -1.935〜-1.942 / 半々の幾何平均 -1.919
  (1番人気基準 -2.024)。人気なしでは LightGBM が悪化したため、オッズ前の予想はロジットのみ。
lightgbm が無い環境ではロジットだけを返す。"""
import numpy as np

from .features import build_dataset, read_races

WEIGHT_LOGIT = 0.5
# 平均したあと確率を少し尖らせる(p^TEMP)。2010〜18年のG1で選び、2019年〜のG1・有馬記念でも改善を確認:
#   G1後半 -1.820→-1.786、有馬記念(2010〜25) -1.670→-1.600(人気の代わりに確定人気を使った検証)
TEMP = 1.2
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=7, min_data_in_leaf=30, bagging_fraction=0.8,
              bagging_freq=1, feature_fraction=0.8, verbose=-1, seed=1)
_cache = {}


def fit_gbm(path="data/train_all.csv", before=None, rounds=200):
    """before(YYYY-MM-DD)より前のレースで学習した LightGBM。使えなければ None。"""
    try:
        import lightgbm as lgb
    except ImportError:
        return None
    key = (path, before)
    if key in _cache:
        return _cache[key]
    ds = [d for d in build_dataset(read_races(path))
          if d[3] is not None and (before is None or d[1][0].get("date", "") < before)]
    X = np.vstack([d[2] for d in ds])
    y = np.concatenate([(np.arange(len(d[2])) == d[3]).astype(int) for d in ds])
    _cache[key] = lgb.train(PARAMS, lgb.Dataset(X, y), rounds)
    return _cache[key]


def blend(p_logit, X, booster):
    """ロジットの確率と LightGBM の確率(レース内で正規化)を幾何平均で混ぜる。"""
    if booster is None:
        return p_logit
    q = booster.predict(X)
    q = q / q.sum()
    e = np.exp(TEMP * (WEIGHT_LOGIT * np.log(p_logit + 1e-12) + (1 - WEIGHT_LOGIT) * np.log(q + 1e-12)))
    return e / e.sum()
