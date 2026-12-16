"""CSV読み込みと特徴量化。特徴量は各レース内でz-score化する。"""
import csv
import math
from collections import defaultdict

import numpy as np

# 入力CSVの数値列(空欄は欠損として列平均で補完)
RAW_COLS = [
    "odds", "popularity", "age", "sex_f", "gate", "weight",
    "recent3_avg_finish", "g1_wins", "g1_place_rate", "last_g1_finish",
    "long_win_rate", "nakayama_top3_rate", "ran_2500",
    "jockey_g1_wins", "trainer_g1_wins", "front_ratio", "late_speed",
    "wet_fit", "hw_abs", "hweight",
    "recent_pop", "days_since", "last_finish", "best3", "nakayama_long_best", "last_grade",
    "speed_best", "speed_last3", "gap_last3",
    "jockey_win_rate", "jockey_top3_rate", "trainer_win_rate", "trainer_top3_rate",
]

# 学習に使う特徴量名(順序固定)
FEATURES = [
    "log_odds",            # 市場評価(低いほど有力)
    "log_pop",             # 人気順(オッズ列が無いデータ用)
    "recent3_avg_finish",  # 近走(低いほど良い)
    "g1_wins", "g1_place_rate", "last_g1_finish",
    "long_win_rate", "nakayama_top3_rate", "ran_2500",
    "jockey_g1_wins", "trainer_g1_wins", "front_ratio", "late_speed",
    "wet_fit",             # 道悪適性(当日道悪のときだけ効く)
    "hw_abs", "hweight",   # 当日馬体重の増減幅・馬体重
    "recent_pop",          # 直近3走の人気の対数平均(市場の過去の評価。オッズ発売前でも分かる)
    "age", "sex_f", "gate", "weight",
]
# 検証して効かなかった候補(列は train_*.csv に残すが学習には使わない):
#   days_since, last_finish, best3, nakayama_long_best, last_grade

MARKET = ("log_odds", "log_pop")  # 人気・オッズ由来(出走表確定前は使えない)

# 履歴データが無いときの手置き事前重み(符号は「大きいほど勝ちやすい」)
PRIOR_WEIGHTS = {
    "log_odds": -0.9, "log_pop": -0.9, "weight": 0.0, "recent3_avg_finish": -0.25, "g1_wins": 0.25,
    "g1_place_rate": 0.25, "last_g1_finish": -0.1, "long_win_rate": 0.2,
    "nakayama_top3_rate": 0.1, "ran_2500": 0.05, "jockey_g1_wins": 0.1,
    "trainer_g1_wins": 0.05, "age": -0.05, "sex_f": 0.0, "gate": -0.05, "front_ratio": 0.0, "late_speed": 0.0,
    "wet_fit": 0.0, "hw_abs": 0.0, "hweight": 0.0,
    "recent_pop": 0.0, "days_since": 0.0, "last_finish": 0.0, "best3": 0.0, "nakayama_long_best": 0.0, "last_grade": 0.0,
    "speed_best": 0.0, "speed_last3": 0.0, "gap_last3": 0.0,
    "jockey_win_rate": 0.0, "jockey_top3_rate": 0.0, "trainer_win_rate": 0.0, "trainer_top3_rate": 0.0,
}


def _num(s):
    s = (s or "").strip()
    if s == "":
        return math.nan
    return float(s)


def read_races(path):
    """CSV -> {race_id(無ければ year): [row dict, ...]}。finish列が空でも読める(出走表用)。"""
    races = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row.get("horse"):
                continue
            row["year"] = int(row["year"])
            races[row.get("race_id") or row["year"]].append(row)
    return dict(races)


def build_matrix(rows):
    """1レース分の行 -> (X[n,len(FEATURES)], raw特徴量dictのリスト)。"""
    n = len(rows)
    raw = {c: np.array([_num(r.get(c)) for r in rows], dtype=float) for c in RAW_COLS}
    if "sex" in rows[0] and not np.isfinite(raw["sex_f"]).any():
        raw["sex_f"] = np.array([1.0 if r.get("sex") in ("牝", "F", "f") else 0.0 for r in rows])
    raw["log_pop"] = np.log(np.where(raw["popularity"] > 0, raw["popularity"], np.nan))
    raw["log_odds"] = np.log(np.where(raw["odds"] > 0, raw["odds"], np.nan))
    cols = []
    for name in FEATURES:
        v = raw[name].copy()
        m = np.isfinite(v)
        v[~m] = v[m].mean() if m.any() else 0.0
        sd = v.std()
        cols.append((v - v.mean()) / sd if sd > 1e-9 else np.zeros(n))
    return np.column_stack(cols)


def build_dataset(races):
    """-> list of (year, rows, X, winner_index or None)。"""
    out = []
    for year in sorted(races):
        rows = races[year]
        X = build_matrix(rows)
        win = None
        for i, r in enumerate(rows):
            if (r.get("finish") or "").strip() == "1":
                win = i
        out.append((year, rows, X, win))
    return out
