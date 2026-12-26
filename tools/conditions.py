"""レース当日の条件(脚質・馬場の傾き・騎手と競馬場・間隔・季節など)による勝率の補正。

2009年以降の平地全レース(約6万)を時系列に1回なめ、各馬に「発走前に分かること」だけの特徴を付け、
人気だけの予想に何が上乗せできるかを条件付きロジットで学習する。score() は対数確率への加点を返すので、
本番の予想 log p に足して正規化する(オッズがあるときだけ使う。人気を条件にして学習しているため)。

検証(学習2009-15年、選別2016-20年、最終確認2021-26年。人気だけの予想に対する平均対数尤度の差):
  芝 +0.0077 (t=6.3, 10,627レース) / ダート +0.0031 (t=2.9, 9,950レース)
  本番の式に足した場合、G1の2010-18年 +0.009、2019-26年 +0.021(t=2.8)、2歳G1 +0.032、有馬記念16回 +0.007(誤差の範囲)
試して上乗せが無かったもの: 雨×脚質・馬体重、雨・道悪の過去成績、道悪での騎手・調教師・枠・斤量、
  クッション値×(過去の適性・脚質・馬体重)、芝の枠の有利不利、先行馬の数 など"""
import csv
import datetime
import hashlib
import math
import os
import pickle
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import fetch_all_races  # noqa: E402
from build_features import norm  # noqa: E402

NAMES = ["front", "late", "jock_venue", "rest", "sex_season", "turn_age",
         "hw", "bias_front_today", "bias_gate", "wet_age", "gate_bias"]
USE = {"芝": ["front", "late", "jock_venue", "rest", "sex_season", "turn_age"],
       "ダ": ["hw", "late", "bias_front_today", "bias_gate", "wet_age", "gate_bias"]}
GOING = {"良": 0, "稍重": 1, "重": 2, "不良": 3}
START, D, L2 = "2009", 18, 20.0
CACHE = "data/cache/conditions.pkl"


def group_races(rows):
    """行の並び(ページ順=レース順)からレースに分ける。同名レースが1日に複数あるので着順の巻き戻りでも区切る。"""
    out, prev, last = [], None, 0
    for r in rows:
        k = (r["date"], r["venue"], r["race"], r["surface"], r["dist"], r["field"])
        f = int(r["finish"]) if r["finish"] else 99
        if k != prev or f < last:
            out.append([])
        out[-1].append(r)
        prev, last = k, f
    flat = [(i, x) for i, x in enumerate(out) if x[0]["surface"] in ("芝", "ダ")]
    return [x for _, x in sorted(flat, key=lambda z: (z[1][0]["date"], z[0]))]


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def _gate(r, n):
    return (int(r.get("num") or 1) - 1) / max(n - 1, 1) - 0.5


class State:
    """ある時点までの全レースから積み上げた成績。"""

    def __init__(self, expect):
        self.E = expect                     # 人気 -> 期待着順比
        self.horse = defaultdict(list)      # (日, 1角位置, 上がり順位)
        self.jv = defaultdict(lambda: [0.0, 0])
        self.gb = defaultdict(lambda: [0.0, 0])
        self.meet = defaultdict(list)       # (場, 馬場) -> (日, 先行の有利さ, 外枠の有利さ)

    def features(self, x, day, venue, surface, dist, going):
        o, n, g = datetime.date.fromisoformat(day).toordinal(), len(x), GOING.get(going, 0)
        ms = [m for m in self.meet[(venue, surface)] if 0 <= o - m[0] <= 10]
        prev, today = [m for m in ms if m[0] < o], [m for m in ms if m[0] == o]
        bias_gate = sum(m[2] for m in prev) / (len(prev) + 8)
        bias_today = sum(m[1] for m in today) / (len(today) + 4)
        summer = int(day[5:7]) in (6, 7, 8, 9)
        R = []
        for r in x:
            h = [q for q in self.horse.get(r["horse"], []) if 0 < o - q[0] < 1100][-12:]
            fr = [q[1] for q in h[-4:] if q[1] is not None]
            la = [q[2] for q in h[-4:] if q[2] is not None]
            front = sum(fr) / len(fr) if fr else math.nan
            gp, age = _gate(r, n), min(int(r.get("age") or 4), 8)
            jv = self.jv.get((norm(r.get("jockey")), venue, surface), (0.0, 0))
            gb = self.gb.get((venue, surface, dist, min(int(gp * 3 + 1.5), 2)), (0.0, 0))
            R.append([front, sum(la) / len(la) if la else math.nan, jv[0] / (jv[1] + 40),
                      math.log1p(o - h[-1][0]) if h else math.nan, (r.get("sex") == "牝") * summer,
                      (age - 4) * (dist >= 2000), _num(r.get("hweight")),
                      bias_today * ((front if fr else 0.5) - 0.5), bias_gate * gp, (age - 4) * g, gb[0] / (gb[1] + 60)])
        return np.array(R, float)

    def add(self, x):
        r0, n = x[0], len(x)
        o, v, s = datetime.date.fromisoformat(r0["date"]).toordinal(), r0["venue"], r0["surface"]
        f3 = sorted(float(r["f3"]) for r in x if r["f3"])
        res = []
        for r in x:
            if not r["finish"] or not r["popularity"]:
                continue
            e = self.E[min(int(r["popularity"]), D)] - int(r["finish"]) / n
            pos = int(r["corner1"]) / n if r["corner1"] else None
            gp = _gate(r, n)
            self.horse[r["horse"]].append((o, pos, (f3.index(float(r["f3"])) + 1) / len(f3) if r["f3"] else None))
            for d, k in ((self.jv, (norm(r["jockey"]), v, s)), (self.gb, (v, s, int(r0["dist"]), min(int(gp * 3 + 1.5), 2)))):
                d[k][0] += e
                d[k][1] += 1
            res.append((e, 0.5 if pos is None else pos, gp))
        if len(res) > 5:
            a = np.array(res)
            a -= a.mean(0)
            self.meet[(v, s)].append((o, a[:, 0] @ a[:, 1] / (a[:, 1] @ a[:, 1] + 0.3), a[:, 0] @ a[:, 2] / (a[:, 2] @ a[:, 2] + 0.3)))


def center(A):
    """欠損はレース内平均で補い、平均0にする。"""
    A = A.copy()
    for c in range(A.shape[1]):
        m = np.isfinite(A[:, c])
        A[~m, c] = A[m, c].mean() if m.any() else 0.0
    return A - A.mean(0)


def _fit(Z, st, n, w):
    """条件付きロジット(ニュートン法)。先頭 D 列は人気のダミー。"""
    sc = Z.std(0) + 1e-9
    reg = np.r_[np.full(D, 0.1), L2 * sc[D:] ** 2]
    b = np.zeros(Z.shape[1])
    for _ in range(15):
        z = Z @ b
        e = np.exp(z - np.repeat(np.maximum.reduceat(z, st), n))
        p = e / np.repeat(np.add.reduceat(e, st), n)
        Zp = Z * p[:, None]
        mu = np.add.reduceat(Zp, st)
        step = np.linalg.solve(Zp.T @ Z - mu.T @ mu + np.diag(reg + 1e-9), Z[w].sum(0) - mu.sum(0) - reg * b)
        b += step
        if np.abs(step * sc).max() < 1e-5:
            break
    return b


def train(asof, rows=None):
    """asof(YYYY-MM-DD)より前の全レースで学習 -> (State, {馬場: (b, b_人気だけ)})"""
    races = [x for x in group_races(rows if rows is not None else fetch_all_races.read_all()) if x[0]["date"] < asof]
    tab = defaultdict(list)
    for x in races:
        if x[0]["date"] < "2010":
            for r in x:
                if r["finish"] and r["popularity"]:
                    tab[min(int(r["popularity"]), D)].append(int(r["finish"]) / len(x))
    st = State({k: sum(v) / len(v) for k, v in tab.items()})
    data = {s: [] for s in USE}
    for x in races:
        r0 = x[0]
        keep = [i for i, r in enumerate(x) if r["popularity"]]
        win = [k for k, i in enumerate(keep) if x[i]["finish"] == "1"]
        if r0["date"] >= START and len(win) == 1:
            A = st.features(x, r0["date"], r0["venue"], r0["surface"], int(r0["dist"]), r0["going"])
            cols = [NAMES.index(c) for c in USE[r0["surface"]]]
            data[r0["surface"]].append((np.array([min(int(x[i]["popularity"]), D) - 1 for i in keep]), center(A[keep][:, cols]), win[0]))
        st.add(x)
    coef = {}
    for s, ds in data.items():
        n = np.array([len(d[0]) for d in ds])
        start = np.r_[0, np.cumsum(n)[:-1]]
        P = np.zeros((n.sum(), D))
        P[np.arange(len(P)), np.concatenate([d[0] for d in ds])] = 1
        w = start + np.array([d[2] for d in ds])
        coef[s] = (_fit(np.hstack([P, np.vstack([d[1] for d in ds])]), start, n, w), _fit(P, start, n, w))
    return st, coef


def _data_key(asof):
    """asof より前の学習データが同じなら同じ値。当日の結果が増えただけ・基準日が違うだけなら学習し直さない。"""
    import glob
    month = [f for f in sorted(glob.glob(fetch_all_races.OUT_DIR + "/*.csv.gz")) if os.path.basename(f)[:7] <= asof[:7]]
    cur = [f for f in month if os.path.basename(f)[:7] == asof[:7]]
    past = [(os.path.basename(f), os.path.getmtime(f)) for f in month if f not in cur]
    rows = [tuple(r.items()) for f in cur for r in fetch_all_races.read_all(f) if r["date"] < asof]
    return hashlib.sha1(repr((past, rows, os.path.getmtime(__file__))).encode()).hexdigest()


def model(asof):
    """学習済みモデル(asof より前の成績が変わらない限りキャッシュを使う)。"""
    key, c = _data_key(asof), None
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            c = pickle.load(f)
    if c and c["key"] == key:
        st, coef = State(c["E"]), c["coef"]
        for k in ("horse", "jv", "gb", "meet"):
            getattr(st, k).update(c[k])
    else:
        st, coef = train(asof)
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        tmp_path = f"{CACHE}.{os.getpid()}"
        with open(tmp_path, "wb") as f:
            pickle.dump(dict(key=key, E=st.E, coef=coef, **{k: dict(getattr(st, k)) for k in ("horse", "jv", "gb", "meet")}), f)
        os.replace(tmp_path, CACHE)
    # 当日の終わったレースは「今日の馬場の傾き」にだけ使う(キャッシュには入れない)
    today = f"{fetch_all_races.OUT_DIR}/{asof[:7]}.csv.gz"
    for x in group_races(fetch_all_races.read_all(today)) if os.path.exists(today) else []:
        if x[0]["date"] == asof:
            tmp = State(st.E)
            tmp.add(x)
            for k, v in tmp.meet.items():
                st.meet[k] += v
    return st, coef


def score(runners, day, venue, surface, dist, going="", mdl=None):
    """対数確率への加点(出走馬の順)。runners は popularity, num, horse, jockey, age, sex, hweight を持つ dict。"""
    st, coef = mdl or model(day)
    b, b0 = coef[surface]
    cols = [NAMES.index(c) for c in USE[surface]]
    A = center(st.features(runners, day, venue, surface, int(dist), going)[:, cols])
    k = np.array([min(int(r["popularity"]), D) - 1 for r in runners])
    return b[k] - b0[k] + A @ b[D:]


def adjust(p, runners, day, venue, surface, dist, going=""):
    """本番の確率 p に条件の補正を掛ける。失敗しても予想は止めない(補正なしで返す)。"""
    try:
        s = score(runners, day, venue, surface, dist, going)
    except Exception as ex:
        print("当日条件の補正をスキップ:", repr(ex))
        return p
    q = p * np.exp(s - s.max())
    return q / q.sum()
