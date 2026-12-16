"""重賞結果(data/jyusyo_results.csv)から学習用データと今年の出走表の特徴量を作る。

- data/train_races.csv: 芝2000m以上の G1(2歳戦を除く)全出走馬。有馬記念は is_arima=1。
  特徴量はすべて「そのレースより前」の重賞成績だけで計算する(未来の情報は使わない)。
- data/arima_2026_entries.csv: 同じ計算で特徴量列を埋める。
注意: 使うのは重賞(G1〜G3)の出走のみ。条件戦・オープン特別・海外は含まない。2005年以前も含まない。
使い方: python tools/build_features.py"""
import csv
import math
import unicodedata
from collections import defaultdict
from datetime import date, timedelta

FEATURE_COLS = ["recent3_avg_finish", "g1_wins", "g1_place_rate", "last_g1_finish",
                "long_win_rate", "nakayama_top3_rate", "ran_2500", "jockey_g1_wins", "trainer_g1_wins",
                "front_ratio", "late_speed", "wet_fit", "hw_abs", "hweight",
                "recent_pop", "days_since", "last_finish", "best3", "nakayama_long_best", "last_grade",
                "speed_best", "speed_last3", "gap_last3",
                "jockey_win_rate", "jockey_top3_rate", "trainer_win_rate", "trainer_top3_rate"]
TRAIN_COLS = ["race_id", "year", "date", "race", "grade", "surface", "dist", "is_arima", "is_2yo", "horse", "finish", "popularity",
              "age", "sex", "sex_f", "gate", "num", "weight", "jockey", "trainer"] + FEATURE_COLS
ARIMA_2026 = date(2026, 12, 27)


def norm(name):
    """騎手・調教師名の表記ゆれ(全角/半角・空白)をそろえる。"""
    return unicodedata.normalize("NFKC", name or "").replace(" ", "").replace("　", "")


def is_jump(r):
    return r["surface"] not in ("芝", "ダ") or "ジャンプ" in r["race"] or "障害" in r["race"]


# 重賞以外の全レース(tools/fetch_all_races.py)も馬ごとの成績に使うか。検証で効果を確かめてから有効にする
USE_ALL_RESULTS = False
GRADED_FOR_FINISH = True


def load(path="data/jyusyo_results.csv", include_all=None):
    include_all = USE_ALL_RESULTS if include_all is None else include_all
    rows = []
    with open(path, encoding="utf-8") as f:
        src = list(csv.DictReader(f))
    if include_all:
        import fetch_all_races
        seen = {(r["date"], r["horse"]) for r in src}
        src += [r for r in fetch_all_races.read_all() if (r["date"], r["horse"]) not in seen and r["grade"] == "0"]
    for r in src:
        if is_jump(r):
            continue  # 障害戦は平地の実績に混ぜない
        r["d"] = date.fromisoformat(r["date"])
        r["grade"], r["dist"] = int(r["grade"]), int(r["dist"] or 0)
        r["fin"] = int(r["finish"]) if r["finish"] else None
        rows.append(r)
    rows.sort(key=lambda r: r["d"])
    # 脚質・展開: 1コーナー通過順位/頭数(小さいほど前に行く)、上がり3Fのレース内順位/頭数(小さいほど速い)
    by_race = defaultdict(list)
    for r in rows:
        by_race[(r["date"], r["race"])].append(r)
    for rs in by_race.values():
        n = len(rs)
        f3 = sorted(float(r["f3"]) for r in rs if r.get("f3"))
        for r in rs:
            r["pos"] = int(r["corner1"]) / n if r.get("corner1") else None
            r["fr"] = r["fin"] / n if r["fin"] else None
            r["f3r"] = (f3.index(float(r["f3"])) + 1) / len(f3) if r.get("f3") and len(f3) > 3 else None
    # 能力指数: 基準タイム(同じ場・馬場・距離・良/道悪の、それ以前の勝ちタイムの中央値)より何%速いか
    pars = defaultdict(list)
    for key in sorted(by_race, key=lambda k: k[0]):
        rs = by_race[key]
        r0 = rs[0]
        win = next((float(r["time"]) for r in rs if r["fin"] == 1 and r.get("time")), None)
        pk = (r0["venue"], r0["surface"], r0["dist"], r0.get("going", "良") in ("良", ""))
        prior = pars[pk]
        par = sorted(prior)[len(prior) // 2] if len(prior) >= 3 else None
        for r in rs:
            t = float(r["time"]) if r.get("time") else None
            r["sf"] = round((par - t) / par * 100, 3) if (par and t) else None
            r["gap"] = min(t - win, 3.0) if (t and win) else None
        if win:
            prior.append(win)
    by_horse, g1_wins_by = defaultdict(list), defaultdict(list)
    for r in rows:
        by_horse[r["horse"]].append(r)
        if r["grade"] == 1 and r["fin"] == 1:
            g1_wins_by["J" + norm(r["jockey"])].append(r["d"])
            g1_wins_by["T" + norm(r["trainer"])].append(r["d"])
    return rows, by_horse, g1_wins_by


WET = ("稍重", "重", "不良")


def race_day_features(going="", hweight="", hw_change=""):
    """当日の馬場・馬体重(発表前なら空欄=欠損)。"""
    return dict(hw_abs=abs(int(hw_change)) if str(hw_change).lstrip("+-").isdigit() else "",
                hweight=hweight or "")


def horse_features(runs, asof, going=""):
    """その馬の重賞出走のうち asof より前だけを使う。going が道悪なら道悪適性(wet_fit)も計算。"""
    past_all = [r for r in runs if r["d"] < asof]
    # 着順・勝率は重賞だけで数える(条件戦の着順は重賞と同じ重みで比べられない)。
    # 重賞以外の出走は、人気・脚質・道悪・間隔にだけ使う
    past = [r for r in past_all if r["grade"] >= 1] if GRADED_FOR_FINISH else past_all
    out = {c: "" for c in FEATURE_COLS}
    if not past_all:
        out.update(g1_wins=0, g1_place_rate=0, long_win_rate=0, nakayama_top3_rate=0, ran_2500=0)
        return out
    recent = [r for r in past if r["d"] >= asof - timedelta(days=365) and r["fin"]][-3:]
    if recent:
        out["recent3_avg_finish"] = round(sum(min(r["fin"], 10) for r in recent) / len(recent), 2)
    g1 = [r for r in past if r["grade"] == 1]
    out["g1_wins"] = sum(r["fin"] == 1 for r in g1)
    out["g1_place_rate"] = round(sum(bool(r["fin"]) and r["fin"] <= 3 for r in g1) / len(g1), 3) if g1 else 0
    g1f = [r for r in g1 if r["fin"]]
    if g1f:
        out["last_g1_finish"] = min(g1f[-1]["fin"], 10)
    lg = [r for r in past if r["dist"] >= 2200 and r["fin"]]
    out["long_win_rate"] = round(sum(r["fin"] == 1 for r in lg) / len(lg), 3) if lg else 0
    nk = [r for r in past if r["venue"] == "中山" and r["fin"]]
    out["nakayama_top3_rate"] = round(sum(r["fin"] <= 3 for r in nk) / len(nk), 3) if nk else 0
    out["ran_2500"] = int(any(r["dist"] >= 2400 for r in past))
    pos = [r["pos"] for r in past_all if r["d"] >= asof - timedelta(days=365) and r["pos"] is not None][-3:]
    if pos:
        out["front_ratio"] = round(sum(pos) / len(pos), 3)
    f3r = [r["f3r"] for r in past_all if r["d"] >= asof - timedelta(days=365) and r["f3r"] is not None][-3:]
    if f3r:
        out["late_speed"] = round(sum(f3r) / len(f3r), 3)
    # 道悪適性: 良馬場での着順比 - 道悪での着順比(大きいほど道悪で走る)。当日良馬場なら0
    if going in WET:
        wet = [r["fr"] for r in past_all if r.get("going") in WET and r["fr"] is not None]
        dry = [r["fr"] for r in past_all if r.get("going") == "良" and r["fr"] is not None]
        if wet and dry:
            out["wet_fit"] = round(sum(dry) / len(dry) - sum(wet) / len(wet), 3)
    else:
        out["wet_fit"] = 0
    # 市場の過去の評価: 直近1年の3走の人気の対数平均(オッズ発売前でも分かる)
    pops = [int(r["popularity"]) for r in past_all if r["d"] >= asof - timedelta(days=365)
            and str(r.get("popularity", "")).isdigit()][-3:]
    if pops:
        out["recent_pop"] = round(sum(math.log(x) for x in pops) / len(pops), 3)
    last = past_all[-1]
    out["days_since"] = round(math.log1p((asof - last["d"]).days), 3)
    if past and past[-1]["fin"]:
        out["last_finish"] = min(past[-1]["fin"], 10)
    l3 = [r["fin"] for r in past[-3:] if r["fin"]]  # 重賞の直近3走
    if l3:
        out["best3"] = min(min(l3), 10)
    nl = [r["fin"] for r in past if r["venue"] == "中山" and r["dist"] >= 2500 and r["fin"]]
    if nl:
        out["nakayama_long_best"] = min(min(nl), 10)
    out["last_grade"] = {1: 3, 2: 2, 3: 1}.get(last["grade"], 0)
    sf = [r["sf"] for r in past if r.get("sf") is not None and r["d"] >= asof - timedelta(days=365)]
    if sf:
        out["speed_best"] = max(sf)
        out["speed_last3"] = round(sum(sf[-3:]) / len(sf[-3:]), 3)
    gp = [r["gap"] for r in past if r.get("gap") is not None][-3:]
    if gp:
        out["gap_last3"] = round(sum(gp) / len(gp), 2)
    return out


def people_features(g1_wins_by, jockey, trainer, asof, years=3):
    """騎手・調教師の直近 years 年の G1 勝利数。名前が空なら欠損。"""
    lo = asof - timedelta(days=365 * years)
    def cnt(key):
        return sum(lo <= d < asof for d in g1_wins_by.get(key, []))
    return dict(jockey_g1_wins=cnt("J" + norm(jockey)) if jockey else "",
                trainer_g1_wins=cnt("T" + norm(trainer)) if trainer else "")


def runner_features(r, by_horse, g1w, asof, going=""):
    """当日用: 出走馬1頭の特徴量をまとめて付ける(r に hweight/hw_change があれば馬体重も)。"""
    r.update(horse_features(by_horse.get(r["horse"], []), asof, going))
    r.update(people_features(g1w, r.get("jockey", ""), r.get("trainer", ""), asof))
    r.update(people_rates(r.get("jockey", ""), r.get("trainer", ""), asof))
    r.update(race_day_features(going, r.get("hweight", ""), r.get("hw_change", "")))
    return r


_PEOPLE = None


def people_rates_index():
    """全レース(重賞以外を含む)から、騎手・調教師ごとの出走日と着順の一覧を作る(1回だけ)。"""
    global _PEOPLE
    if _PEOPLE is None:
        import bisect  # noqa: F401
        import fetch_all_races
        idx = defaultdict(list)
        for r in fetch_all_races.read_all():
            if r["surface"] not in ("芝", "ダ"):
                continue
            fin = int(r["finish"]) if r["finish"] else 99
            idx["J" + norm(r["jockey"])].append((r["date"], fin))
            idx["T" + norm(r["trainer"])].append((r["date"], fin))
        for v in idx.values():
            v.sort()
        _PEOPLE = idx
    return _PEOPLE


def people_rates(jockey, trainer, asof, days=365):
    """直近 days 日の全レースでの勝率・3着内率(騎手・調教師)。出走10回未満は欠損。"""
    import bisect
    idx = people_rates_index()
    lo, hi = (asof - timedelta(days=days)).isoformat(), asof.isoformat()
    out = {}
    for pre, name, key in (("J", jockey, "jockey"), ("T", trainer, "trainer")):
        v = idx.get(pre + norm(name), []) if name else []
        a, b = bisect.bisect_left(v, (lo,)), bisect.bisect_left(v, (hi,))
        runs = v[a:b]
        out[key + "_win_rate"] = round(sum(f == 1 for _, f in runs) / len(runs), 4) if len(runs) >= 10 else ""
        out[key + "_top3_rate"] = round(sum(f <= 3 for _, f in runs) / len(runs), 4) if len(runs) >= 10 else ""
    return out


def is_target(r):
    return r["grade"] == 1 and r["surface"] == "芝" and r["dist"] >= 2000 and r["age"] != "2"


def build_train(rows, by_horse, g1w, path="data/train_races.csv", target=None, include_2yo=False):
    target = target or is_target
    races = defaultdict(list)
    for r in rows:
        races[(r["date"], r["race"])].append(r)
    out = []
    for (dt, name), rs in sorted(races.items()):
        if rs[0]["grade"] == 0 or not target(rs[0]) or (not include_2yo and any(x["age"] == "2" for x in rs)):
            continue
        if sum(x["fin"] == 1 for x in rs) != 1:
            continue  # 同着などは除外
        d = rs[0]["d"]
        for x in rs:
            if not x["popularity"]:
                continue  # 取消・除外
            f = dict(race_id=f"{dt}_{name}", year=d.year, date=dt, race=name, dist=x["dist"], grade=x["grade"], surface=x["surface"],
                     is_arima=int(name == "有馬記念"), is_2yo=int(all(y["age"] == "2" for y in rs)), horse=x["horse"], finish=x["finish"],
                     popularity=x["popularity"], age=x["age"], sex=x["sex"], sex_f=int(x["sex"] == "牝"),
                     gate=x["gate"], num=x["num"], weight=x["weight"], jockey=x["jockey"], trainer=x["trainer"])
            f.update(horse_features(by_horse[x["horse"]], d, x.get("going", "")))
            f.update(race_day_features(x.get("going", ""), x.get("hweight", ""), x.get("hw_change", "")))
            f.update(people_features(g1w, x["jockey"], x["trainer"], d))
            f.update(people_rates(x["jockey"], x["trainer"], d))
            out.append(f)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, TRAIN_COLS, lineterminator="\n"); w.writeheader(); w.writerows(out)
    ids = {o["race_id"] for o in out}
    print(f"{path}: {len(ids)}レース / {len(out)}頭 (うち有馬記念 {len({o['race_id'] for o in out if o['is_arima']})}レース)")


def fill_entries(by_horse, g1w, path="data/arima_2026_entries.csv", going=""):
    """going: 当日の馬場(空なら良とみなす)。出走表に hweight/hw_change 列があれば使う。"""
    with open(path, encoding="utf-8") as f:
        rd = csv.DictReader(f)
        cols, rows = rd.fieldnames, list(rd)
    cols = cols + [c for c in FEATURE_COLS if c not in cols]
    for r in rows:
        r.update(horse_features(by_horse.get(r["horse"], []), ARIMA_2026, going))
        r.update(race_day_features(going, r.get("hweight_today", ""), r.get("hw_change_today", "")))
        r.update(people_features(g1w, r.get("jockey", ""), r.get("trainer", ""), ARIMA_2026))
        r.update(people_rates(r.get("jockey", ""), r.get("trainer", ""), ARIMA_2026))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print(f"{path}: {len(rows)}頭")


if __name__ == "__main__":
    rows, by_horse, g1w = load()
    build_train(rows, by_horse, g1w)
    # 期待値買いの検証・他のG1用: 平地の全重賞(2歳戦を含む。is_2yo 列で区別)
    build_train(rows, by_horse, g1w, "data/train_all.csv", target=lambda r: True, include_2yo=True)
    try:
        fill_entries(by_horse, g1w)
    except FileNotFoundError:
        pass
