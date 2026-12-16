"""重賞結果(data/jyusyo_results.csv)から、各馬の有馬記念前の近走・G1実績・距離適性を計算し
data/arima_history.csv(過去)と data/arima_2026_entries.csv(今年)の特徴量列を埋める。
注意: 使うのは重賞(G1〜G3)の出走のみ。条件戦・オープン特別は含まれない。2005年以前の実績も含まれない。
使い方: python tools/build_features.py"""
import csv
from collections import defaultdict
from datetime import date, timedelta

FEATURE_COLS = ["recent3_avg_finish", "g1_wins", "g1_place_rate", "last_g1_finish",
                "long_win_rate", "nakayama_top3_rate", "ran_2500"]

def load_runs(path="data/jyusyo_results.csv"):
    runs = defaultdict(list)
    arima_date = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = date.fromisoformat(r["date"])
            if r["race"] == "有馬記念" and r["grade"] == "1":
                arima_date[d.year] = d
            runs[r["horse"]].append(dict(date=d, grade=int(r["grade"]), venue=r["venue"],
                                         dist=int(r["dist"] or 0), finish=int(r["finish"]) if r["finish"] else None))
    for v in runs.values():
        v.sort(key=lambda x: x["date"])
    return runs, arima_date

def horse_features(runs, asof):
    """runs: その馬の重賞出走(日付順)。asof より前だけを使う。"""
    past = [r for r in runs if r["date"] < asof]
    out = {c: "" for c in FEATURE_COLS}
    if not past:
        # 重賞出走が無い馬: 実績ゼロとして扱える列は0、近走系は欠損のまま
        out.update(g1_wins=0, g1_place_rate=0, long_win_rate=0, nakayama_top3_rate=0, ran_2500=0)
        return out
    recent = [r for r in past if r["date"] >= asof - timedelta(days=365) and r["finish"]][-3:]
    if recent:
        out["recent3_avg_finish"] = round(sum(min(r["finish"], 10) for r in recent) / len(recent), 2)
    g1 = [r for r in past if r["grade"] == 1]
    out["g1_wins"] = sum(r["finish"] == 1 for r in g1)
    out["g1_place_rate"] = round(sum(bool(r["finish"]) and r["finish"] <= 3 for r in g1) / len(g1), 3) if g1 else 0
    g1f = [r for r in g1 if r["finish"]]
    if g1f:
        out["last_g1_finish"] = min(g1f[-1]["finish"], 10)
    lg = [r for r in past if r["dist"] >= 2200 and r["finish"]]
    out["long_win_rate"] = round(sum(r["finish"] == 1 for r in lg) / len(lg), 3) if lg else 0
    nk = [r for r in past if r["venue"] == "中山" and r["finish"]]
    out["nakayama_top3_rate"] = round(sum(r["finish"] <= 3 for r in nk) / len(nk), 3) if nk else 0
    out["ran_2500"] = int(any(r["dist"] >= 2400 for r in past))
    return out

def fill(path, runs, arima_date):
    with open(path, encoding="utf-8") as f:
        rd = csv.DictReader(f)
        cols, rows = rd.fieldnames, list(rd)
    for r in rows:
        r.update(horse_features(runs.get(r["horse"], []), arima_date[int(r["year"])]))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    n = sum(1 for r in rows if r["recent3_avg_finish"] != "")
    print(f"{path}: {len(rows)}行, 近走あり {n}行")

if __name__ == "__main__":
    runs, ad = load_runs()
    ad.setdefault(2026, date(2026, 12, 27))
    fill("data/arima_history.csv", runs, ad)
    try:
        fill("data/arima_2026_entries.csv", runs, ad)
    except FileNotFoundError:
        pass
