"""期待値買いの定期検証: 記録した最終オッズ(data/odds/)と重賞の結果で、
「当日ツールが勧める買い目(期待値 >= MIN_EV)」を買っていたらどうなったかを集計する。

- 対象: オッズを記録した日の重賞(結果と特徴量が data/train_all.csv にあるレース)
- 確率: 同条件の過去重賞で学習したモデル(人気あり、LightGBMとの平均)3割 + 単勝オッズ7割(raceday.py と同じ)
- 単勝は確定オッズで払戻が決まる。複勝は記録した下限オッズで控えめに計算
- 1点100円の均等買い(ケリーの賭け金は使わず、まず「期待値の判定が当たるか」だけを見る)
結果は data/value_report.json に保存し、月ごとの集計を表示する。
使い方: python tools/value_check.py"""
import csv
import glob
import html
import json
import os
import sys
from collections import defaultdict
from datetime import date

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np  # noqa: E402
from keiba.bets import order_probs  # noqa: E402
from keiba.features import build_matrix  # noqa: E402
from keiba.ensemble import blend, fit_gbm  # noqa: E402
from keiba.model import ConditionalLogit  # noqa: E402

BLEND = 0.3
MIN_EV = 1.15
MAX_TAN, MAX_FUKU = 50.0, 50.0 / 3  # raceday.py の --max-odds と同じ上限(大穴は買わない)
REPORT = "data/value_report.json"


def races_by_date():
    by = defaultdict(lambda: defaultdict(list))
    with open("data/train_all.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by[r["date"]][r["race_id"]].append(r)
    return by


def evaluate():
    import update_g1  # load_train を使う
    train = races_by_date()
    bets = []
    for path in sorted(glob.glob("data/odds/*.jsonl")):
        # 発売中に記録した途中のオッズ(前日発売など)は使わず、レースごとに最終オッズだけを使う
        latest = {}
        for line in open(path, encoding="utf-8"):
            j = json.loads(line)
            if j.get("final"):
                latest[(j["venue"], j["race_no"])] = j
        for od in latest.values():
            if not html.unescape(od.get("grade", "")).startswith("G"):
                continue
            names = {x["horse"] for x in od["runners"]}
            # 同じ日の重賞のうち、出走馬が一番重なるレースを結果として使う
            cand = sorted(train.get(od["date"], {}).values(), key=lambda rs: -len(names & {r["horse"] for r in rs}))
            if not cand or len(names & {r["horse"] for r in cand[0]}) < len(names) * 0.8:
                continue
            rs = [r for r in cand[0] if r["horse"] in names]
            odds = {x["horse"]: x for x in od["runners"]}
            r0 = rs[0]
            t = dict(surface=r0["surface"], dist=int(r0["dist"]), two=r0["is_2yo"] == "1", day=date.fromisoformat(r0["date"]))
            X = build_matrix(rs)
            p = blend(ConditionalLogit(30.0, True).fit(update_g1.load_train(t)).predict_proba(X), X, fit_gbm(before=r0["date"]))
            tan = np.array([float(odds[r["horse"]]["tan"]) for r in rs])
            po = (1 / tan) / (1 / tan).sum()
            p = np.exp(BLEND * np.log(p) + (1 - BLEND) * np.log(po))
            p /= p.sum()
            _, P12, P123 = order_probs(p)
            n_place = 2 if len(rs) <= 7 else 3
            if n_place == 2:
                pplace = P12.sum(axis=1) + P12.sum(axis=0)
            else:
                pplace = P123.sum(axis=(1, 2)) + P123.sum(axis=(0, 2)) + P123.sum(axis=(0, 1))
            for i, r in enumerate(rs):
                fin = int(r["finish"]) if r["finish"] else None
                if p[i] * tan[i] >= MIN_EV and tan[i] <= MAX_TAN:
                    bets.append(dict(date=r0["date"], race=r0["race"], bet="単勝", horse=r["horse"], odds=float(tan[i]),
                                     ev=round(float(p[i] * tan[i]), 3), ret=round(100 * tan[i]) if fin == 1 else 0))
                fm = odds[r["horse"]].get("fuku_min")
                if fm and pplace[i] * fm >= MIN_EV and fm <= MAX_FUKU:
                    bets.append(dict(date=r0["date"], race=r0["race"], bet="複勝", horse=r["horse"], odds=float(fm),
                                     ev=round(float(pplace[i] * fm), 3),
                                     ret=round(100 * fm) if fin and fin <= n_place else 0))
    return bets


def summarize(bets):
    out = defaultdict(lambda: dict(n=0, hit=0, cost=0, ret=0))
    for b in bets:
        for k in (b["date"][:7], "合計"):
            s = out[(k, b["bet"])]
            s["n"] += 1
            s["hit"] += b["ret"] > 0
            s["cost"] += 100
            s["ret"] += b["ret"]
    return {f"{k}|{bet}": v for (k, bet), v in sorted(out.items())}


if __name__ == "__main__":
    bets = evaluate()
    summ = summarize(bets)
    n_races = len({(b["date"], b["race"]) for b in bets})
    os.makedirs("data", exist_ok=True)
    json.dump(dict(min_ev=MIN_EV, n_races_with_bets=n_races, bets=bets, summary=summ),
              open(REPORT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"買い目が出たレース {n_races}  買い目 {len(bets)}点")
    for k, s in summ.items():
        print(f'{k:<14} {s["hit"]}/{s["n"]} 的中  回収率 {s["ret"] / s["cost"]:.0%}')
