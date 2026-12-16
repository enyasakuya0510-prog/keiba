"""答え合わせ: G1の予想(券種ごとの本命1点)を、結果と払戻金で採点して成績表にする。

- 予想の記録: update_g1.py が発走前に data/predictions/<日付>_<レース名>.json へ保存(発走後は上書きしない)
- 今年すでに終わったG1は、そのレースより前のデータだけで後から計算した「参考」を作る(--backfill)
  このときの人気は確定人気(実際に買えたオッズとは少し違う)
- 採点: data/jyusyo_results.csv の着順と data/payouts.csv の払戻。各券種100円(応援馬券は単勝+複勝で200円)
使い方: python tools/scorecard.py [--backfill 2026]"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np  # noqa: E402
from keiba.bets import BET_TYPES, bet_probs, top_picks  # noqa: E402
from keiba.features import build_matrix  # noqa: E402
from keiba.ensemble import blend, fit_gbm  # noqa: E402
from keiba.model import ConditionalLogit  # noqa: E402

JST = timezone(timedelta(hours=9))
PRED_DIR = "data/predictions"
ORDERED = ("馬単", "3連単")
COST = {b: (200 if b == "応援馬券" else 100) for b in BET_TYPES}


def picks_from_probs(p, runners):
    """券種ごとの本命1点 -> [{bet, horses(馬名の並び) or gates(枠連), prob}]"""
    bp = bet_probs(p, [r.get("gate") for r in runners])
    out = []
    for bet in BET_TYPES:
        if bet not in bp:
            continue
        (c, v), = top_picks(bp[bet], 1)
        if bet == "枠連":
            out.append(dict(bet=bet, gates=[int(x) for x in c], prob=float(v)))
        else:
            out.append(dict(bet=bet, horses=[runners[i]["horse"] for i in c], prob=float(v)))
    return out


def save_snapshot(t, picks, has_odds, post="15:39"):
    """発走前だけ保存(発走予定の目安 post を過ぎたら上書きしない)。"""
    now = datetime.now(JST)
    hh, mm = map(int, post.split(":"))
    if now >= datetime(t["day"].year, t["day"].month, t["day"].day, hh, mm, tzinfo=JST):
        return False
    os.makedirs(PRED_DIR, exist_ok=True)
    with open(os.path.join(PRED_DIR, f'{t["day"].isoformat()}_{t["name"]}.json'), "w", encoding="utf-8") as f:
        json.dump(dict(date=t["day"].isoformat(), name=t["name"], source="live", has_odds=has_odds,
                       saved_at=now.strftime("%Y-%m-%d %H:%M"), picks=picks), f, ensure_ascii=False, indent=1)
    return True


def load_results():
    """-> {date: (race名, {馬名: dict(finish, num, gate)})}(その日の平地G1)"""
    by = defaultdict(list)
    with open("data/jyusyo_results.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["grade"] == "1" and r["surface"] in ("芝", "ダ") and "障害" not in r["race"] and "J" not in r["race"][:2]:
                by[(r["date"], r["race"])].append(r)
    out = {}
    for (d, name), rs in by.items():
        out[d] = (name, {r["horse"]: dict(finish=int(r["finish"]) if r["finish"] else None, num=r["num"], gate=r["gate"])
                         for r in rs})
    return out


def load_payouts():
    pay = defaultdict(dict)
    with open("data/payouts.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pay[r["race_id"]][(r["bet"], r["combo"].replace(" ", ""))] = int(r["yen"])
    return pay


def grade_pick(pk, horses, pay):
    """-> (的中か, 払戻円)。払戻データが無いレースは (的中か, None)。"""
    bet = pk["bet"]
    if bet == "枠連":
        win = sorted(int(h["gate"]) for h in horses.values() if h["finish"] in (1, 2))
        hit = sorted(pk["gates"]) == win
        key = ("枠連", "-".join(map(str, sorted(pk["gates"]))))
    else:
        hs = [horses.get(n) for n in pk["horses"]]
        if any(h is None for h in hs):
            return False, 0  # 取消・除外など(返還だが簡単のため外れ扱い)
        fins = [h["finish"] for h in hs]
        nums = [int(h["num"]) for h in hs]
        n_place = 2 if len(horses) <= 7 else 3
        if bet == "単勝":
            hit = fins[0] == 1
        elif bet in ("複勝", "応援馬券"):
            hit = fins[0] is not None and fins[0] <= n_place
        elif bet == "ワイド":
            hit = all(f is not None and f <= 3 for f in fins)
        elif bet == "馬連":
            hit = sorted(fins, key=lambda x: x or 99) == [1, 2]
        elif bet == "馬単":
            hit = fins == [1, 2]
        elif bet == "3連複":
            hit = sorted(fins, key=lambda x: x or 99) == [1, 2, 3]
        else:
            hit = fins == [1, 2, 3]
        if bet == "応援馬券":
            if not hit:
                return False, 0
            w, p = pay.get(("単勝", str(nums[0]))), pay.get(("複勝", str(nums[0])))
            if p is None:
                return True, None
            return True, p + (w or 0)
        combo = "-".join(map(str, nums if bet in ORDERED else sorted(nums)))
        key = (bet, combo)
    if not hit:
        return False, 0
    return True, pay.get(key)


def backfill(year):
    """その年の終わったG1を、レース前のデータだけで予想し直して data/predictions に保存(参考)。"""
    import update_g1  # 循環importを避ける
    by = defaultdict(list)
    with open("data/train_all.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by[r["race_id"]].append(r)
    n = 0
    for rid, rs in sorted(by.items()):
        r0 = rs[0]
        if r0["grade"] != "1" or int(r0["year"]) != year:
            continue
        path = os.path.join(PRED_DIR, f'{r0["date"]}_{r0["race"]}.json')
        if os.path.exists(path) and json.load(open(path, encoding="utf-8"))["source"] == "live":
            continue
        t = dict(surface=r0["surface"], dist=int(r0["dist"]), two=r0["is_2yo"] == "1",
                 day=date.fromisoformat(r0["date"]))
        hist = update_g1.load_train(t)
        X = build_matrix(rs)
        p = blend(ConditionalLogit(30.0, True).fit(hist).predict_proba(X), X, fit_gbm(before=r0["date"]))
        os.makedirs(PRED_DIR, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(date=r0["date"], name=r0["race"], source="backfill", has_odds=True,
                           saved_at="", picks=picks_from_probs(p, rs)), f, ensure_ascii=False, indent=1)
        n += 1
    return n


def grade_all():
    """-> (races, summary)。races: [{date, name, source, cells:{bet: (label, hit, yen)}}]、summary: {bet: dict(n, hit, cost, ret)}"""
    res, pay = load_results(), load_payouts()
    races, summ = [], {b: dict(n=0, hit=0, cost=0, ret=0, unknown=0) for b in BET_TYPES}
    for path in sorted(glob.glob(os.path.join(PRED_DIR, "*.json"))):
        pr = json.load(open(path, encoding="utf-8"))
        if pr["date"] not in res:
            continue  # まだ結果が無い
        name, horses = res[pr["date"]]
        rp = pay.get(f'{pr["date"]}_{name}', {})
        cells = {}
        for pk in pr["picks"]:
            hit, yen = grade_pick(pk, horses, rp)
            label = ("枠 " + "-".join(map(str, pk["gates"]))) if "gates" in pk else \
                (" → " if pk["bet"] in ORDERED else " - ").join(pk["horses"])
            cells[pk["bet"]] = (label, hit, yen)
            s = summ[pk["bet"]]
            s["n"] += 1
            s["hit"] += hit
            if yen is None:
                s["unknown"] += 1  # 払戻データなし(的中だが金額不明)
            else:
                s["cost"] += COST[pk["bet"]]
                s["ret"] += yen
        races.append(dict(date=pr["date"], name=name, source=pr["source"], cells=cells))
    return races, summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", type=int)
    a = ap.parse_args()
    if a.backfill:
        print("参考予想を作成:", backfill(a.backfill), "レース")
    races, summ = grade_all()
    for r in races:
        print(r["date"], r["name"], r["source"], " ".join(f'{b}{"○" if h else "×"}' for b, (_, h, _) in r["cells"].items()))
    for b, s in summ.items():
        if s["n"]:
            rr = f'{s["ret"] / s["cost"]:.0%}' if s["cost"] else "-"
            print(f'{b:<5} 的中 {s["hit"]}/{s["n"]}  回収率 {rr}')
