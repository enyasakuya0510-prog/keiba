"""レース当日用: JRAの最新オッズを取得し、モデルの確率と比べて期待値の高い馬券と賭け金を出す。

使い方: python raceday.py --budget 10000                  # 有馬記念(2026-12-27 中山11R)
        python raceday.py --date 20261213 --race 11 --budget 10000   # 他のレースで試す

注意(重要):
- この買い方で利益が出ることは検証できていない(過去のオッズが手に入らないため)。
  過去の検証では、どの買い方も回収率100%未満だった(README参照)。
- 確率はモデル3割・オッズ7割で混ぜた値(モデルだけを信じすぎないため)。
- 学習は芝2000m以上のG1。ダートや短距離のレースには向かない。
- 賭け金はケリー基準の1/4、1点は予算の10%まで、合計は予算の30%まで。
- オッズは締切まで動く。締切直前にもう一度実行すること。"""
import argparse
import html
import re
import subprocess
import sys
from datetime import date

import numpy as np

sys.path.insert(0, "tools")
from build_features import load, runner_features  # noqa: E402
from keiba.bets import order_probs  # noqa: E402
from keiba.features import FEATURES, build_matrix, read_races  # noqa: E402
from keiba.model import ConditionalLogit  # noqa: E402
from keiba.ensemble import blend, fit_gbm  # noqa: E402

H = "https://www.jra.go.jp"
VENUES = {"中山": "06", "東京": "05", "阪神": "09", "京都": "08", "中京": "07"}


def post(path, cname):
    r = subprocess.run(["curl", "-sS", "-m", "40", "-L", "-X", "POST", "-d", "cname=" + cname, H + path],
                       capture_output=True, check=True)
    return r.stdout.decode("cp932", errors="ignore")


def txt(x):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip()


def find_race(ymd, venue_code, race_no):
    """オッズ画面をたどって、そのレースの券種別ページの cname を返す。"""
    top = post("/JRADB/accessO.html", "pw15oli00/6D")
    for c in set(re.findall(r"'(pw15orl[01]0" + venue_code + r"\d{8}" + ymd + r"/\w\w)'", top)):
        day = post("/JRADB/accessO.html", c)
        key = venue_code + r"\d{8}" + f"{race_no:02d}" + ymd
        found = {}
        for kind in ("1", "4", "5"):
            m = re.search(r"'(pw15" + kind + r"ou(?:10|S3)" + key + r"Z\d*/\w\w)'", day)
            if m:
                found[kind] = m.group(1)
        if "1" in found:
            return found
    return None


def current_going(ymd, venue="中山"):
    """JRA馬場情報ページの芝の馬場状態。開催日と競馬場が一致しなければ ""(=良として扱う)。
    馬場情報は競馬場ごとに index.html / index2.html / index3.html に分かれている。"""
    for page in ("", "index2.html", "index3.html"):
        try:
            r = subprocess.run(["curl", "-sS", "-m", "30", "-L", H + "/keiba/baba/" + page], capture_output=True, check=True)
        except subprocess.CalledProcessError:
            continue
        s = re.sub(r"(\| ?)+", "|", re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "|", r.stdout.decode("cp932", errors="ignore"))))
        m = re.search(r"第\d+回(\S{2})競馬第\d+日\|?（(\d{4})年(\d{1,2})月(\d{1,2})日.{0,120}?天候：\|[^|]+\|芝\|(良|稍重|重|不良)", s)
        if m and m.group(1) == venue and f"{m.group(2)}{int(m.group(3)):02d}{int(m.group(4)):02d}" == ymd:
            return m.group(5)
    return ""


def parse_tanpuku(t):
    rows, waku = [], ""
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", t, re.S):
        w = re.search(r"/waku/(\d)\.png", tr)
        waku = w.group(1) if w else waku  # 枠セルは rowspan で省略される
        d = {k: v for k, v in re.findall(r'<td class="(\w+)"[^>]*>(.*?)</td>', tr, re.S)}
        if "horse" not in d or "odds_tan" not in d:
            continue
        fmin = re.search(r'class="min">([\d.]+)', d.get("odds_fuku", ""))
        age = txt(d.get("age", ""))
        try:
            tan = float(txt(d["odds_tan"]))
        except ValueError:
            continue  # 取消・除外
        hw = re.match(r"\s*(\d{3})\s*(?:<span>)?\(?([+\-]?\d+)?", d.get("h_weight", ""))
        rows.append(dict(gate=waku, num=txt(d["num"]), horse=txt(d["horse"]), tan=tan,
                         hweight=hw.group(1) if hw else "", hw_change=(hw.group(2) or "") if hw else "",
                         fuku=float(fmin.group(1)) if fmin else None,
                         age=re.sub(r"\D", "", age), sex=re.sub(r"\d", "", age),
                         weight=txt(d.get("weight", "")), jockey=txt(d.get("jockey", "")),
                         trainer=txt(d.get("trainer", ""))))
    return rows


def parse_pairs(t):
    """馬連・ワイド -> {(a, b): オッズ(ワイドは下限)}"""
    out = {}
    for cap, body in re.findall(r"<caption>(\d+)</caption>(.*?)</table>", t, re.S):
        for b, o in re.findall(r'<th scope="row">(\d+)</th>\s*<td[^>]*>(.*?)</td>', body, re.S):
            m = re.search(r"([\d.]+)", txt(o))
            if m:
                out[(int(cap), int(b))] = float(m.group(1))
    return out


def kelly(p, o):
    return max(0.0, (p * o - 1) / (o - 1)) if o > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="20261227")
    ap.add_argument("--venue", default="中山")
    ap.add_argument("--race", type=int, default=11)
    ap.add_argument("--budget", type=int, default=10000)
    ap.add_argument("--max-odds", type=float, default=50.0,
                    help="これより高いオッズは買わない(大穴はモデルの確率が当てにならないため。複勝・ワイドは1/3の値)")
    ap.add_argument("--min-ev", type=float, default=1.15, help="この期待値以上だけ買う(既定1.15)")
    ap.add_argument("--blend", type=float, default=0.3, help="モデルの重み(残りはオッズ。既定0.3)")
    a = ap.parse_args()

    pages = find_race(a.date, VENUES[a.venue], a.race)
    if not pages:
        sys.exit(f"{a.date} のレース({a.race}R)のオッズが見つかりません。発売開始前の可能性があります"
                 "(即PATでは有馬記念は12/25(金)18:30から発売)。")
    runners = parse_tanpuku(post("/JRADB/accessO.html", pages["1"]))
    umaren = parse_pairs(post("/JRADB/accessO.html", pages["4"])) if "4" in pages else {}
    wide = parse_pairs(post("/JRADB/accessO.html", pages["5"])) if "5" in pages else {}
    n = len(runners)

    # 特徴量(重賞成績から)と人気
    asof = date(int(a.date[:4]), int(a.date[4:6]), int(a.date[6:]))
    _, by_horse, g1w = load()
    order = np.argsort([r["tan"] for r in runners])
    for rank, i in enumerate(order, 1):
        runners[i]["popularity"] = rank
    going = current_going(a.date, a.venue)
    print(f"馬場: {going or '発表なし(良として計算)'}")
    for r in runners:
        r.update(sex_f=int(r["sex"] == "牝"))  # odds列は学習時に無かったので入れない(人気だけ使う)
        runner_features(r, by_horse, g1w, asof, going)
        for k, v in list(r.items()):
            r[k] = "" if v is None else str(v)
    X = build_matrix(runners)

    hist = [(x, w) for x, w in ((build_matrix(rs), next((i for i, q in enumerate(rs) if q["finish"] == "1"), None))
                                 for rs in read_races("data/train_races.csv").values()) if w is not None]
    model = ConditionalLogit(30.0, True).fit(hist)
    pm = blend(model.predict_proba(X), X, fit_gbm(before=f"{a.date[:4]}-{a.date[4:6]}-{a.date[6:]}"))
    tan = np.array([float(r["tan"]) for r in runners])
    po = (1 / tan) / (1 / tan).sum()  # オッズから(控除分を除いた)市場の確率
    p = np.exp(a.blend * np.log(pm) + (1 - a.blend) * np.log(po))
    p /= p.sum()

    _, P12, P123 = order_probs(p)
    top3 = P123.sum(axis=(1, 2)) + P123.sum(axis=(0, 2)) + P123.sum(axis=(0, 1))
    num = {int(r["num"]): i for i, r in enumerate(runners)}

    cands = []
    for i, r in enumerate(runners):
        cands.append(("単勝", r["horse"], p[i], float(r["tan"])))
        if r["fuku"]:
            cands.append(("複勝", r["horse"], top3[i], float(r["fuku"])))
    for (x, y), o in umaren.items():
        if x in num and y in num:
            i, j = num[x], num[y]
            cands.append(("馬連", f"{runners[i]['horse']}-{runners[j]['horse']}", P12[i, j] + P12[j, i], o))
    for (x, y), o in wide.items():
        if x in num and y in num:
            i, j = num[x], num[y]
            pw = P123[[i, j]][:, [i, j]].sum() + P123[i, :, j].sum() + P123[j, :, i].sum() \
                + P123[:, i, j].sum() + P123[:, j, i].sum()
            cands.append(("ワイド", f"{runners[i]['horse']}-{runners[j]['horse']}", pw, o))

    print(f"{a.date} {a.venue}{a.race}R  {n}頭  予算 {a.budget:,}円")
    print("\n確率(モデルとオッズの混合)の上位:")
    for i in np.argsort(-p)[:8]:
        r = runners[i]
        print(f"  {r['num']:>2} {r['horse']:<12} 勝率 {p[i]:5.1%} (モデル {pm[i]:5.1%} / オッズ {po[i]:5.1%})  単勝 {float(r['tan']):>6.1f}倍")

    cap = {"単勝": a.max_odds, "馬連": a.max_odds * 2}
    good = sorted([c for c in cands if c[2] * c[3] >= a.min_ev and c[3] <= cap.get(c[0], a.max_odds / 3)],
                  key=lambda c: -(c[2] * c[3]))
    print(f"\n期待値 {a.min_ev} 以上の馬券: {len(good)}点")
    bets, total = [], 0
    for bet, name, pr, o in good:
        stake = int(min(a.budget * kelly(pr, o) / 4, a.budget * 0.10) // 100 * 100)
        if stake < 100 or total + stake > a.budget * 0.30:
            continue
        bets.append((bet, name, pr, o, stake))
        total += stake
    if not bets:
        print("  → 該当なし。見送りをおすすめします(買うなら期待値が1を下回る=長く続けるほど減る馬券です)。")
        best = sorted(cands, key=lambda c: -(c[2] * c[3]))[:5]
        print("  参考: 期待値が高い順")
        for bet, name, pr, o in best:
            print(f"    {bet:<4} {name:<28} 的中確率 {pr:5.1%}  オッズ {o:>6.1f}  期待値 {pr * o:.2f}")
        return
    print(f"{'券種':<4} {'買い目':<28} {'的中確率':>7} {'オッズ':>7} {'期待値':>6} {'金額':>7}")
    for bet, name, pr, o, stake in bets:
        print(f"{bet:<4} {name:<28} {pr:>7.1%} {o:>7.1f} {pr * o:>6.2f} {stake:>6,}円")
    print(f"合計 {total:,}円(予算の{total / a.budget:.0%})")
    print("\n※ 利益は保証されません。オッズは締切まで変わるので直前に再実行してください。")


if __name__ == "__main__":
    main()
