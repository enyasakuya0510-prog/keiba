"""今週(と翌週)のG1を探して予想し、「今週のG1 本命チェッカー」のページ(artifact_g1/index.html)を作る。

- 対象: JRAの「特別レース登録馬」に出ている平地G1(名前で判定)
- 学習: 芝2000m以上の古馬G1は同条件のG1のみ。他は同じ馬場・距離±400m・(2歳戦なら2歳戦のみ)の全重賞
- オッズが発売されていれば、人気を使うモデル3割・オッズ7割で混合
使い方: python tools/update_g1.py [--no-fetch]
- 学習データの選び方は same_kind を参照"""
import argparse
import csv
import html
import json
import os
import re
import sys
import unicodedata
from datetime import date, datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import build_features as bf  # noqa: E402
import conditions  # noqa: E402
import fetch_all_races  # noqa: E402
import fetch_jyusyo  # noqa: E402
import numpy as np  # noqa: E402
import raceday  # noqa: E402
import notify  # noqa: E402
import paycalc  # noqa: E402
import scorecard  # noqa: E402
from fetch_entries_2026 import curl  # noqa: E402
from keiba.bets import BET_TYPES, bet_probs, payout_outcomes, top_picks  # noqa: E402
from keiba.features import build_matrix  # noqa: E402
from keiba.model import ConditionalLogit  # noqa: E402
from keiba.ensemble import blend, fit_gbm  # noqa: E402

JST = timezone(timedelta(hours=9))
BLEND = 0.3
H = "https://www.jra.go.jp"
VENUE = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
         "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}
# 平地G1: (名前に含まれる語, 馬場, 距離, 2歳戦)
G1 = [("フェブラリー", "ダ", 1600, False), ("高松宮記念", "芝", 1200, False), ("大阪杯", "芝", 2000, False),
      ("桜花賞", "芝", 1600, False), ("皐月賞", "芝", 2000, False), ("天皇賞(春)", "芝", 3200, False),
      ("NHKマイル", "芝", 1600, False), ("ヴィクトリアマイル", "芝", 1600, False), ("オークス", "芝", 2400, False),
      ("優駿牝馬", "芝", 2400, False), ("ダービー", "芝", 2400, False), ("東京優駿", "芝", 2400, False),
      ("安田記念", "芝", 1600, False), ("宝塚記念", "芝", 2200, False), ("スプリンターズ", "芝", 1200, False),
      ("秋華賞", "芝", 2000, False), ("菊花賞", "芝", 3000, False), ("天皇賞(秋)", "芝", 2000, False),
      ("エリザベス女王杯", "芝", 2200, False), ("マイルチャンピオンシップ", "芝", 1600, False),
      ("マイルCS", "芝", 1600, False), ("ジャパンC", "芝", 2400, False), ("ジャパンカップ", "芝", 2400, False),
      ("チャンピオンズ", "ダ", 1800, False), ("阪神ジュベナイル", "芝", 1600, True), ("阪神JF", "芝", 1600, True),
      ("朝日杯", "芝", 1600, True), ("朝日フューチュリティ", "芝", 1600, True), ("ホープフル", "芝", 2000, True),
      ("有馬記念", "芝", 2500, False)]


def nfkc(s):
    return unicodedata.normalize("NFKC", s).replace(" ", "")


def find_g1():
    lst = raceday.post("/JRADB/accessT.html", "pw03trl00/29")
    out, seen = [], set()
    for c, name in re.findall(r"doAction\('/JRADB/accessT.html',\s*'(pw03tde00\d+/\w\w)'\)[^>]*>\s*([^<]+?)\s*<", lst):
        n = nfkc(name)
        hit = next((g for g in G1 if nfkc(g[0]) in n), None)
        m = re.match(r"pw03tde00(\d\d)(\d\d)(\d\d)(\d\d)(\d{8})/", c)
        if not hit or not m or c in seen:
            continue
        seen.add(c)
        ymd = m.group(5)
        out.append(dict(name=name.strip(), tde=c, venue_code=m.group(1), race_no=int(m.group(4)), ymd=ymd,
                        day=date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:])), surface=hit[1], dist=hit[2], two=hit[3]))
    # 出馬表(確定した出走馬・枠・騎手)が出ていれば、特別登録より優先する(登録の一覧はしばらく残る)
    have = {(t["ymd"], t["venue_code"], t["race_no"]): t for t in out}
    try:
        top = raceday.post("/JRADB/accessD.html", "pw01dli00/F3")
    except Exception:
        return out
    for day in sorted(set(re.findall(r"'(pw01drl00\d{18}/\w\w)'", top))):
        page = raceday.post("/JRADB/accessD.html", day)
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S):
            m = re.search(r"CNAME=(pw01dde01(\d\d)\d{8}(\d\d)(\d{8})/\w\w)", tr)
            nm = re.search(r'class="stakes">\s*([^<]+?)\s*<', tr)
            if not m or not nm:
                continue
            n = nfkc(nm.group(1))
            hit = next((g for g in G1 if nfkc(g[0]) in n), None)
            ymd = m.group(4)
            key = (ymd, m.group(2), int(m.group(3)))
            if not hit:
                continue
            if key in have:
                have[key].setdefault("dde", m.group(1))
                continue
            have[key] = dict(name=nm.group(1).strip(), tde=None, dde=m.group(1), venue_code=m.group(2),
                            race_no=int(m.group(3)), ymd=ymd, day=date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:])),
                            surface=hit[1], dist=hit[2], two=hit[3])
            out.append(have[key])
    return out


def entries_dde(t):
    """出馬表ページから出走馬(枠・馬番・性齢・斤量・騎手・調教師)を読む。"""
    page = curl(H + "/JRADB/accessD.html?CNAME=" + t["dde"])
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S):
        h = re.search(r'class="name">(?:<span class="horse_icon">.*?</span>)?<a[^>]*>([^<]+)</a>', tr, re.S)
        num = re.search(r'<td class="num">(\d+)', tr)
        if not h or not num:
            continue
        w = re.search(r"/waku/(\d)\.png", tr)
        sa = re.search(r'<p class="age">(牡|牝|せん|セン)(\d+)', tr)
        wt = re.search(r'<p class="weight">\s*([\d.]+)', tr)
        jk = re.search(r'<p class="jockey"><a[^>]*>([^<]+)</a>', tr)
        tr_ = re.search(r'<p class="trainer"><a[^>]*>([^<]+)</a>', tr)
        rows.append(dict(horse=h.group(1).strip(), num=num.group(1), gate=w.group(1) if w else "",
                         sex=sa.group(1) if sa else "", age=sa.group(2) if sa else "",
                         weight=wt.group(1) if wt else "", jockey=jk.group(1).strip() if jk else "",
                         trainer=tr_.group(1).strip() if tr_ else ""))
    return rows


def entries(t):
    if t.get("dde"):
        rows = entries_dde(t)
        if len(rows) >= 5 or not t.get("tde"):
            return rows
    page = raceday.post("/JRADB/accessT.html", t["tde"])
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S):
        h = re.search(r'class="horse">(.*?)</td>\s*<td class="weight">([\d.]+)', tr, re.S)
        if not h:
            continue
        r = dict(horse=raceday.txt(h.group(1)), weight=h.group(2), sex="", age="", trainer="", jockey="", gate="", num="")
        link = re.search(r'href="([^"]+)"', h.group(1))
        if link:
            info = raceday.txt(curl(H + html.unescape(link.group(1))))
            sx = re.search(r"性別 (牡|牝|せん|セン) .*?馬齢 (\d+)歳 調教師名 (\S+(?: \S+)?)", info)
            if sx:
                r.update(sex=sx.group(1), age=sx.group(2), trainer=sx.group(3))
        rows.append(r)
    return rows


def same_kind(r, t):
    """学習に使うレースか。芝2000m以上の古馬G1は G1 だけ(有馬記念ページと同じ)、他は距離±400mの全重賞。"""
    if r["surface"] != t["surface"] or (r["is_2yo"] == "1") != t["two"]:
        return False
    if t["surface"] == "芝" and t["dist"] >= 2000 and not t["two"]:
        return r["grade"] == "1" and int(r["dist"]) >= 2000
    return abs(int(r["dist"]) - t["dist"]) <= 400


def load_train(t):
    by = {}
    with open("data/train_all.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not same_kind(r, t):
                continue
            if r["date"] >= t["day"].isoformat():
                continue
            by.setdefault(r["race_id"], []).append(r)
    hist = []
    for rs in by.values():
        w = next((i for i, q in enumerate(rs) if q["finish"] == "1"), None)
        if w is not None:
            hist.append((build_matrix(rs), w))
    return hist


def predict(t, by_horse, g1w):
    pages = raceday.find_race(t["ymd"], t["venue_code"], t["race_no"])
    has_odds = False
    if pages:
        runners = raceday.parse_tanpuku(raceday.post("/JRADB/accessO.html", pages["1"]))
        has_odds = len(runners) >= 2
    if not has_odds:
        runners = entries(t)
    if has_odds:
        for rank, i in enumerate(np.argsort([r["tan"] for r in runners]), 1):
            runners[i]["popularity"] = rank
    going = raceday.current_going(t["ymd"], VENUE.get(t["venue_code"], ""), t["surface"])
    for r in runners:
        r["sex_f"] = int(r.get("sex") == "牝")
        bf.runner_features(r, by_horse, g1w, t["day"], going)
    runners = [{k: ("" if v is None else str(v)) for k, v in r.items()} for r in runners]
    hist = load_train(t)
    model = ConditionalLogit(30.0, has_odds).fit(hist)
    X = build_matrix(runners)
    p = model.predict_proba(X)
    if has_odds:  # 当日は LightGBM との平均(keiba/ensemble.py)
        p = blend(p, X, fit_gbm(before=t["day"].isoformat()))
    if has_odds:
        tan = np.array([float(r["tan"]) for r in runners])
        po = (1 / tan) / (1 / tan).sum()
        p = np.exp(BLEND * np.log(p) + (1 - BLEND) * np.log(po))
        p /= p.sum()
        p = conditions.adjust(p, runners, t["day"].isoformat(), VENUE.get(t["venue_code"], ""), t["surface"], t["dist"], going)
    bp = bet_probs(p, [r.get("gate") for r in runners])
    picks = []
    for bet in BET_TYPES:
        if bet not in bp:
            picks.append(dict(bet=bet, label="枠順確定後に表示", prob=None))
            continue
        (c, v), = top_picks(bp[bet], 1)
        if bet == "枠連":
            label = "枠 " + " - ".join(map(str, c))
        else:
            label = (" → " if bet in ("馬単", "3連単") else " - ").join(runners[i]["horse"] for i in c)
        picks.append(dict(bet=bet, label=label, prob=float(v),
                          outcomes=payout_outcomes(bet, c, float(v), runners, bp, has_odds)))
    order = np.argsort(-p)
    scorecard.save_snapshot(t, scorecard.picks_from_probs(p, runners), has_odds)
    return dict(t=t, picks=picks, has_odds=has_odds, n=len(runners), n_train=len(hist), cond=raceday.condition_label(t["ymd"], VENUE.get(t["venue_code"], "")),
                table=[(runners[i]["horse"], float(p[i]), runners[i].get("gate", ""), runners[i].get("num", "")) for i in order])


WAKU = {"1": ("#fff", "#111"), "2": ("#111", "#fff"), "3": ("#e3262d", "#fff"), "4": ("#1f63c6", "#fff"),
        "5": ("#f5d417", "#111"), "6": ("#1d9a4a", "#fff"), "7": ("#f28c1b", "#111"), "8": ("#f39ac0", "#111")}
WD = "月火水木金土日"


def section(res):
    e = html.escape
    t = res["t"]
    cards = "".join(
        f'<article class="card{" lead" if i == 0 else ""}"><h3>{e(x["bet"])}</h3><p class="pick">{e(x["label"])}</p>'
        + (f'<p class="pr"><span class="big">{x["prob"] * 100:.1f}%</span> の確率で的中</p>' if x["prob"] is not None else "")
        + (f'<p class="pay" data-k="{t["ymd"]}-{i}"></p>' if x.get("outcomes") else "")
        + "</article>" for i, x in enumerate(res["picks"]))
    mx = max(p for _, p, _, _ in res["table"])
    rows = "".join(
        f'<tr><td>{k}</td><td>' + (f'<span class="waku" style="background:{WAKU[g][0]};color:{WAKU[g][1]}">{e(n)}</span>' if g in WAKU else "")
        + f'{e(h)}</td><td><div class="bar" style="width:{p / mx * 100:.1f}%"></div></td><td class="n">{p * 100:.1f}%</td></tr>'
        for k, (h, p, g, n) in enumerate(res["table"], 1))
    d = t["day"]
    odds = "オッズ反映済み" if res["has_odds"] else "オッズ未発売(成績だけで予想)"
    return f"""<section class="band"><div class="in">
<h2>{e(t["name"])}</h2>
<p class="meta">{d.month}月{d.day}日({WD[d.weekday()]}) {e(VENUE.get(t["venue_code"], ""))}{t["race_no"]}R {e(t["surface"])}{t["dist"]}m ・ {res["n"]}頭 ・ {odds}{" ・ " + e(res["cond"]) if res["cond"] else ""} ・ 学習 {res["n_train"]}レース</p>
<div class="grid">{cards}</div>
<details><summary>各馬の勝率</summary><div class="scroll"><table><tbody>{rows}</tbody></table></div></details>
</div></section>"""


def score_section():
    """答え合わせ(成績表)。券種ごとの本命1点を100円ずつ買った場合。"""
    e = html.escape
    races, summ = scorecard.grade_all()
    if not races:
        return ""
    bets = [b for b in BET_TYPES if summ[b]["n"]]
    tiles = "".join(
        f'<div class="tile"><h3>{e(b)}</h3><p class="big2">{summ[b]["ret"] / summ[b]["cost"] * 100:.0f}%</p>'
        f'<p class="pr">的中 {summ[b]["hit"]}/{summ[b]["n"]}</p></div>' for b in bets if summ[b]["cost"])
    head = "".join(f"<th>{e(b)}</th>" for b in bets)
    body = ""
    for r in reversed(races):
        d = date.fromisoformat(r["date"])
        cells = ""
        for b in bets:
            if b not in r["cells"]:
                cells += "<td>-</td>"
                continue
            label, hit, yen = r["cells"][b]
            mark = (f'<b class="ok">○ {yen:,}円</b>' if yen else '<b class="ok">○</b>') if hit else '<span class="ng">×</span>'
            cells += f'<td title="{e(label)}">{mark}</td>'
        src = "" if r["source"] == "live" else '<span class="ref">参考</span>'
        body += f'<tr><th scope="row">{d.month}/{d.day} {e(r["name"])}{src}</th>{cells}</tr>'
    n_live = sum(r["source"] == "live" for r in races)
    try:
        vr = json.load(open("data/value_report.json", encoding="utf-8"))
        tot = [v for k, v in vr["summary"].items() if k.startswith("合計|")]
        cost, ret = sum(v["cost"] for v in tot), sum(v["ret"] for v in tot)
        value = (f'期待値買い(当日ツールの勧める単勝・複勝)の検証: これまで {sum(v["n"] for v in tot)}点、回収率 {ret / cost:.0%}。'
                 if cost else "期待値買いの検証: 記録したオッズで勧める買い目が出たレースはまだありません(毎週火曜に集計)。")
    except FileNotFoundError:
        value = ""
    return f"""<section class="band"><div class="in">
<h2>答え合わせ</h2>
<p class="meta">券種ごとの本命1点を100円ずつ(応援馬券は200円)買っていたら、の成績です。数字は回収率(100%で収支トントン)。
「参考」は発走前に記録していなかったレースを、そのレースより前のデータと確定人気で後から計算したものです(実際のオッズとは少しずれます)。
{f"発走前に記録した予想: {n_live}レース。" if n_live else "発走前の記録は、今週の朝日杯FSから始まります。"}</p>
<div class="tiles">{tiles}</div>
<details><summary>レースごとの当たり外れ</summary><div class="scroll"><table class="score"><thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table></div></details>
<p class="meta" style="margin-top:12px">ふだんの実力の目安: 2010年以降の対象G1全体(195レース)で後から検証すると、単勝の本命は的中36%・回収率77%、複勝は68%・84%でした。1年分の成績は運の影響が大きく、今年の数字がそのまま続くとは考えないでください。{e(value)}</p>
</div></section>"""


def render(results, path="artifact_g1/index.html"):
    now = datetime.now(JST)
    body = "".join(section(r) for r in results) or '<section class="band"><div class="in"><p>今週と来週のG1は、まだ特別登録が出ていません。登録が出ると自動で表示されます。</p></div></section>'
    pay = {f'{r["t"]["ymd"]}-{i}': x["outcomes"] for r in results for i, x in enumerate(r["picks"]) if x.get("outcomes")}
    if results:
        body = f'<section class="band"><div class="in">{paycalc.HTML}</div></section>' + body
    page = TEMPLATE.replace("{{sections}}", body + score_section()).replace("{{calc_css}}", paycalc.CSS) \
        .replace("{{calc_js}}", paycalc.js(json.dumps(pay, ensure_ascii=False)) if results else "").replace("{{updated}}", now.strftime("%-m月%-d日 %H:%M"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


TEMPLATE = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>今週のG1 本命チェッカー</title>
<meta name="claude:search" content="JRAの今週のG1レースについて、単勝から3連単まで券種ごとに一番当たりやすい買い目と的中確率を出すページ。JRAの最新の成績とオッズで自動更新される。芝の緑と枠の色を使った競馬新聞風のカード表示。">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Dela+Gothic+One&family=Zen+Kaku+Gothic+New:wght@400;700&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0b1a12);--ink:light-dark(#10201a,#e9f2ec);--turf:#0f4a2e;--turf2:light-dark(#e7f2ea,#12291d);--line:light-dark(#d3e2d8,#24402f);--mute:light-dark(#4d6157,#a9bfb2);--acc:#e6352b;--gold:#c8a24a}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html,body{margin:0}
body{background:var(--bg);color:var(--ink);font:16px/1.6 "Zen Kaku Gothic New","Hiragino Sans","Yu Gothic",sans-serif;overflow-x:clip}
.band{padding-block:clamp(22px,3.5vw,44px);padding-left:max(5vw,16px);padding-right:max(5vw,16px)}
.band+.band{border-top:1px solid var(--line)}
.in{max-width:1240px;margin:0 auto}
header{background:var(--turf);color:#fff;position:relative;overflow:hidden;padding-bottom:64px}
header svg{position:absolute;left:0;right:0;bottom:0;width:100%;height:46px}
h1{font:400 clamp(32px,6vw,52px)/1.05 "Dela Gothic One","Zen Kaku Gothic New",sans-serif;margin:0 0 10px}
h2{font:400 clamp(26px,4vw,36px)/1.1 "Dela Gothic One","Zen Kaku Gothic New",sans-serif;margin:0 0 6px}
header p{margin:0;color:#d9ecdf;max-width:64ch}
header b{color:var(--gold)}
.meta{color:var(--mute);font-size:15px;margin:0 0 14px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,250px),1fr));gap:12px}
.card{border:1.5px solid var(--line);border-top:6px solid var(--turf);border-radius:10px;padding:12px 14px}
.card.lead{background:var(--turf);color:#fff;border-color:var(--turf)}
.card.lead .pr{color:#d9ecdf}.card.lead h3{color:var(--gold)}.card.lead .big{color:#fff}
.card h3{margin:0 0 4px;font-size:15px;color:var(--mute)}
.pick{margin:0;font-weight:700;font-size:clamp(17px,2.2vw,21px);line-height:1.35}
.pr{margin:6px 0 0;color:var(--mute);font-size:14px}
.big{font:400 24px/1 "Dela Gothic One",sans-serif;color:var(--acc)}
details{margin-top:14px}summary{cursor:pointer;font-weight:700;min-height:44px;display:flex;align-items:center}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%}
td{padding:6px;border-bottom:1px solid var(--line)}td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
td:nth-child(3){width:45%}.bar{height:10px;border-radius:5px;background:var(--turf);min-width:2px}
.waku{display:inline-grid;place-items:center;width:26px;height:26px;border-radius:5px;border:1.5px solid #222;font-weight:700;font-size:14px;margin-right:8px}
.warn{border-left:4px solid var(--acc);padding:10px 14px;background:var(--turf2);border-radius:0 8px 8px 0;margin:0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(96px,1fr));gap:8px}
.tile{border:1.5px solid var(--line);border-radius:10px;padding:10px 12px}.tile h3{margin:0;font-size:14px;color:var(--mute)}
.big2{margin:2px 0 0;font:400 26px/1.1 "Dela Gothic One",sans-serif;font-variant-numeric:tabular-nums}
table.score th,table.score td{width:auto;padding:6px 8px;border-bottom:1px solid var(--line);white-space:nowrap;font-size:14px;text-align:center}
table.score tbody th{text-align:left;font-weight:700;position:sticky;left:0;background:var(--bg)}
.ok{color:var(--turf);font-weight:700}:root[data-theme=dark] .ok{color:#7fd49e}@media (prefers-color-scheme:dark){.ok{color:#7fd49e}}
.ng{color:var(--mute)}.ref{font-size:12px;font-weight:400;color:var(--mute);border:1px solid var(--line);border-radius:4px;padding:0 4px;margin-left:6px}
{{calc_css}}
footer{background:var(--turf);color:#d9ecdf;font-size:14px}
</style>
</head>
<body>
<header class="band"><div class="in">
<h1>今週のG1 本命チェッカー</h1>
<p>券種ごとに、一番当たりやすい買い目とその確率です。JRAの最新の成績とオッズで自動更新しています。更新 <b>{{updated}}</b></p>
</div>
<svg viewBox="0 0 1200 46" preserveAspectRatio="none" aria-hidden="true"><path d="M0 30 Q600 6 1200 30 L1200 46 L0 46Z" fill="#0b3a24"/><path d="M0 30 Q600 6 1200 30" fill="none" stroke="#fff" stroke-width="3"/></svg>
</header>
{{sections}}
<section class="band"><div class="in">
<p class="warn"><b>当たりやすさは儲けやすさではありません。</b>人気馬ほど確率は高く、配当は低くなります。過去の検証では、どの券種もモデルの本命を買い続けた回収率は100%未満でした。2歳戦は過去の成績が少ないため、予想の精度は低めです。馬券は20歳から、なくなっても困らない金額で。</p>
</div></section>
<footer class="band"><div class="in">データ: JRA公式サイトの重賞結果・特別登録馬・オッズ。応援馬券は同じ馬の単勝と複勝(確率は複勝)。2・3着の確率は過去の結果で補正したHarville法。</div></footer>
{{calc_js}}
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true", help="成績の差分取得をしない")
    a = ap.parse_args()
    today = datetime.now(JST).date()
    if not a.no_fetch:
        print("成績の追加:", fetch_jyusyo.update(today.year) or "なし")
        try:
            fetch_all_races.update_recent()
        except Exception as ex:
            print("全レースの更新をスキップ:", ex)
        rows, by_horse, g1w = bf.load()
        bf.build_train(rows, by_horse, g1w, "data/train_all.csv", target=lambda r: True, include_2yo=True)
    else:
        _, by_horse, g1w = bf.load()
    targets = [t for t in find_g1() if t["day"] >= today]
    print("対象:", [(t["name"], t["ymd"]) for t in targets])
    results = [predict(t, by_horse, g1w) for t in sorted(targets, key=lambda t: t["day"])]
    render(results)
    races, _ = scorecard.grade_all()
    for m in notify.check(
            [(f'{r["t"]["day"].isoformat()}_{r["t"]["name"]}', r["t"]["name"], r["picks"][0]["label"], r["picks"][0]["prob"],
              r["has_odds"]) for r in results if r["picks"][0]["prob"] is not None],
            [(f'{g["date"]}_{g["name"]}', g["name"], g["cells"]["単勝"][1], g["cells"]["単勝"][2])
             for g in races if g["source"] == "live" and "単勝" in g["cells"]]):
        print(m)
    for r in results:
        print(r["t"]["name"], r["picks"][0]["label"], f'{r["picks"][0]["prob"]:.1%}', "オッズあり" if r["has_odds"] else "オッズなし")


if __name__ == "__main__":
    main()
