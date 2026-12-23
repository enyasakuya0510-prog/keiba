"""最新の重賞成績・登録馬・オッズを取り直し、「有馬記念 本命チェッカー」のページ(artifact/index.html)を作る。
使い方: python tools/update_artifact.py   (公開は別途 publish_files で artifact/index.html を送る)"""
import csv
import html
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import build_features as bf  # noqa: E402
import conditions  # noqa: E402
import fetch_all_races  # noqa: E402
import fetch_entries_2026  # noqa: E402
import fetch_jyusyo  # noqa: E402
import numpy as np  # noqa: E402
import paycalc  # noqa: E402
import raceday  # noqa: E402
from keiba.bets import BET_TYPES, payout_outcomes, bet_probs, top_picks  # noqa: E402
from keiba.features import build_matrix, read_races  # noqa: E402
from keiba.model import ConditionalLogit
from keiba.ensemble import blend, fit_gbm  # noqa: E402

RACE_DAY = date(2026, 12, 27)
JST = timezone(timedelta(hours=9))
BLEND = 0.3  # オッズがあるとき、モデルの重み(残りはオッズ)


PAIR_ODDS = {}  # {"馬連": {(a, b): オッズ}, "ワイド": {(a, b): 下限オッズ}}(馬番、a<b)


def runners_from_odds():
    pages = raceday.find_race(RACE_DAY.strftime("%Y%m%d"), "06", 11)
    if not pages:
        return None
    for bet, kind in (("馬連", "4"), ("ワイド", "5")):
        if kind in pages:
            try:
                PAIR_ODDS[bet] = raceday.parse_pairs(raceday.post("/JRADB/accessO.html", pages[kind]))
            except Exception as ex:  # オッズ表の形式が変わっても単勝・複勝の表示は続ける
                print(bet, "オッズの取得をスキップ:", ex)
    rows = raceday.parse_tanpuku(raceday.post("/JRADB/accessO.html", pages["1"]))
    if len(rows) < 2:
        return None
    _, by_horse, g1w = bf.load()
    order = np.argsort([r["tan"] for r in rows])
    for rank, i in enumerate(order, 1):
        rows[i]["popularity"] = rank
    going = raceday.current_going(RACE_DAY.strftime("%Y%m%d"), "中山")
    for r in rows:
        r["sex_f"] = int(r["sex"] == "牝")
        bf.runner_features(r, by_horse, g1w, RACE_DAY, going)
    return [{k: ("" if v is None else str(v)) for k, v in r.items()} for r in rows]


def runners_from_entries():
    with open("data/arima_2026_entries.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    added = fetch_jyusyo.update(RACE_DAY.year)
    print("成績の追加:", added or "なし")
    try:
        fetch_all_races.update_recent()
    except Exception as e:
        print("全レースの更新をスキップ:", e)
    try:
        fetch_entries_2026.main()
    except Exception as e:  # 登録ページが消えた後などは既存のCSVを使う
        print("登録馬の取得をスキップ:", e)
    rows, by_horse, g1w = bf.load()
    bf.build_train(rows, by_horse, g1w)
    bf.fill_entries(by_horse, g1w, going=raceday.current_going(RACE_DAY.strftime("%Y%m%d"), "中山"))
    latest = max(r["date"] for r in rows)

    runners = runners_from_odds()
    has_odds = runners is not None
    if not has_odds:
        runners = runners_from_entries()

    hist = [(build_matrix(rs), next((i for i, q in enumerate(rs) if q["finish"] == "1"), None))
            for rs in read_races("data/train_races.csv").values()]
    model = ConditionalLogit(30.0, has_odds).fit([h for h in hist if h[1] is not None])
    X = build_matrix(runners)
    p = model.predict_proba(X)
    if has_odds:  # 当日は LightGBM との平均(keiba/ensemble.py)
        p = blend(p, X, fit_gbm(before=RACE_DAY.isoformat()))
    if has_odds:
        tan = np.array([float(r["tan"]) for r in runners])
        po = (1 / tan) / (1 / tan).sum()
        p = np.exp(BLEND * np.log(p) + (1 - BLEND) * np.log(po))
        p /= p.sum()
        going = raceday.current_going(RACE_DAY.strftime("%Y%m%d"), "中山")
        p = conditions.adjust(p, runners, RACE_DAY.isoformat(), "中山", "芝", 2500, going)
    gates = [r.get("gate") for r in runners]
    bp = bet_probs(p, gates)

    picks = []
    for bet in BET_TYPES:
        if bet not in bp:
            picks.append(dict(bet=bet, label="枠順確定後に表示", prob=None, sub=""))
            continue
        (c, v), = top_picks(bp[bet], 1)
        if bet == "枠連":
            label = "枠 " + " - ".join(map(str, c))
        else:
            sep = " → " if bet in ("馬単", "3連単") else " - "
            label = sep.join(runners[i]["horse"] for i in c)
        sub = ""
        if has_odds and bet in ("単勝", "応援馬券"):
            sub = f"単勝 {runners[c[0]]['tan']}倍"
        if has_odds and bet in ("複勝", "応援馬券") and runners[c[0]].get("fuku"):
            sub = (sub + " / " if sub else "") + f"複勝 {runners[c[0]]['fuku']}倍〜"
        picks.append(dict(bet=bet, label=label, prob=float(v), sub=sub,
                          outcomes=payout_outcomes(bet, c, float(v), runners, bp, has_odds, PAIR_ODDS)))

    order = np.argsort(-p)
    table = [dict(name=runners[i]["horse"], p=float(p[i]), num=runners[i].get("num", ""),
                  gate=runners[i].get("gate", ""), tan=runners[i].get("tan", "") if has_odds else "") for i in order]
    now = datetime.now(JST)
    status = dict(updated=now.strftime("%-m月%-d日 %H:%M"), latest=f"{int(latest[5:7])}月{int(latest[8:10])}日",
                  odds="オッズ反映済み(" + now.strftime("%-m/%-d %H:%M") + "時点)" if has_odds else "オッズは未発売(12月25日 18:30の発売開始後に反映)",
                  n=len(runners), basis="成績+人気のモデル3割・オッズ7割+当日条件の補正" if has_odds else "成績だけのモデル")
    cond = raceday.condition_label(RACE_DAY.strftime("%Y%m%d"), "中山")
    if cond:
        status["odds"] += "・" + cond
    render(picks, table, status)
    print(json.dumps(dict(status=status, picks=picks[:3]), ensure_ascii=False))


WAKU = {"1": ("#fff", "#111"), "2": ("#111", "#fff"), "3": ("#e3262d", "#fff"), "4": ("#1f63c6", "#fff"),
        "5": ("#f5d417", "#111"), "6": ("#1d9a4a", "#fff"), "7": ("#f28c1b", "#111"), "8": ("#f39ac0", "#111")}


def history_section():
    """過去の有馬記念を、それぞれ前日までのデータだけで予測した結果(結果を見ない検証)。"""
    import blind_test
    e = html.escape
    preds = blind_test.predict_all(blind_test.load("data/train_races.csv"), blind_test.load("data/train_all.csv"), "arima", True)
    rows, n_hit, n_fav3, n_top3 = "", 0, 0, 0
    for _, rr, p, w in reversed(preds):
        o = np.argsort(-p)
        top = rr[o[0]]
        rank = int((p > p[w]).sum()) + 1
        fin = int(top["finish"]) if top["finish"] else None
        n_hit += rank == 1
        n_fav3 += bool(fin and fin <= 3)
        n_top3 += rank <= 3
        rows += (f'<tr><td>{rr[0]["year"]}</td><td>{e(top["horse"])} <span class="mute">{top["popularity"]}人気 {p[o[0]] * 100:.0f}%</span></td>'
                 f'<td class="n">{"<b class=ok>1着</b>" if fin == 1 else (f"{fin}着" if fin else "-")}</td>'
                 f'<td>{e(rr[w]["horse"])} <span class="mute">{rr[w]["popularity"]}人気</span></td><td class="n">{rank}位</td></tr>')
    n = len(preds)
    return f"""<section class="band"><div class="in">
<h2>過去の有馬記念を、結果を見ずに予測すると</h2>
<p class="note">{preds[0][1][0]["year"]}〜{preds[-1][1][0]["year"]}年の{n}回を、それぞれ前日までのデータだけで学習・予測しました(当日と同じ計算。当時のオッズの代わりに確定人気を使用)。
本命が勝ったのは <b>{n_hit}回</b>、本命が3着以内は <b>{n_fav3}回</b>、勝ち馬が予想3位以内は <b>{n_top3}回</b>。</p>
<div class="scroll"><table class="hist"><thead><tr><th>年</th><th>予想の本命</th><th>着順</th><th>勝ち馬</th><th>勝ち馬の予想</th></tr></thead><tbody>{rows}</tbody></table></div>
</div></section>"""


def render(picks, table, st, path="artifact/index.html"):
    e = html.escape
    cards = "".join(
        f'<article class="card{" lead" if i == 0 else ""}"><h3>{e(x["bet"])}</h3>'
        f'<p class="pick">{e(x["label"])}</p>'
        + (f'<p class="pr"><span class="big">{x["prob"] * 100:.1f}%</span> の確率で的中</p>' if x["prob"] is not None else "")
        + (f'<p class="sub">{e(x["sub"])}</p>' if x["sub"] else "")
        + (f'<p class="pay" data-k="{i}"></p>' if x.get("outcomes") else "")
        + "</article>" for i, x in enumerate(picks))
    pay = json.dumps([x.get("outcomes") for x in picks], ensure_ascii=False)
    mx = max(t["p"] for t in table)
    rows = "".join(
        f'<tr><td>{i}</td><td>'
        + (f'<span class="waku" style="background:{WAKU[t["gate"]][0]};color:{WAKU[t["gate"]][1]}">{e(t["num"])}</span>' if t["gate"] in WAKU else "")
        + f'{e(t["name"])}</td><td><div class="bar" style="width:{t["p"] / mx * 100:.1f}%"></div></td>'
        f'<td class="n">{t["p"] * 100:.1f}%</td></tr>' for i, t in enumerate(table, 1))
    page = TEMPLATE.replace("{{calc}}", paycalc.HTML).replace("{{calc_css}}", paycalc.CSS) \
        .replace("{{calc_js}}", paycalc.js(pay)).replace("{{cards}}", cards).replace("{{rows}}", rows).replace("{{history}}", history_section())
    for k, v in st.items():
        page = page.replace("{{" + k + "}}", e(str(v)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


TEMPLATE = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>有馬記念 本命チェッカー</title>
<meta name="claude:search" content="2026年有馬記念で、単勝から3連単まで券種ごとに一番当たりやすい買い目と、その的中確率を一覧にしたページ。JRAの最新の重賞成績とオッズで自動的に更新される。芝の緑と枠の色を使った競馬新聞風のカード表示。">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Dela+Gothic+One&family=Zen+Kaku+Gothic+New:wght@400;700&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0b1a12);--ink:light-dark(#10201a,#e9f2ec);--turf:#0f4a2e;--turf2:light-dark(#e7f2ea,#12291d);--line:light-dark(#d3e2d8,#24402f);--mute:light-dark(#4d6157,#a9bfb2);--acc:#e6352b;--gold:#c8a24a}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html,body{margin:0}
body{background:var(--bg);color:var(--ink);font:16px/1.6 "Zen Kaku Gothic New","Hiragino Sans","Yu Gothic",sans-serif;overflow-x:clip}
.band{padding-block:clamp(22px,3.5vw,48px);padding-left:max(5vw,16px);padding-right:max(5vw,16px)}
.in{max-width:1240px;margin:0 auto}
header{background:var(--turf);color:#fff;position:relative;overflow:hidden;padding-bottom:64px}
header svg{position:absolute;left:0;right:0;bottom:0;width:100%;height:46px}
h1{font:400 clamp(32px,6vw,52px)/1.05 "Dela Gothic One","Zen Kaku Gothic New",sans-serif;margin:0 0 10px}
h2{font:700 clamp(21px,3vw,28px)/1.2 "Zen Kaku Gothic New",sans-serif;margin:0 0 12px}
header p{margin:0;color:#d9ecdf;max-width:64ch}
.meta{display:flex;flex-wrap:wrap;gap:6px 18px;margin-top:14px;font-size:15px}
.meta b{color:var(--gold)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,260px),1fr));gap:14px}
.card{border:1.5px solid var(--line);border-top:6px solid var(--turf);border-radius:10px;padding:14px 16px;background:var(--bg)}
.card.lead{background:var(--turf);color:#fff;border-color:var(--turf)}
.card.lead .sub,.card.lead .pr{color:#d9ecdf}
.card h3{margin:0 0 4px;font-size:15px;color:var(--mute);font-weight:700}
.card.lead h3{color:var(--gold)}
.pick{margin:0;font-weight:700;font-size:clamp(18px,2.4vw,22px);line-height:1.35}
.pr{margin:6px 0 0;color:var(--mute);font-size:14px}
.big{font:400 26px/1 "Dela Gothic One",sans-serif;color:var(--acc)}
.card.lead .big{color:#fff}
.sub{margin:4px 0 0;font-size:14px;color:var(--mute)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%}
td,th{padding:7px 6px;border-bottom:1px solid var(--line);text-align:left}
th{font-size:13px;color:var(--mute)}
td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
td:nth-child(3){width:45%}
.bar{height:10px;border-radius:5px;background:var(--turf);min-width:2px}
.waku{display:inline-grid;place-items:center;width:26px;height:26px;border-radius:5px;border:1.5px solid #222;font-weight:700;font-size:14px;margin-right:8px}
.warn{border-left:4px solid var(--acc);padding:10px 14px;background:var(--turf2);border-radius:0 8px 8px 0;margin:0}
.note{font-size:14px;color:var(--mute)}
{{calc_css}}
footer{background:var(--turf);color:#d9ecdf;font-size:14px}
table.hist td,table.hist th{width:auto;white-space:nowrap}.mute{color:var(--mute);font-size:13px}
.ok{color:var(--turf)}@media (prefers-color-scheme:dark){.ok{color:#7fd49e}}
</style>
</head>
<body>
<header class="band"><div class="in">
<h1>有馬記念 本命チェッカー</h1>
<p>券種ごとに、一番当たりやすい買い目とその確率です。JRAの最新の成績とオッズで自動更新しています。</p>
<div class="meta"><span><b>12月27日(日)</b> 中山11R 芝2500m</span><span>更新 <b>{{updated}}</b></span><span>成績 {{latest}}の重賞まで</span><span>{{odds}}</span></div>
</div>
<svg viewBox="0 0 1200 46" preserveAspectRatio="none" aria-hidden="true"><path d="M0 30 Q600 6 1200 30 L1200 46 L0 46Z" fill="#0b3a24"/><path d="M0 30 Q600 6 1200 30" fill="none" stroke="#fff" stroke-width="3"/></svg>
</header>
<section class="band"><div class="in">
{{calc}}<div class="grid">{{cards}}</div>
<p class="note" style="margin-top:12px">確率の出し方: {{basis}}。2・3着はHarville法で計算。応援馬券は同じ馬の単勝と複勝で、確率は複勝が当たる確率。対象は{{n}}頭。</p>
</div></section>
<section class="band" style="background:var(--turf2)"><div class="in">
<h2>各馬の勝率</h2>
<div class="scroll"><table><thead><tr><th>順</th><th>馬名</th><th></th><th>勝率</th></tr></thead><tbody>{{rows}}</tbody></table></div>
</div></section>
{{history}}
<section class="band"><div class="in">
<p class="warn"><b>当たりやすさは儲けやすさではありません。</b>人気馬ほど確率は高く、配当は低くなります。過去の検証では、どの券種もモデルの本命を買い続けた回収率は100%未満でした。馬券は20歳から、なくなっても困らない金額で。</p>
</div></section>
<footer class="band"><div class="in">データ: JRA公式サイトの重賞結果・特別登録馬・オッズ。</div></footer>
{{calc_js}}</body>
</html>
"""

if __name__ == "__main__":
    main()
