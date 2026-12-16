"""JRA公式の重賞結果(全出走馬の着順)を取得して data/jyusyo_results.csv を作る。
使い方: python tools/fetch_jyusyo.py 2005 2026   (生HTMLは data/cache/ に保存し再実行時は再利用)
        python tools/fetch_jyusyo.py --update 2026  (その年の新しいレースだけ追記)"""
from concurrent.futures import ThreadPoolExecutor
import csv, hashlib, html, os, re, subprocess, sys, time

ROOT = "https://www.jra.go.jp"
CACHE = "data/cache"
VENUES = {"札幌","函館","福島","新潟","東京","中山","中京","京都","阪神","小倉"}
SEX = r"(?:牡|牝|せん|セン)\d+"

def txt(x):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip()

def get(url, delay=0.4, cache=True):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, hashlib.md5(url.encode()).hexdigest() + ".html")
    if cache and os.path.exists(f):
        return open(f, "rb").read().decode("cp932", errors="ignore")
    for _ in range(3):
        r = subprocess.run(["curl", "-sS", "-m", "40", "-L", url], capture_output=True)
        if r.returncode == 0 and len(r.stdout) > 2000:
            open(f, "wb").write(r.stdout)
            time.sleep(delay)
            return r.stdout.decode("cp932", errors="ignore")
        time.sleep(2)
    return ""

def parse_result(t):
    """結果ページ -> [dict(place, horse, age, pop)]。新旧形式対応。"""
    out = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", t, re.S | re.I):
        d = {k: txt(v) for k, v in re.findall(r'<td class="(\w+)"[^>]*>(.*?)</td>', tr, re.S | re.I)}
        if "place" not in d:
            tds = [txt(v) for v in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S | re.I)]
            alt = re.search(r'alt="(\d)"', tr)
            if len(tds) == 15 and re.fullmatch(SEX, tds[4]):
                d = dict(place=tds[0], horse=tds[3], age=tds[4], weight=tds[5], jockey=tds[7],
                         trainer=tds[13], pop=tds[14], waku=alt.group(1) if alt else "", num=tds[2], f3=tds[10], time=tds[8],
                         h_weight=f"{tds[11]} ({tds[12]})")
            elif len(tds) == 15 and tds[0].isdigit() and tds[5] in ("牡", "牝", "せん", "セン") and tds[6].isdigit():
                d = dict(place=tds[0], horse=tds[4], age=tds[5] + tds[6], weight=tds[7], jockey=tds[8],
                         trainer=tds[13], pop=tds[14], waku=tds[1], num=tds[2], time=tds[9],
                         h_weight=f"{tds[11]} ({tds[12]})")
        else:
            w = re.search(r"/waku/(\d)\.png", tr)
            d["waku"] = w.group(1) if w else ""
            cs = re.findall(r'<li title="\d+コーナー通過順位">(\d+)</li>', tr)
            d["c1"], d["c4"] = (cs[0], cs[-1]) if cs else ("", "")
            d["f3"] = d.get("f_time", "")
        if "horse" in d and re.fullmatch(SEX, d.get("age", "")):
            out.append(d)
    return out

def parse_going(t):
    """馬場状態(良/稍重/重/不良)。新形式は「芝||良」、旧形式は「芝：良」。"""
    s = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "|", t))
    m = re.search(r"(?:芝|ダート|ダ)[|：: ]{0,12}(良|稍重|重|不良)", s)
    return m.group(1) if m else ""

def split_hw(x):
    m = re.match(r"\s*(\d{3})[^\d+\-±]*([+\-±]?\d+)?", x or "")
    if not m:
        return "", ""
    ch = (m.group(2) or "").replace("±", "")
    return m.group(1), ch

BET_TYPES = {"win": "単勝", "place": "複勝", "wakuren": "枠連", "wide": "ワイド", "umaren": "馬連",
             "umatan": "馬単", "trio": "3連複", "tierce": "3連単"}

def parse_refund(t):
    """払戻金(新形式のみ) -> [(券種, 組番, 円)]。旧形式のページには無い。"""
    i, j = t.find("refund_area"), t.find("/[.refund_area]")
    if i < 0:
        return []
    out = []
    for cls, body in re.findall(r'<li class="(\w+)">(.*?)</li>', t[i:j], re.S):
        for num, yen in re.findall(r'<div class="num">(.*?)</div>\s*<div class="yen">([\d,]+)', body, re.S):
            if cls in BET_TYPES:
                out.append((BET_TYPES[cls], txt(num), int(yen.replace(",", ""))))
    if not out:  # G1特設ページ形式: aria-label="単勝、1番、270円、1番人気"
        alias = {"うまれん": "馬連", "うまたん": "馬単"}
        for bet, combo, yen in re.findall(r'aria-label="([^、"]+)、([^、"]+)、([\d,]+)円', t[i:]):
            bet = alias.get(bet, bet)
            if bet in BET_TYPES.values():
                out.append((bet, "-".join(re.findall(r"\d+", combo)), int(yen.replace(",", ""))))
    return out

def parse_list(t, year):
    """重賞一覧 -> [dict(date, race, grade, venue, surface, dist, href)]。"""
    races = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", t, re.S | re.I):
        g = re.search(r"(?:jpn|jg|g)([123])(?:_pict)?\.gif|grade_icon (?:jpn|jg|g)([123])", tr, re.I)
        h = re.search(r'href="([^"]*?(?:replay/\d{4}/\d+|/\d\d)\.html|[^"]*?result/[^"]+\.html|\d+\.html)"', tr, re.I)
        m = re.search(r"(\d{1,2})(?:月|/)(\d{1,2})", tr)
        if not (g and h and m):
            continue
        tds = [txt(v) for v in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S | re.I)]
        c = re.search(r"(芝|ダ)[^\d]{0,3}([\d,]+)", " ".join(tds))
        race = next((txt(v) for v in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S | re.I)
                     if re.search(r"(?:jpn|jg|g)[123](?:_pict)?\.gif|grade_icon", v, re.I)), "")
        href = h.group(1)
        if not href.startswith("/"):
            href = f"/datafile/seiseki/replay/{year}/" + href
        races.append(dict(date=f"{year}-{int(m.group(1)):02d}-{int(m.group(2)):02d}",
                          race=re.sub(r"^G\S+\s*", "", race), grade=int(g.group(1) or g.group(2)),
                          venue=next((x for x in tds if x in VENUES), ""),
                          surface=c.group(1) if c else "", dist=int(c.group(2).replace(",", "")) if c else 0,
                          href=href))
    return races

def to_sec(t):
    """'1:58.1' -> 118.1"""
    m = re.match(r"\s*(?:(\d+):)?(\d+)\.(\d)", t or "")
    return f"{int(m.group(1) or 0) * 60 + int(m.group(2)) + int(m.group(3)) / 10:.1f}" if m else ""


def result_row(r, d, n, going=""):
    hw, hc = split_hw(d.get("h_weight", ""))
    return [r["date"], r["race"], r["grade"], r["venue"], r["surface"], r["dist"], d["horse"],
            d["place"] if d["place"].isdigit() else "", n, d.get("pop", ""),
            re.sub(r"\D", "", d["age"]), re.sub(r"\d", "", d["age"]), d.get("waku", ""),
            re.sub(r"[^\d.]", "", d.get("weight", "")), d.get("jockey", ""), d.get("trainer", ""), d.get("num", ""),
            d.get("c1", ""), d.get("c4", ""), re.sub(r"[^\d.]", "", d.get("f3", "")), going, hw, hc, to_sec(d.get("time", ""))]


def update(y):
    """その年の重賞一覧を取り直し、CSVにまだ無いレースだけ追記する。-> 追加したレース名のリスト"""
    have = set()
    with open("data/jyusyo_results.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            have.add((r["date"], r["race"]))
    lst = parse_list(get(f"{ROOT}/datafile/seiseki/replay/{y}/jyusyo.html", cache=False), y)
    added = []
    with open("data/jyusyo_results.csv", "a", newline="", encoding="utf-8") as f, \
         open("data/payouts.csv", "a", newline="", encoding="utf-8") as pf:
        w, pw = csv.writer(f, lineterminator="\n"), csv.writer(pf, lineterminator="\n")
        for r in lst:
            if (r["date"], r["race"]) in have:
                continue
            page = get(ROOT + r["href"], cache=False)
            rows = parse_result(page)
            if not rows:
                continue  # まだ結果が出ていない
            for bet, combo, yen in parse_refund(page):
                pw.writerow([f'{r["date"]}_{r["race"]}', bet, combo, yen])
            for d in rows:
                w.writerow(result_row(r, d, len(rows), parse_going(page)))
            added.append(f'{r["date"]} {r["race"]}')
    return added


if __name__ == "__main__":
    if sys.argv[1] == "--update":
        print("追加:", update(int(sys.argv[2])) or "なし")
        sys.exit()
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    pf = open("data/payouts.csv", "w", newline="", encoding="utf-8")
    pw = csv.writer(pf, lineterminator="\n")
    pw.writerow(["race_id", "bet", "combo", "yen"])
    with open("data/jyusyo_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("date,race,grade,venue,surface,dist,horse,finish,field,popularity,age,sex,gate,weight,jockey,trainer,num,corner1,corner4,f3,going,hweight,hw_change,time".split(","))
        for y in range(y0, y1 + 1):
            lst = parse_list(get(f"{ROOT}/datafile/seiseki/replay/{y}/jyusyo.html"), y)
            n = 0
            with ThreadPoolExecutor(4) as ex:  # 並列4で先読み(結果はキャッシュされる)
                list(ex.map(lambda r: get(ROOT + r["href"], 0.2), lst))
            for r in lst:
                page = get(ROOT + r["href"])
                if y >= 2021 and not parse_refund(page):
                    page = get(ROOT + r["href"], cache=False)  # 払戻掲載前にキャッシュした古いページを取り直す
                rows = parse_result(page)
                for bet, combo, yen in parse_refund(page):
                    pw.writerow([f'{r["date"]}_{r["race"]}', bet, combo, yen])
                for d in rows:
                    w.writerow(result_row(r, d, len(rows), parse_going(page)))
                n += bool(rows)
            f.flush()
            print(y, "races", len(lst), "with results", n, flush=True)
