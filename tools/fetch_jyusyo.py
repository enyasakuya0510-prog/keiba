"""JRA公式の重賞結果(全出走馬の着順)を取得して data/jyusyo_results.csv を作る。
使い方: python tools/fetch_jyusyo.py 2005 2026   (生HTMLは data/cache/ に保存し再実行時は再利用)"""
from concurrent.futures import ThreadPoolExecutor
import csv, hashlib, html, os, re, subprocess, sys, time

ROOT = "https://www.jra.go.jp"
CACHE = "data/cache"
VENUES = {"札幌","函館","福島","新潟","東京","中山","中京","京都","阪神","小倉"}
SEX = r"(?:牡|牝|せん|セン)\d+"

def txt(x):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip()

def get(url, delay=0.4):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, hashlib.md5(url.encode()).hexdigest() + ".html")
    if os.path.exists(f):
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
                         trainer=tds[13], pop=tds[14], waku=alt.group(1) if alt else "")
            elif len(tds) == 15 and tds[0].isdigit() and tds[5] in ("牡", "牝", "せん", "セン") and tds[6].isdigit():
                d = dict(place=tds[0], horse=tds[4], age=tds[5] + tds[6], weight=tds[7], jockey=tds[8],
                         trainer=tds[13], pop=tds[14], waku=tds[1])
        else:
            w = re.search(r"/waku/(\d)\.png", tr)
            d["waku"] = w.group(1) if w else ""
        if "horse" in d and re.fullmatch(SEX, d.get("age", "")):
            out.append(d)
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

if __name__ == "__main__":
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    with open("data/jyusyo_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("date,race,grade,venue,surface,dist,horse,finish,field,popularity,age,sex,gate,weight,jockey,trainer".split(","))
        for y in range(y0, y1 + 1):
            lst = parse_list(get(f"{ROOT}/datafile/seiseki/replay/{y}/jyusyo.html"), y)
            n = 0
            with ThreadPoolExecutor(4) as ex:  # 並列4で先読み(結果はキャッシュされる)
                list(ex.map(lambda r: get(ROOT + r["href"], 0.2), lst))
            for r in lst:
                rows = parse_result(get(ROOT + r["href"]))
                for d in rows:
                    w.writerow([r["date"], r["race"], r["grade"], r["venue"], r["surface"], r["dist"], d["horse"],
                                d["place"] if d["place"].isdigit() else "", len(rows), d.get("pop", ""),
                                re.sub(r"\D", "", d["age"]), re.sub(r"\d", "", d["age"]), d.get("waku", ""),
                                re.sub(r"[^\d.]", "", d.get("weight", "")), d.get("jockey", ""), d.get("trainer", "")])
                n += bool(rows)
            f.flush()
            print(y, "races", len(lst), "with results", n, flush=True)
