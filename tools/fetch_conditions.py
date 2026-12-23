"""当日の条件(天候・芝のクッション値・含水率)の過去データを集めて data/conditions/ に保存する。

- weather.csv : 重賞の結果ページ(data/cache)に書かれた天候
- turf.csv    : JRA「過去の含水率・クッション値」PDF(含水率2018年〜、クッション値2020年秋〜)
使い方: python tools/fetch_conditions.py [weather|turf]"""
from concurrent.futures import ThreadPoolExecutor
import csv
import datetime
import hashlib
import os
import re
import subprocess
import sys

ROOT = "https://www.jra.go.jp"
OUT = "data/conditions"
PDF_DIR = "data/cache/turf_pdf"
VENUE = dict(sapporo="札幌", hakodate="函館", fukushima="福島", niigata="新潟", tokyo="東京", nakayama="中山",
             chukyo="中京", kyoto="京都", hanshin="阪神", kokura="小倉")


def parse_weather(t):
    s = re.sub(r"[|\s]+", "|", re.sub(r"<[^>]+>", "|", t))
    m = re.search(r"天候[：:|]*(晴|曇|小雨|雨|小雪|雪)", s)
    return m.group(1) if m else ""


def _one(r):
    f = os.path.join("data/cache", hashlib.md5((ROOT + r["href"]).encode()).hexdigest() + ".html")
    if not os.path.exists(f):
        return None
    return [r["date"], r["race"], r["venue"], parse_weather(open(f, "rb").read().decode("cp932", errors="ignore"))]


def weather():
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0, os.path.dirname(__file__))
    import fetch_jyusyo as fj
    races = []
    for y in range(2002, datetime.date.today().year + 1):
        races += fj.parse_list(fj.get(f"{ROOT}/datafile/seiseki/replay/{y}/jyusyo.html"), y)
    with ProcessPoolExecutor(4) as ex:
        rows = [x for x in ex.map(_one, races, chunksize=50) if x]
    save("weather.csv", ["date", "race", "venue", "weather"], rows)


def parse_pdf(path, year, venue):
    """1行 = 月日 曜日 使用コース 時刻 クッション値 時刻 芝ゴール前 芝4角 ダゴール前 ダ4角(2020年以前はクッション値なし)"""
    t = subprocess.run(["pdftotext", "-layout", path, "-"], capture_output=True).stdout.decode("utf-8", "ignore")
    out = []
    for line in t.splitlines():
        m = re.search(r"(\d{1,2})月\s*(\d{1,2})日\s+\S曜日?\s*(.*)", line)
        if not m:
            continue
        rest = m.group(3)
        course = (re.match(r"\s*([A-D])\b", rest) or [None, ""])[1]
        nums = [float(x) for x in re.findall(r"(?<![\d:])\d{1,2}\.\d(?!\d)", rest)]
        cushion = nums.pop(0) if len(nums) == 5 else ""
        if len(nums) != 4:
            continue
        out.append([f"{year}-{int(m.group(1)):02d}-{int(m.group(2)):02d}", venue, course, cushion,
                    round((nums[0] + nums[1]) / 2, 2), round((nums[2] + nums[3]) / 2, 2)])
    return out or parse_pdf_old(t, venue)


def parse_pdf_old(text, venue):
    """2024年まで: 週ごとのブロック。開始日と曜日の見出しから日付を決める。"""
    out, cur, day0 = [], {}, None

    def flush():
        for d, v in cur.items():
            if len(v["t"]) == 2 and len(v["d"]) == 2:
                out.append([d.isoformat(), venue, "", v["c"], round(sum(v["t"]) / 2, 2), round(sum(v["d"]) / 2, 2)])
    dates, n_row = [], 0
    for line in text.splitlines():
        line = line.translate(str.maketrans("０１２３４５６７８９", "0123456789"))
        m = re.search(r"(20\d\d)年\s*(\d{1,2})月\s*(\d{1,2})日\s*(?:から|～|〜)", line)
        if m:
            flush()
            cur, day0, n_row = {}, datetime.date(*map(int, m.groups())), 0
            continue
        wd = re.findall(r"([月火水木金土日])曜日", line)
        if wd and day0:
            dates, d = [], day0
            for w in wd:
                while "月火水木金土日"[d.weekday()] != w:
                    d += datetime.timedelta(days=1)
                dates.append(d)
                cur.setdefault(d, dict(c="", t=[], d=[]))
                d += datetime.timedelta(days=1)
            continue
        nums = [float(x) for x in re.findall(r"(?<![\d.])\d{1,2}\.\d(?!\d)", line)]
        if not dates or len(nums) != len(dates):
            continue
        if "クッション" in line:
            for d, x in zip(dates, nums):
                cur[d]["c"] = x
        elif "ゴール前" in line or "コーナー" in line:
            for d, x in zip(dates, nums):
                cur[d]["t" if n_row < 2 else "d"].append(x)
            n_row += 1
    flush()
    return out


def turf(refresh=False):
    os.makedirs(PDF_DIR, exist_ok=True)
    jobs = []
    for y in range(2018, datetime.date.today().year + 1):
        r = subprocess.run(["curl", "-sS", "-m", "30", "-L", f"{ROOT}/keiba/baba/archive/{y}.html"], capture_output=True)
        for h in sorted(set(re.findall(r'href="([^"]*pdf)"', r.stdout.decode("cp932", "ignore")))):
            jobs.append((y, h))

    def one(job):
        y, h = job
        f = os.path.join(PDF_DIR, f"{y}_" + os.path.basename(h))
        if not os.path.exists(f) or (refresh and y == datetime.date.today().year):
            subprocess.run(["curl", "-sS", "-f", "-m", "40", "-o", f, ROOT + h])
        v = VENUE.get(re.match(r"[a-z]+", os.path.basename(h)).group(0), "")
        return parse_pdf(f, y, v) if os.path.exists(f) else []
    with ThreadPoolExecutor(4) as ex:
        rows = [r for rs in ex.map(one, jobs) for r in rs]
    print(len(jobs), "PDF")
    save("turf.csv", ["date", "venue", "course", "cushion", "moist_turf", "moist_dirt"], sorted(rows))


def save(name, cols, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        w.writerows(rows)
    print(name, len(rows), "行")


if __name__ == "__main__":
    what = sys.argv[1:] or ["weather", "turf"]
    for k in what:
        dict(weather=weather, turf=turf)[k]()
