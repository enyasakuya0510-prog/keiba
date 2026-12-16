"""JRAの「過去のレース結果」から、重賞以外も含む全レースの結果を取って data/all_results/YYYY-MM.csv.gz に保存する。
1開催日の全レースが1ページに載っている(pw01ses...)ので、1日あたり2回のアクセスで済む。
生HTMLは大きい(1日400KB前後)のでキャッシュしない。月単位で保存し、保存済みの月は飛ばす(途中で止めても再開できる)。
その月が終わっていない(今月)ときは毎回取り直す。
使い方: python tools/fetch_all_races.py 2026 2019   (新しい年から古い年へ)"""
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fetch_jyusyo import SEX, parse_going, parse_result, txt  # noqa: E402
import raceday  # noqa: E402

OUT_DIR = "data/all_results"
COLS = ("date,race,grade,venue,surface,dist,horse,finish,field,popularity,age,sex,gate,weight,jockey,trainer,num,"
        "corner1,corner4,f3,going,hweight,hw_change").split(",")
VENUE = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
         "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}


def post(cname, tries=3):
    for k in range(tries):
        try:
            t = raceday.post("/JRADB/accessS.html", cname)
            if len(t) > 5000:
                return t
        except Exception:
            pass
        time.sleep(3 * (k + 1))
    return ""


def month_params():
    t = post("pw01skl00999999/B3")
    return dict(re.findall(r'objParam\["(\d{4})"\]="(\w\w)"', t))


def split_hw(x):
    m = re.match(r"\s*(\d{3})[^\d+\-±]*([+\-±]?\d+)?", x or "")
    return (m.group(1), (m.group(2) or "").replace("±", "")) if m else ("", "")


def parse_day(page, ymd, venue):
    rows = []
    parts = re.split(r'<div class="race_result_unit" id="race_result_\d+R">', page)[1:]
    for ch in parts:
        name = re.search(r'<span class="race_name">(.*?)</span>', ch, re.S)
        course = re.search(r'class="cell course">.*?([\d,]+)<span class="unit">メートル</span><span class="detail">（(.*?)）', ch, re.S)
        if not (name and course):
            continue
        detail = course.group(2)
        surface = "芝" if detail.startswith("芝") else "ダ" if detail.startswith("ダ") else "障"
        grade = re.search(r"(?:icon_)?g([123])\.(?:png|gif)|grade_icon g([123])", ch)
        res = parse_result(ch)
        going = parse_going(ch)
        for d in res:
            hw, hc = split_hw(d.get("h_weight", ""))
            rows.append([f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}", txt(name.group(1)),
                         int(grade.group(1) or grade.group(2)) if grade else 0, venue, surface,
                         int(course.group(1).replace(",", "")), d["horse"],
                         d["place"] if d["place"].isdigit() else "", len(res), d.get("pop", ""),
                         re.sub(r"\D", "", d["age"]), re.sub(r"\d", "", d["age"]), d.get("waku", ""),
                         re.sub(r"[^\d.]", "", d.get("weight", "")), re.sub(r"^[◇▲△☆★]\s*", "", d.get("jockey", "")),
                         d.get("trainer", ""), d.get("num", ""), d.get("c1", ""), d.get("c4", ""),
                         re.sub(r"[^\d.]", "", d.get("f3", "")), going, hw, hc])
    return rows


def read_all(path_glob=OUT_DIR + "/*.csv.gz"):
    """保存済みの全レース結果 -> dict の list"""
    import glob
    out = []
    for p in sorted(glob.glob(path_glob)):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            out.extend(csv.DictReader(f))
    return out


def main(y_from, y_to):
    from datetime import date
    op = month_params()
    os.makedirs(OUT_DIR, exist_ok=True)
    today = date.today()
    step = -1 if y_from >= y_to else 1
    for y in range(y_from, y_to + step, step):
        for mth in range(12, 0, -1):
            key = f"{y % 100:02d}{mth:02d}"
            path = os.path.join(OUT_DIR, f"{y}-{mth:02d}.csv.gz")
            current = (y, mth) == (today.year, today.month)
            if key not in op or (os.path.exists(path) and not current) or date(y, mth, 1) > today:
                continue
            # 今月は pw01skl00、過去の月は pw01skl10(JRAページのJSと同じ規則)
            mp = post(f"pw01skl{'00' if current else '10'}{y}{mth:02d}/{op[key]}")
            days = sorted(set(re.findall(r"'(pw01srl10(\d\d)\d{8}(\d{8})/\w\w)'", mp)))
            def one(day):
                c, vc, ymd = day
                ses = re.search(r"'(pw01ses" + c[7:-3] + r"/\w\w)'", post(c))
                return parse_day(post(ses.group(1)), ymd, VENUE.get(vc, vc)) if ses else []
            with ThreadPoolExecutor(3) as ex:  # 3並列(JRAに負荷をかけすぎない程度)
                rows = [r for rs in ex.map(one, [d for d in days if d[2].startswith(f"{y}{mth:02d}")]) for r in rs]
            if not days:
                print(f"{y}-{mth:02d}: 開催日の一覧が取れませんでした", flush=True)
                continue
            with gzip.open(path + ".tmp", "wt", encoding="utf-8", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(COLS)
                w.writerows(rows)
            os.replace(path + ".tmp", path)
            print(f"{y}-{mth:02d}: {len(days)}開催日 {len(rows)}行", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
