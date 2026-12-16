"""JRA公式の有馬記念結果ページから data/arima_history.csv を生成する。
使い方: python tools/fetch_jra_history.py 2000 2025"""
import csv, re, subprocess, sys, html

BASE = "https://www.jra.go.jp/datafile/seiseki/g1/arima/result/arima{y}.html"
COLS = "year,horse,finish,odds,age,sex,sex_f,gate,weight,recent3_avg_finish,g1_wins,g1_place_rate,last_g1_finish,long_win_rate,nakayama_top3_rate,ran_2500,jockey_g1_wins,trainer_g1_wins,popularity,jockey,trainer,verified".split(",")

def txt(x):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip()

def parse(y):
    b = subprocess.run(["curl", "-sS", "-m", "30", "-L", BASE.format(y=y)], capture_output=True, check=True).stdout
    t = b.decode("cp932", errors="ignore")
    out = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", t, re.S | re.I):
        d = {k: txt(v) for k, v in re.findall(r'<td class="(\w+)"[^>]*>(.*?)</td>', tr, re.S | re.I)}
        waku = re.search(r'/waku/(\d)\.png', tr)
        if "place" not in d:  # 旧形式(〜2017年頃): 位置ベース
            tds = [txt(v) for v in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S | re.I)]
            if len(tds) == 15 and re.fullmatch(r"(?:牡|牝|せん|セン)\d+", tds[4]):
                alt = re.search(r'alt="(\d)"', tr)
                d = dict(place=tds[0], horse=tds[3], age=tds[4], weight=tds[5], jockey=tds[7],
                         trainer=tds[13], pop=tds[14])
                waku = alt
        if "horse" not in d or not re.fullmatch(r"(?:牡|牝|せん|セン)\d+", d.get("age", "")):
            continue
        if not d["pop"].isdigit():
            continue  # 出走取消・除外など(人気なし)
        # 競走中止などで着順が数字でない行は除外済み
        age = d["age"]
        out.append(dict(year=y, horse=d["horse"], finish=d["place"] if d["place"].isdigit() else "", odds=d.get("odds", "").replace(",", ""),
                        age=re.sub(r"\D", "", age), sex=re.sub(r"\d", "", age), sex_f=1 if age.startswith("牝") else 0,
                        gate=waku.group(1) if waku else "", weight=d["weight"], popularity=d["pop"],
                        jockey=d["jockey"], trainer=d["trainer"], verified="true"))
    return out

if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    with open("data/arima_history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS, lineterminator="\n"); w.writeheader()
        for y in range(a, b + 1):
            rows = parse(y); print(y, len(rows), rows[0]["horse"] if rows else "-")
            w.writerows(rows)
