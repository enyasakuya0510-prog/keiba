"""JRA公式の「特別レース登録馬」から有馬記念の登録馬を取得し data/arima_2026_entries.csv を作る。
枠順・人気・オッズは出走確定後に出るため空欄(手で追記可)。登録馬=出走馬ではない(最大16頭に絞られる)。"""
import csv, html, re, subprocess, sys

H = "https://www.jra.go.jp"
COLS = "year,horse,finish,odds,age,sex,sex_f,gate,num,weight,recent3_avg_finish,g1_wins,g1_place_rate,last_g1_finish,long_win_rate,nakayama_top3_rate,ran_2500,jockey_g1_wins,trainer_g1_wins,popularity,jockey,trainer,verified".split(",")

def curl(url, data=None):
    cmd = ["curl", "-sS", "-m", "20", "--retry", "3", "--retry-all-errors", "--retry-delay", "2", "-L", url] + (["-X", "POST", "-d", data] if data else [])
    return subprocess.run(cmd, capture_output=True, check=True).stdout.decode("cp932", errors="ignore")

def txt(x):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip()

def main(year=2026):
    try:
        rows = from_syutsuba(year)  # 出馬表が出ていれば優先
        if rows:
            return rows
    except Exception as ex:
        print("出馬表の取得をスキップ:", repr(ex))
    lst = curl(f"{H}/JRADB/accessT.html", "cname=pw03trl00/29")
    m = re.search(r"doAction\('(/JRADB/accessT.html)',\s*'([^']+)'\)[^>]*>\s*有馬記念", lst)
    if not m:
        print("特別登録も見つかりません。既存の data/arima_2026_entries.csv を使います")
        return None
    page = curl(H + m.group(1), "cname=" + m.group(2))
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S):
        h = re.search(r'class="horse">(.*?)</td>\s*<td class="weight">([\d.]+)', tr, re.S)
        if not h:
            continue
        name, link = txt(h.group(1)), re.search(r'href="([^"]+)"', h.group(1))
        r = dict(year=year, horse=name, weight=h.group(2), verified="true")
        if link:
            info = txt(curl(H + html.unescape(link.group(1))))
            sx = re.search(r"性別 (牡|牝|せん|セン) .*?馬齢 (\d+)歳 調教師名 (\S+(?: \S+)?)", info)
            if sx:
                r.update(sex=sx.group(1), age=sx.group(2), sex_f=int(sx.group(1) == "牝"), trainer=sx.group(3))
        rows.append(r)
    if not rows:  # 取得の一時的な失敗で出走表を空にしない
        print("登録馬が0頭でした。既存の data/arima_2026_entries.csv を使います")
        return None
    with open("data/arima_2026_entries.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print(len(rows), "頭:", [r["horse"] for r in rows])
    return rows

def from_syutsuba(year):
    """出馬表(確定した出走馬・枠・馬番・騎手)から読む。出ていなければ None。"""
    sys.path.insert(0, ".")
    sys.path.insert(0, "tools")
    import update_g1
    t = next((t for t in update_g1.find_g1() if "有馬" in t["name"] and t["ymd"].startswith(str(year))), None)
    rows = update_g1.entries_dde(t) if t and t.get("dde") else []
    if len(rows) < 5:
        return None
    for r in rows:
        r.update(year=year, sex_f=int(r["sex"] == "牝"), verified="true")
    with open("data/arima_2026_entries.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS, lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print("出馬表から", len(rows), "頭:", [r["horse"] for r in rows])
    return rows


if __name__ == "__main__":
    main()
