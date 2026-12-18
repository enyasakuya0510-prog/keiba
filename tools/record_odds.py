"""JRAのオッズ画面に出ている開催日(直近の週末)の全レースのオッズを data/odds/YYYY-MM-DD.jsonl に保存する。
単勝・複勝は全レース、馬連・ワイドは重賞・リステッドのみ。発走後は最終オッズ。
すでに保存済みのレースは飛ばす。毎週火曜に実行する想定(前週末の最終オッズがまだ見られる)。
使い方: python tools/record_odds.py"""
import html
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from raceday import parse_pairs, parse_tanpuku, post, txt  # noqa: E402

VENUE = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
         "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}
JST = timezone(timedelta(hours=9))


def races_of_day(cname):
    page = post("/JRADB/accessO.html", cname)
    out = []
    for tr in re.findall(r'<tr>\s*<th class="race_num".*?</tr>', page, re.S):
        no = re.search(r'alt="(\d+)レース"', tr)
        c1 = re.search(r"'(pw151ou(\d\d|S\d)(\d\d)(\d{8})(\d\d)(\d{8})Z/\w\w)'", tr)
        if not (no and c1):
            continue
        name = re.search(r'class="race_name"[^>]*>(.*?)</', tr, re.S)
        grade = re.search(r'class="grade_icon".*?alt="([^"]+)"', tr, re.S)
        status = re.search(r'<td class="time">(.*?)</td>', tr, re.S)
        ymd = c1.group(6)
        out.append(dict(date=f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}", venue=VENUE.get(c1.group(3), c1.group(3)),
                        race_no=int(no.group(1)), name=txt(name.group(1)) if name else "",
                        grade=html.unescape(grade.group(1)) if grade else "", status=txt(status.group(1)) if status else "",
                        tanpuku=c1.group(1),
                        umaren=(re.search(r"'(pw154ou[S\d]\d+Z/\w\w)'", tr) or [None, None])[1],
                        wide=(re.search(r"'(pw155ou[S\d]\d+Z/\w\w)'", tr) or [None, None])[1]))
    return out


def main():
    top = post("/JRADB/accessO.html", "pw15oli00/6D")
    days = sorted(set(re.findall(r"'(pw15orl[01]0\d{18}/\w\w)'", top)))
    os.makedirs("data/odds", exist_ok=True)
    saved = 0
    for d in days:
        for r in races_of_day(d):
            path = f"data/odds/{r['date']}.jsonl"
            key = (r["venue"], r["race_no"])
            done = set()
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    done = {(j["venue"], j["race_no"]) for j in map(json.loads, f) if j.get("final")}
            if key in done:
                continue
            runners = parse_tanpuku(post("/JRADB/accessO.html", r["tanpuku"]))
            rec = dict(date=r["date"], venue=r["venue"], race_no=r["race_no"], name=r["name"], grade=r["grade"],
                       final=r["status"] == "発走済", fetched_at=datetime.now(JST).isoformat(timespec="minutes"),
                       runners=[dict(num=x["num"], gate=x["gate"], horse=x["horse"], tan=x["tan"], fuku_min=x["fuku"])
                                for x in runners])
            if r["grade"] and r["umaren"]:
                rec["umaren"] = {f"{a}-{b}": o for (a, b), o in parse_pairs(post("/JRADB/accessO.html", r["umaren"])).items()}
                rec["wide_min"] = {f"{a}-{b}": o for (a, b), o in parse_pairs(post("/JRADB/accessO.html", r["wide"])).items()}
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            saved += 1
    print(f"保存 {saved}レース")


if __name__ == "__main__":
    main()
