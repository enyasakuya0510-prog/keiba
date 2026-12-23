"""当日条件の補正と、馬場の取得のテスト(ネットワーク不要)。"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import conditions as C  # noqa: E402
import raceday  # noqa: E402


def _race(day, order):
    return [dict(date=day, venue="中山", race="R", surface="芝", dist="2500", field=str(len(order)), horse=h, finish=str(i + 1),
                 popularity=str(i + 1), age="4", sex="牡", num=str(i + 1), jockey="J" + h, trainer="T", corner1=str(i + 1),
                 f3=str(35 + i), going="良", hweight="480", hw_change="0", weight="57") for i, h in enumerate(order)]


def test_future_is_not_used_and_adjust_normalizes():
    st = C.State({k: k / 19 for k in range(1, 19)})
    st.add(_race("2026-01-01", list("ABCDEFG")))
    x = _race("2026-02-01", list("GFEDCBA"))
    before = st.features(x, "2026-02-01", "中山", "芝", 2500, "良")
    st.add(x)  # 同じ日の自分のレースの結果は、馬の成績として使われない
    after = st.features(x, "2026-02-01", "中山", "芝", 2500, "良")
    i = C.NAMES.index("front")
    assert np.allclose(before[:, i], after[:, i])
    b = np.zeros(C.D + len(C.USE["芝"]))
    b[C.D] = -1.0  # 前に行く馬ほど加点
    s = C.score(x, "2026-02-01", "中山", "芝", 2500, "良", mdl=(st, {"芝": (b, np.zeros(C.D))}))
    assert abs(s.sum()) < 1e-9 and x[int(np.argmax(s))]["horse"] == "A"


def test_live_conditions_uses_json_not_static_html(monkeypatch):
    class Out:
        stdout = '<div id="rcA" title="中山"></div><div id="rcB" title="阪神"></div>'.encode("cp932")
    monkeypatch.setattr(raceday.subprocess, "run", lambda *a, **k: Out())
    info = [dict(sort="B", kaisai_ymd="20261227", weather="晴", ba_s="良", ba_d="良"),
            dict(sort="A", kaisai_ymd="20261227", weather="雨", ba_s="重", ba_d="不良")]
    monkeypatch.setattr(raceday, "post", lambda *a: json.dumps(dict(kaisai_info=info)))
    c = raceday.live_conditions("20261227", "中山")
    assert (c["weather"], c["turf"], c["dirt"]) == ("雨", "重", "不良")
