"""スマホ通知の判定。前回の状態(data/state/notify.json)と比べて、知らせる価値のある変化だけを
「通知: ...」の行として返す。予約タスクはこの行があるときだけ通知を送る。

通知する変化: オッズが初めて反映された / 単勝の本命が入れ替わった / レース結果が出て答え合わせできた"""
import json
import os

STATE = "data/state/notify.json"


def _load():
    try:
        return json.load(open(STATE, encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save(s):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump(s, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def check(predictions, graded):
    """predictions: [(レースキー, 表示名, 単勝本命, 確率, オッズ反映済みか)]
    graded: [(レースキー, 表示名, 単勝の当否, 本命単勝の払戻 or None)] -> 通知文のリスト"""
    s = _load()
    msgs = []
    for key, name, top, prob, has_odds in predictions:
        old = s.get(key)
        if old is None:
            pass  # 初回は記録だけ(登録が出ただけで通知しない)
        elif has_odds and not old["has_odds"]:
            msgs.append(f"{name}: オッズ反映。単勝の本命は {top}({prob:.0%})")
        elif top != old["top"]:
            msgs.append(f"{name}: 本命が {old['top']} → {top}({prob:.0%})に変わりました")
        s[key] = dict(top=top, prob=prob, has_odds=has_odds)
    done = set(s.get("_graded", []))
    for key, name, hit, yen in graded:
        if key in done:
            continue
        if s.get("_graded") is not None:  # 初回は既存分を通知しない
            msgs.append(f"{name} 答え合わせ: 単勝の本命は" + (f"的中({yen}円)" if hit and yen else "的中" if hit else "外れ"))
        done.add(key)
    s["_graded"] = sorted(done)
    _save(s)
    return ["通知: " + m for m in msgs]
