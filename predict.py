"""使い方: python predict.py data/arima_2026_entries.csv [--history data/arima_history.csv] [--html report.html]"""
import argparse
import html
import os

import numpy as np

from keiba.features import FEATURES, build_dataset, read_races
from keiba.model import ConditionalLogit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("entries")
    ap.add_argument("--history", default="data/arima_history.csv")
    ap.add_argument("--html", default="report.html")
    ap.add_argument("--l2", type=float, default=None, help="正則化の強さ(既定: 人気ありは30、なしは10)")
    ap.add_argument("--no-market", action="store_true", help="人気・オッズ特徴量を使わない(出走表確定前向け)")
    a = ap.parse_args()

    l2 = a.l2 if a.l2 is not None else (10.0 if a.no_market else 30.0)
    model = ConditionalLogit(l2, not a.no_market)
    hist = []
    if os.path.exists(a.history):
        hist = [(X, w) for _, _, X, w in build_dataset(read_races(a.history)) if w is not None]
        if len(hist) >= 5:
            model.fit(hist)
    src = f"学習済み({len(hist)}レース)" if model.fitted else "手置きの事前重み(履歴データ不足のため学習なし)"

    (year, rows, X, _), = build_dataset(read_races(a.entries))[-1:]
    p = model.predict_proba(X)
    contrib = X[:, model.idx] * model.w  # 馬×特徴量の寄与
    order = np.argsort(-p)

    print(f"{year} 有馬記念 勝率予測  [{src}]")
    for r, i in enumerate(order, 1):
        top = model.names[int(np.argmax(contrib[i]))]
        print(f"{r:>2}. {rows[i]['horse']:<14} {p[i]*100:5.1f}%  主因: {top}")

    cells = "".join(
        f"<tr><td>{r}</td><td>{html.escape(rows[i]['horse'])}</td>"
        f"<td><div style='background:#2a6;height:14px;width:{p[i]*400:.0f}px'></div></td>"
        f"<td>{p[i]*100:.1f}%</td><td>{html.escape(model.names[int(np.argmax(contrib[i]))])}</td></tr>"
        for r, i in enumerate(order, 1))
    with open(a.html, "w", encoding="utf-8") as f:
        f.write(f"<!DOCTYPE html><meta charset=utf-8><title>{year} 有馬記念予測</title>"
                f"<h1>{year} 有馬記念 勝率予測</h1><p>モデル: {html.escape(src)}</p>"
                f"<table cellpadding=6><tr><th>順位</th><th>馬名</th><th></th><th>勝率</th><th>主因</th></tr>{cells}</table>"
                "<p>※ 予測は的中を保証しません。</p>")
    print(f"-> {a.html}")


if __name__ == "__main__":
    main()
