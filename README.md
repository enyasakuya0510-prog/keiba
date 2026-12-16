# 有馬記念 優勝馬予測 (keiba)

レース内softmaxの条件付きロジットで、出走馬ごとの勝率を出します。

## 使い方
    pip install numpy scipy pytest
    python predict.py data/arima_2026_entries.csv     # 勝率表 + report.html
    python -m keiba.backtest                           # leave-one-year-out評価(人気1位基準と比較)
    pytest

## データ
- `data/arima_2026_entries.csv` に今年の出走馬を1頭1行で記入(列は先頭行のヘッダ参照、`year`は同じ値、`finish`は空欄でよい)。
- `data/arima_history.csv`: JRA公式の結果ページから `python tools/fetch_jra_history.py 2000 2025` で生成(2006〜2025の20レース、取得済み)。オッズ列は無く人気順のみ。2005年以前は別形式のため未対応。
- 空欄の特徴量はレース内平均で補完されます。
- `tests/fixtures/synthetic_history.csv` は**架空**のテスト用データです。

## 注意
- 近走成績・G1実績・距離適性などの列は結果ページに無いため空欄(レース内平均で補完)です。現状のモデルは実質「人気順+年齢・性別・枠・斤量」で、これらの列を埋めると精度改善の余地があります。
- サンプルが少ないため、市場オッズ(人気)を大きく上回る精度は期待できません。的中は保証されません。
