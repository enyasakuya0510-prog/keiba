# 有馬記念 優勝馬予測 (keiba)

レース内softmaxの条件付きロジットで、出走馬ごとの勝率を出します。

## 使い方
    pip install numpy scipy pytest
    python predict.py data/arima_2026_entries.csv     # 勝率表 + report.html
    python -m keiba.backtest                           # leave-one-year-out評価(人気1位基準と比較)
    pytest

## データ
- `data/arima_2026_entries.csv` に今年の出走馬を1頭1行で記入(列は先頭行のヘッダ参照、`year`は同じ値、`finish`は空欄でよい)。
- `data/arima_history.csv` に過去の有馬記念の全出走馬を記入(`finish`=着順)。5レース以上で学習が有効になり、未満なら手置きの事前重みで予測します。
- 空欄の特徴量はレース内平均で補完されます。
- `tests/fixtures/synthetic_history.csv` は**架空**のテスト用データです。

## 注意
- 過去の実データは同梱していません(外部サイトに接続できず、記憶だけで全出走馬の特徴量を正確に再現できないため)。
- サンプルが少ないため、市場オッズ(人気)を大きく上回る精度は期待できません。的中は保証されません。
