# 有馬記念 優勝馬予測 (keiba)

レース内softmaxの条件付きロジットで、出走馬ごとの勝率を出します。データはすべてJRA公式サイトから取得します。

## 使い方
    pip install numpy scipy pytest
    # 1. データ取得(初回のみ。重賞結果は data/cache/ にキャッシュ)
    python tools/fetch_jra_history.py 2000 2025   # 有馬記念 過去結果 -> data/arima_history.csv
    python tools/fetch_jyusyo.py 2005 2026         # 全重賞の着順 -> data/jyusyo_results.csv
    python tools/fetch_entries_2026.py             # 今年の特別登録馬 -> data/arima_2026_entries.csv
    python tools/build_features.py                 # 近走・G1実績などを両CSVに埋める
    # 2. 予測
    python predict.py data/arima_2026_entries.csv --no-market   # 人気確定前
    python predict.py data/arima_2026_entries.csv               # 人気を popularity 列に記入した後
    # 3. 評価
    python -m keiba.backtest
    pytest

## 特徴量
- 近走・実績(重賞の出走から計算): 直近1年の重賞3走の平均着順、G1勝利数、G1の3着内率、前走G1着順、2200m以上の勝率、中山の3着内率、2400m以上の経験
- 基本: 年齢、性別(牝)、枠、斤量
- 市場: 人気順(`--no-market` で除外)

## バックテスト(2006〜2025、1年ずつ外して学習)
| モデル | 的中 | 平均対数尤度 |
|---|---|---|
| 人気あり (l2=30) | 10/20 | -1.68 |
| 人気なし (l2=10) | 7/20 | -1.92 |
| 1番人気をそのまま | 10/20 | -1.82 |

人気ありは確率の当て方(対数尤度)で1番人気基準より良いものの、的中数は同じです。人気なしは人気情報を使わずに35%を当てています。

## 限界
- 近走は**重賞のみ**(条件戦・オープン特別・海外は含まない)。2005年以前の実績も含まない。
- 騎手・調教師の成績列は未実装(空欄)。
- 特別登録馬は出走馬ではありません(最大16頭に絞られます)。枠順確定後に `gate`、人気確定後に `popularity` を記入すると精度が上がります。
- 20レースしかないため結果のブレは大きく、的中は保証されません。
