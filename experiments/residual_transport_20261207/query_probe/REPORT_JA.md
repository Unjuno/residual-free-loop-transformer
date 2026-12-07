# Memory: query 開始点を変える事後診断

**観測結果。** 保存済み discovery checkpoint では、通常の残差を外した native は、同じ memory に対して query の開始点を全 16 通りに変えても、各 world で一つのラベルしか予測しなかった。通常の残差を持つ control は全 16 通りを正しく区別した。

これは新しい学習実験ではない。新規乱数 seed 2026121410 の 16 個の memory worlds を生成し、各 world の memory tokens と hop=1 を固定して開始点だけを全列挙した、事後の記述的な機構診断である。discovery の 3 seeds について native と residual の計 6 checkpoints を調べた。選択された改善候補はなく、confirmatory Test の生成・読み込み・評価は行っていない。

## 測定条件

- AMD EPYC 9V74、CPU FP32、PyTorch 2.10.0+cpu、CPU SDPA、1 worker・1 thread。クロックは固定・測定していない。
- probe batch は 16。同じ world に対する全 query starts を一つの batch にした。
- 幅 32、17 tokens、4 heads、8 sublayers。対象 checkpoint は各 1,800 training updates 済み。
- 16 worlds × 16 starts = 256 query examples。同じ 256 例を全 6 checkpoints で使用した。異なる network seed による反復を、独立した world の追加とは数えない。
- optimizer updates 0、backward calls 0。各 query を capture 用と通常の forward 照合用に二度評価したため、forward example passes は計 3,072。

## Query 表現と予測

正規化分散は、各 world 内で開始点を変えたときの query feature の平均分散を、その world の平均二乗 feature 値で割った無次元量である。world 間の差はこの分散に含めない。分散計算は保存した FP32 活性を FP64 に変換して行った。表示値は各 seed の 16 worlds における中央値を、3 seeds の範囲として示す。

| 指標 | native: 通常の残差なし | residual: 通常の残差あり |
|---|---:|---:|
| 各 seed の正解数 | 16 / 256 | 256 / 256 |
| 各 seed の正解率 | 6.25% | 100% |
| 各 world の予測ラベル種類数 | 常に 1 | 常に 16 |
| embedding 後の query 正規化分散 | 0.203–0.300 | 0.367–0.482 |
| sublayer 1: attention 後 | 0.00659–0.01224 | 0.876–0.932 |
| sublayer 3: attention 後 | 4.62e−6–5.17e−6 | 0.941–0.977 |
| sublayer 5: attention 後 | 7.74e−10–9.08e−10 | 0.980–0.987 |
| sublayer 7: attention 後 | 1.55e−14–2.84e−14 | 0.975–0.989 |
| sublayer 8: 最終 query 表現 | 5.40e−15–6.73e−15 | 0.9945–0.9977 |
| logits の正規化分散 | 6.55e−14–1.97e−13 | 0.9986–0.9989 |

Memory の successor は 16 symbols の置換なので、全開始点に対する正解には 16 labels が一つずつ現れる。同じラベルだけを予測する場合、各 world の 16 問のうち正解できるのは厳密に一問だけである。今回の native の 6.25% は、この query に反応しない予測と整合する。

## 解釈できること、できないこと

**事実。** 調べた trained native checkpoints では、開始点に依存する query 表現の差が深さとともに小さくなり、最終的な予測は world 内で開始点を区別しない。通常の残差の checkpoints は同じ診断で区別できる。

**推論。** native での大きな縮小は attention sublayers で繰り返し現れるため、次に調べる対象は query を使った attention の識別性と、その情報を維持する学習信号である。これは optimizer reset を更に増やす場合と異なる機構仮説になる。

**未立証。** この観測は、構造的に情報保持が不可能であること、失われた情報が訓練で回復不能であること、forward collapse が学習失敗の唯一の原因であることを示さない。非常に小さい非零分散を厳密な零や、相互情報量ゼロと呼ぶこともできない。query ID を保持する補助損失が改善しても、保存された value を正しく参照できるとは限らず、Memory 本来の正解率が必要になる。

候補選択と confirmatory PASS には本診断を使用していない。この診断を根拠に開始する次の実験は、新しい仮説と新しい protocol に属する。

## ERROR CHECK

- 16 worlds の各 memory は固定、開始点だけが変わることを確認した。
- 正解は memory の key/value token 対から全開始点について再計算し、直接検索した値と一致した。
- 96 回の capture forward と 96 回の通常 forward の logits はすべて bitwise equal。
- 全 checkpoint の SHA256 と loaded parameter digest を確認し、診断前後のパラメータは一致した。
- optimizer、backward、parameter gradient の生成はすべて零。
- `manifest.json`、`input_lock.json`、各 `rows/*.json`、`raw/*.npz`、`summary.json`、`completion.json` に入力・全 query 活性・logits・予測・hash・実行数を保存した。

**次に考える問い。** query ID を補助損失で復号できるようにしても Memory 正解率が上がらなければ、次は query と保存 value の対応のどこを測るべきか。
