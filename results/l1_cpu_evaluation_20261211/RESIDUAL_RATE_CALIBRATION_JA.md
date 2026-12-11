# 残差率の選び方：校正予算と層間の縮小

[前回の学習比較](./RESIDUAL_RATE_TRAINING_JA.md)では層別調整の優位性が構造によって変わった。そこで、異なる4シード（5801–5804）を先に固定し、校正4件／16件で、層別率を共通率の方向へ軽く縮める効果を比較した。未公開JRGOと元のTorch学習は未使用。

## 選択則

候補率ベクトルを `r`、層数を `d`、層間の平均を `μ` とする。校正MSEに `λ/d × Σ(r_i−μ)²` を加える。λ=0なら自由な層別、λを大きくすると各層の率が離れにくくなる。加算型残差の係数を `[0,1]` に投影し、8回の候補更新を実施。共通率は校正MSEを用いて0〜1の9点から選ぶ。固定0.5も置く。各方式の重み更新80回（初めの40回は全方式で同一）を一致させ、重みの学習32件、校正4件または16件、最後の採点24件を分離。校正4件は16件の部分集合。率を選ぶ際の演算量は同じとは仮定しない。

この罰則は平均の方向を拘束せず、層どうしの差だけを縮める。たとえば局所二次近似の校正損失が `||r−r_free||²` なら、制約が発動しないときの解は `mean(r_free)·1 + (r_free−mean(r_free)·1)/(1+λ/d)`。この式は単位曲率の説明例で、実際の非線形損失や最適なλの普遍保証ではない。

## 結果

| 構造 | 校正件数 | 固定0.5 | 選んだ共通率 | 自由な層別率 | 縮小した層別率 |
|---|---:|---:|---:|---:|---:|
| 全結合 | 4 | .01973563 | .02021482 | .01944352 | .01947482 |
| 全結合 | 16 | .01973563 | .02021482 | .01932559 | .01936035 |
| 周期畳み込み | 4 | .23000624 | .23052780 | .22962161 | .22959792 |
| 周期畳み込み | 16 | .23000624 | .22857832 | .22933118 | .22927973 |
| トークン混合 | 4 | .18169930 | .17931785 | .17867807 | .17804933 |
| トークン混合 | 16 | .18169930 | .18197551 | .17722425 | .17764610 |

表は未使用24件でのMSEの4シード平均。層別率の縮小は **6条件すべてで層間の標準偏差の平均を減らした**。自由な層別率より低いMSEだったのは校正4件・16件ともに9/12ケースだが、平均MSEで有利だったのは各表行のうち3/6。両校正サイズは同じシードのため24件を独立試行とは数えない。共通率を校正で選んでも固定を上回るとは限らず、層間を縮めても大きめの個別の悪化を必ず防ぐわけではない。構造・校正サイズごとに、ばらつきと誤差を別々に判断する。

[実行コード](../../experiments/l1_cpu_evaluation/residual_rate_calibration_budget_l1.py)。既存L1、追加依存なし。終了0、燃料256,740,581／650,000,000。記録上の実行0.969秒は単発であり容量の比較ではない。

```json
{
  "job_id": "2b05af8a2f5f466d86a542fd0b8e75ca",
  "attempt_id": "b07cb1af47e24b8c893d2535c8902555",
  "execution_manifest": {
    "schema": "l1.execution/v1",
    "runtime": "site-wasi-python",
    "runtime_build": "56dbb5ff8acfe7c9e526a461d56724b2680896101dc4107aa3e644316583c19b",
    "request_fingerprint": "023f979e85fa55d6dbd50f011980aa40edad81574bd66bdbf6fbe0a6a6aafbfa",
    "source_sha256": "f9000b5e71099e5505347c1a7d58d2f9f02078bf696f0d2388104b831662afb5",
    "source_bytes": 3481,
    "file_versions": [],
    "python_version": "3.15.2",
    "abi": "wasi_snapshot_preview1",
    "limits": {
      "fuel": 650000000,
      "guest_linear_memory_bytes": 100663296,
      "stdout_bytes": 4000,
      "stderr_bytes": 2000
    }
  },
  "fuel_used": 256740581,
  "exit_code": 0,
  "stdout": {
    "families": {
      "cyclic_conv": {
        "4": {
          "holdout_mean": [
            0.23000624,
            0.2305278,
            0.22962161,
            0.22959792
          ],
          "n": 4,
          "rates_sd_mean": [
            0,
            0,
            0.114761,
            0.091781
          ],
          "shrink_beats_free": 2,
          "shrink_beats_tuned_shared": 1,
          "vs_fixed_wins": [
            2,
            2,
            2
          ]
        },
        "16": {
          "holdout_mean": [
            0.23000624,
            0.22857832,
            0.22933118,
            0.22927973
          ],
          "n": 4,
          "rates_sd_mean": [
            0,
            0,
            0.06212,
            0.049983
          ],
          "shrink_beats_free": 3,
          "shrink_beats_tuned_shared": 1,
          "vs_fixed_wins": [
            2,
            2,
            2
          ]
        }
      },
      "dense": {
        "4": {
          "holdout_mean": [
            0.01973563,
            0.02021482,
            0.01944352,
            0.01947482
          ],
          "n": 4,
          "rates_sd_mean": [
            0,
            0,
            0.087802,
            0.071881
          ],
          "shrink_beats_free": 3,
          "shrink_beats_tuned_shared": 4,
          "vs_fixed_wins": [
            1,
            3,
            3
          ]
        },
        "16": {
          "holdout_mean": [
            0.01973563,
            0.02021482,
            0.01932559,
            0.01936035
          ],
          "n": 4,
          "rates_sd_mean": [
            0,
            0,
            0.039143,
            0.032356
          ],
          "shrink_beats_free": 3,
          "shrink_beats_tuned_shared": 4,
          "vs_fixed_wins": [
            1,
            3,
            3
          ]
        }
      },
      "fixed_qk_mixer": {
        "4": {
          "holdout_mean": [
            0.1816993,
            0.17931785,
            0.17867807,
            0.17804933
          ],
          "n": 4,
          "rates_sd_mean": [
            0,
            0,
            0.199419,
            0.181653
          ],
          "shrink_beats_free": 4,
          "shrink_beats_tuned_shared": 1,
          "vs_fixed_wins": [
            2,
            2,
            2
          ]
        },
        "16": {
          "holdout_mean": [
            0.1816993,
            0.18197551,
            0.17722425,
            0.1776461
          ],
          "n": 4,
          "rates_sd_mean": [
            0,
            0,
            0.093053,
            0.075205
          ],
          "shrink_beats_free": 3,
          "shrink_beats_tuned_shared": 3,
          "vs_fixed_wins": [
            1,
            3,
            3
          ]
        }
      }
    },
    "modes": [
      "fixed",
      "tuned_shared",
      "free_layerwise",
      "shrunk_layerwise"
    ],
    "shrink": 0.1
  }
}
```
