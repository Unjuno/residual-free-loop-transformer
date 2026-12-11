# 残差率を経路の尺度から分離する

[前の構造間移植](./RESIDUAL_RATE_PILOT_TRANSFER_JA.md)の同じ公開加算データ、3シード、4構造、入力分割、凍結モデル、読み出し条件を使う。変えたのは率をどちらの尺度に掛けるか。Tapeを使う元のTorch学習や未公開JRGOは対象外。

## 実験上の尺度固定

各層で枝を `B`、スキップを `S`、参照RMSを `mB,mS` とする。各構造についてネイティブ係数0.5で読み出し学習用24件だけを通し、その時の尺度を測った。候補率の選択や未使用評価では尺度を再計算しない。比較した混合は `mB·[(1−r) B/mB + r S/mS]+edge`。ここでは外側のゲインを元の `mB` に固定した。これはネイティブの `B+rS+edge` と同じモデルではない。

枝を4倍した対照では枝用の尺度も4倍にし、外側のゲインは固定する。このとき傾き以前に式で4が打ち消される。構造D・率0.5の特徴量比較で、3シードすべてで尺度調整版の最大絶対差は0、ネイティブ版では0.355〜0.684。これは宣言した正の枝ゲインへの実装確認で、非線形の変更、チャネルごとの任意変換、分布シフトへの不変性ではない。

## 評価

| 混合法 | 個別の率と移植率が一致 | 個別校正 同分布／分布外 MSE | 移植 同分布／分布外 MSE |
|---|---:|---:|---:|
| ネイティブ | 6/12 | .204380 / .218769 | .207954 / .221214 |
| RMSで尺度を揃える | 10/12 | .208089 / .223088 | .208291 / .226987 |

構造ごとに同じ未使用分割で12条件の平均。一致は**増えたが、移植MSEは改善しなかった**。特に2シードでは尺度調整版の4構造すべてが率0を選び、同じ境界値に集まったことも一致率に効く。選択の一致率だけを性能とみなさない。次は凍結特徴だけでなく、枝重みを動かす小規模な加算課題で、固定率に対し校正で率を選ぶ価値を再評価する。

[コード（SEEDだけ変えて3ジョブ）](../../experiments/l1_cpu_evaluation/residual_rate_pilot_scale_l1.py)。既存L1、3ジョブとも終了0、各約2億／6.5億 fuel。出力は各ジョブ後に保存し、別サイト・追加依存は使用しなかった。

```json
[
  {
    "job_id": "4f0371fb0abb4f60855827d19762d5bc",
    "attempt_id": "7f8dcb86d0ea45c0ae31cbe31059ab7b",
    "execution_manifest": {
      "schema": "l1.execution/v1",
      "runtime": "site-wasi-python",
      "runtime_build": "56dbb5ff8acfe7c9e526a461d56724b2680896101dc4107aa3e644316583c19b",
      "request_fingerprint": "624ba3605d5afeb9fb16b173d3cfc792d3f4cefaa5321d53ddef98f16f9a7921",
      "source_sha256": "ae30c9c0d8a5029732abc0f97adc170401f98abdca05087732d2940383128b2f",
      "source_bytes": 4282,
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
    "fuel_used": 199878244,
    "exit_code": 0,
    "stdout": {
      "gain4_native_max_abs": 0.6835401141708591,
      "gain4_normalized_max_abs": 0,
      "grid": [
        0,
        0.25,
        0.5,
        0.75,
        1
      ],
      "n_id_and_ood": 12,
      "seed": 6130,
      "topologies": {
        "A": {
          "correct_id_ood_r0_r1_local_transfer": [
            [
              3,
              5
            ],
            [
              2,
              3
            ],
            [
              3,
              5
            ],
            [
              3,
              5
            ]
          ],
          "local_r": 0,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.19995807,
              0.16732128
            ],
            [
              0.24428743,
              0.26733198
            ],
            [
              0.19995807,
              0.16732128
            ],
            [
              0.19995807,
              0.16732128
            ]
          ],
          "transfer_r": 0
        },
        "B": {
          "correct_id_ood_r0_r1_local_transfer": [
            [
              1,
              7
            ],
            [
              2,
              3
            ],
            [
              1,
              7
            ],
            [
              1,
              7
            ]
          ],
          "local_r": 0,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.20992089,
              0.166383
            ],
            [
              0.24428762,
              0.26732924
            ],
            [
              0.20992089,
              0.166383
            ],
            [
              0.20992089,
              0.166383
            ]
          ],
          "transfer_r": 0
        },
        "C": {
          "correct_id_ood_r0_r1_local_transfer": [
            [
              1,
              6
            ],
            [
              2,
              3
            ],
            [
              1,
              6
            ],
            [
              1,
              6
            ]
          ],
          "local_r": 0,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.21853823,
              0.22207405
            ],
            [
              0.24428759,
              0.2673296
            ],
            [
              0.21853823,
              0.22207405
            ],
            [
              0.21853823,
              0.22207405
            ]
          ],
          "transfer_r": 0
        },
        "D": {
          "correct_id_ood_r0_r1_local_transfer": [
            [
              2,
              5
            ],
            [
              2,
              3
            ],
            [
              2,
              5
            ],
            [
              2,
              5
            ]
          ],
          "local_r": 0,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.19993614,
              0.16851292
            ],
            [
              0.24428767,
              0.26732841
            ],
            [
              0.19993614,
              0.16851292
            ],
            [
              0.19993614,
              0.16851292
            ]
          ],
          "transfer_r": 0
        }
      }
    }
  },
  {
    "job_id": "df729471649a4454b0c25a4b6b52f15e",
    "attempt_id": "88c947d53ae84d09aa291cfec3bd0576",
    "execution_manifest": {
      "schema": "l1.execution/v1",
      "runtime": "site-wasi-python",
      "runtime_build": "56dbb5ff8acfe7c9e526a461d56724b2680896101dc4107aa3e644316583c19b",
      "request_fingerprint": "4c8afdcaf01a7680b9ab7f13a585b19aa4af8e36aab405a60e45857d041acc15",
      "source_sha256": "74cf1e74d70845c59f813dc7dbe45261db6fe580573886ed77963f91f7a733a9",
      "source_bytes": 4282,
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
    "fuel_used": 199834485,
    "exit_code": 0,
    "stdout": {
      "gain4_native_max_abs": 0.5079085939421012,
      "gain4_normalized_max_abs": 0,
      "grid": [
        0,
        0.25,
        0.5,
        0.75,
        1
      ],
      "n_id_and_ood": 12,
      "seed": 6131,
      "topologies": {
        "A": {
          "correct_id_ood_r0_r1_local_transfer": [
            [
              5,
              3
            ],
            [
              2,
              4
            ],
            [
              5,
              3
            ],
            [
              5,
              3
            ]
          ],
          "local_r": 0,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.18101517,
              0.19780575
            ],
            [
              0.19788739,
              0.21878621
            ],
            [
              0.18101517,
              0.19780575
            ],
            [
              0.18101517,
              0.19780575
            ]
          ],
          "transfer_r": 0
        },
        "B": {
          "correct_id_ood_r0_r1_local_transfer": [
            [
              4,
              2
            ],
            [
              2,
              4
            ],
            [
              4,
              2
            ],
            [
              4,
              2
            ]
          ],
          "local_r": 0,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.19615754,
              0.21410173
            ],
            [
              0.19788741,
              0.21878505
            ],
            [
              0.19615754,
              0.21410173
            ],
            [
              0.19615754,
              0.21410173
            ]
          ],
          "transfer_r": 0
        },
        "C": {
          "correct_id_ood_r0_r1_local_transfer": [
            [
              3,
              4
            ],
            [
              2,
              4
            ],
            [
              3,
              4
            ],
            [
              3,
              4
            ]
          ],
          "local_r": 0,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.19512942,
              0.20617034
            ],
            [
              0.19788741,
              0.21878485
            ],
            [
              0.19512942,
              0.20617034
            ],
            [
              0.19512942,
              0.20617034
            ]
          ],
          "transfer_r": 0
        },
        "D": {
          "correct_id_ood_r0_r1_local_transfer": [
            [
              3,
              2
            ],
            [
              2,
              4
            ],
            [
              3,
              2
            ],
            [
              3,
              2
            ]
          ],
          "local_r": 0,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.20685605,
              0.23733038
            ],
            [
              0.19788741,
              0.21878483
            ],
            [
              0.20685605,
              0.23733038
            ],
            [
              0.20685605,
              0.23733038
            ]
          ],
          "transfer_r": 0
        }
      }
    }
  },
  {
    "job_id": "775d6a7f9e504dadbae0d2fe5e776764",
    "attempt_id": "2a49f952404a4251b7a034a82e6c454c",
    "execution_manifest": {
      "schema": "l1.execution/v1",
      "runtime": "site-wasi-python",
      "runtime_build": "56dbb5ff8acfe7c9e526a461d56724b2680896101dc4107aa3e644316583c19b",
      "request_fingerprint": "97f4e471da79140ff51e5dff79f1fa249c53c56329d069916a18229e86dd05c1",
      "source_sha256": "46468980bb336a96df31cba6c562f0b96236eb60d109c047f1b2050f20d8bffd",
      "source_bytes": 4282,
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
    "fuel_used": 199976094,
    "exit_code": 0,
    "stdout": {
      "gain4_native_max_abs": 0.35497104991123074,
      "gain4_normalized_max_abs": 0,
      "grid": [
        0,
        0.25,
        0.5,
        0.75,
        1
      ],
      "n_id_and_ood": 12,
      "seed": 6132,
      "topologies": {
        "A": {
          "correct_id_ood_r0_r1_local_transfer": [
            [
              2,
              2
            ],
            [
              2,
              2
            ],
            [
              3,
              2
            ],
            [
              2,
              2
            ]
          ],
          "local_r": 0.75,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.23971499,
              0.31655375
            ],
            [
              0.22847373,
              0.32491255
            ],
            [
              0.22147777,
              0.25097823
            ],
            [
              0.22720699,
              0.26588169
            ]
          ],
          "transfer_r": 0.25
        },
        "B": {
          "correct_id_ood_r0_r1_local_transfer": [
            [
              3,
              2
            ],
            [
              2,
              2
            ],
            [
              3,
              2
            ],
            [
              3,
              2
            ]
          ],
          "local_r": 0.75,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.23376245,
              0.30544873
            ],
            [
              0.22847468,
              0.32486523
            ],
            [
              0.22195771,
              0.28870245
            ],
            [
              0.22195771,
              0.28870245
            ]
          ],
          "transfer_r": 0.75
        },
        "C": {
          "correct_id_ood_r0_r1_local_transfer": [
            [
              3,
              2
            ],
            [
              2,
              2
            ],
            [
              3,
              2
            ],
            [
              3,
              2
            ]
          ],
          "local_r": 0.75,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.22521501,
              0.30899707
            ],
            [
              0.22847472,
              0.3248629
            ],
            [
              0.22205855,
              0.29590155
            ],
            [
              0.22205855,
              0.29590155
            ]
          ],
          "transfer_r": 0.75
        },
        "D": {
          "correct_id_ood_r0_r1_local_transfer": [
            [
              2,
              2
            ],
            [
              2,
              2
            ],
            [
              2,
              1
            ],
            [
              3,
              2
            ]
          ],
          "local_r": 0.25,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.22283329,
              0.25868602
            ],
            [
              0.22847477,
              0.32486084
            ],
            [
              0.22406227,
              0.26176901
            ],
            [
              0.2207531,
              0.29365877
            ]
          ],
          "transfer_r": 0.75
        }
      }
    }
  }
]
```
