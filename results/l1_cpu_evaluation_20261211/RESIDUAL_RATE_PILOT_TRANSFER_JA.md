# 公開RFLTの加算データで残差率の構造間移植を確認

**検証対象は、同じ選び方が使えるかだけでなく、ある構造に使った残差率の数値を他に流用してよいか。** [固定版pilot](https://github.com/Unjuno/residual-free-loop-transformer/blob/f1c844d0b645c437286819af359c9e96b66caf98/experiments/residual_topology/residual_filter/prior/pilot.py)の `sample` の生成計算をそのまま使い、最後のTorch tensor変換だけをNumPy配列返却へ変更した。元のA〜Dのエッジ、エッジ利得0.5、8層の注意／MLP交互配置、17位置とマスクを維持。モデルは幅8・2ヘッド、凍結乱数重み・近似GELU・4クラスridge読み出しの**縮小NumPyモデル**。元の幅32・4ヘッド・Torch学習・Test評価・未公開JRGOは再現していない。

## 比較条件

3シード（6130–6132）、4構造。各シードでは全構造・率で生成データを共通にし、seedから決めた新しい分割（読み出し訓練24、校正12、同分布評価12、分布外評価12）を固定した。加算項数は同分布1–4、分布外5–7。各率で読み出しを同じridge手順で再フィット。率はスキップ係数 `F(x)+r x+edge` の0、.25、.5、.75、1。構造内校正はその構造の校正MSE最小、構造間移植は対象を除く3構造の校正MSE平均最小。評価データでは率を選ばない。

| 選択法 | 同分布 MSE | 分布外 MSE |
|---|---:|---:|
| 固定0 | .21075310 | .23078208 |
| 固定1 | .22492181 | .27909492 |
| 構造ごとの校正 | .20437951 | .21876878 |
| 他構造から移植 | .20795402 | .22121386 |

表は12構造×シード条件の平均。ridgeスコアは確率とはみなさず、one-hotに対するMSEで評価。移植した率と個別に選んだ率が一致したのは6/12。移植が個別より悪かったのは同分布5/12、分布外4/12（同じ率による同点を含む）。シード6132ではA/B/Cの個別率は1、移植率は.25。Dでは逆に個別.25、移植1。この有限試験は、**率の数値は構造をまたいで自動的には移せない**という判断を支持する。8層を学習していないため、固定0が固定1より平均で良かったことを通常の残差接続への一般論にしない。

## 理論の適用条件：率と枝の振幅を分ける

`S+rgB` でゲイン `g` も自由なら、`(r,g)→(tr,g/t)` は同じ関数を作る（許容範囲内の正の `t`）。ネイティブの `F(x)+rx` でも率の意味は `F` の尺度に依存する。よって異なる層や構造の数値を比較する際は、係数を適用する経路、前後の正規化、枝の尺度を明示する。次の比較では校正データで枝とスキップのRMS尺度を固定し、評価側では再推定しない方式を試す。尺度正規化はネイティブのモデルを変えるので、ネイティブ比較と区別する。

[コード（SEEDだけ6131、6132に置換して3ジョブ）](../../experiments/l1_cpu_evaluation/residual_rate_pilot_addition_l1.py)。1サイト・追加依存なし。3件とも終了0、燃料は各約1.72億／6.5億。各シードの結果は回収して保存してから次を投入した。並列能力の試験ではない。

```json
[
  {
    "job_id": "1fdcd58366454f58b4f7997094640b30",
    "attempt_id": "243c67bbd67445e19e17f350596d70db",
    "execution_manifest": {
      "schema": "l1.execution/v1",
      "runtime": "site-wasi-python",
      "runtime_build": "56dbb5ff8acfe7c9e526a461d56724b2680896101dc4107aa3e644316583c19b",
      "request_fingerprint": "78fb9fb66a1460f9a88e407530ad31a7679a8cf84fcb033b919293ae65355751",
      "source_sha256": "08b6eafcafaad337974000164d83c82484b98fc8571527da66493c7c48bbfc4d",
      "source_bytes": 3406,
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
    "fuel_used": 171766651,
    "exit_code": 0,
    "stdout": {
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
              4,
              3
            ],
            [
              4,
              5
            ],
            [
              3,
              5
            ]
          ],
          "local_r": 0.5,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.19995807,
              0.16732128
            ],
            [
              0.2498843,
              0.34524272
            ],
            [
              0.17909526,
              0.21598155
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
              4,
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
              0.26259426,
              0.34647561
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
              4,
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
              0.26855669,
              0.35808158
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
              3,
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
              0.25840262,
              0.3309004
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
    "job_id": "721da5444a954ca580271a2107118ac6",
    "attempt_id": "dc9b87288e784378befdac4e2706ea3d",
    "execution_manifest": {
      "schema": "l1.execution/v1",
      "runtime": "site-wasi-python",
      "runtime_build": "56dbb5ff8acfe7c9e526a461d56724b2680896101dc4107aa3e644316583c19b",
      "request_fingerprint": "832833f05e741247eb8c467da5bba95eadb08a49858ea8b9f626257cfca16cb5",
      "source_sha256": "bee21ee511c2a9acc54b566d7ed127b36572e2de9852f226ec6f9af7e39755a5",
      "source_bytes": 3406,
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
    "fuel_used": 171637465,
    "exit_code": 0,
    "stdout": {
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
              4,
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
              0.19220823,
              0.23372529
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
              3,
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
              0.19750713,
              0.2372044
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
              3,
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
              0.20286155,
              0.24304179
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
              3,
              4
            ],
            [
              3,
              4
            ],
            [
              3,
              2
            ]
          ],
          "local_r": 0.25,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.20685605,
              0.23733038
            ],
            [
              0.19994199,
              0.24411086
            ],
            [
              0.20197939,
              0.23193831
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
    "job_id": "8c5bf46438184948b203601b6235109e",
    "attempt_id": "45ecf918a2614d93b2d4cf94c4c99650",
    "execution_manifest": {
      "schema": "l1.execution/v1",
      "runtime": "site-wasi-python",
      "runtime_build": "56dbb5ff8acfe7c9e526a461d56724b2680896101dc4107aa3e644316583c19b",
      "request_fingerprint": "b3f8253ab2fef7f6908810cd90e5a9c4601857f46165ec320c4152f3ec8fdd14",
      "source_sha256": "a2aff54cc4509e49f9d962625d4bfa1d70fd3f186c697d4714d07d05f383e810",
      "source_bytes": 3406,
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
    "fuel_used": 171844582,
    "exit_code": 0,
    "stdout": {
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
              4,
              3
            ],
            [
              4,
              3
            ],
            [
              2,
              2
            ]
          ],
          "local_r": 1,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.23971499,
              0.31655375
            ],
            [
              0.21681467,
              0.23577035
            ],
            [
              0.21681467,
              0.23577035
            ],
            [
              0.22878069,
              0.28000678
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
              4,
              3
            ],
            [
              4,
              3
            ],
            [
              3,
              2
            ]
          ],
          "local_r": 1,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.23376245,
              0.30544873
            ],
            [
              0.21703362,
              0.24799261
            ],
            [
              0.21703362,
              0.24799261
            ],
            [
              0.22372963,
              0.27244378
            ]
          ],
          "transfer_r": 0.25
        },
        "C": {
          "correct_id_ood_r0_r1_local_transfer": [
            [
              3,
              2
            ],
            [
              3,
              4
            ],
            [
              3,
              4
            ],
            [
              3,
              2
            ]
          ],
          "local_r": 1,
          "mse_id_ood_r0_r1_local_transfer": [
            [
              0.22521501,
              0.30899707
            ],
            [
              0.2161649,
              0.26332769
            ],
            [
              0.2161649,
              0.26332769
            ],
            [
              0.21833464,
              0.25915058
            ]
          ],
          "transfer_r": 0.25
        },
        "D": {
          "correct_id_ood_r0_r1_local_transfer": [
            [
              2,
              2
            ],
            [
              4,
              2
            ],
            [
              3,
              2
            ],
            [
              4,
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
              0.21709175,
              0.26326574
            ],
            [
              0.2207689,
              0.25516706
            ],
            [
              0.21709175,
              0.26326574
            ]
          ],
          "transfer_r": 1
        }
      }
    }
  }
]
```
