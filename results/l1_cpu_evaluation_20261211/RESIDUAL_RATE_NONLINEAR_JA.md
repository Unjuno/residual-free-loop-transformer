# 残差率の次の検証：率を変えると微分も変わる

[第1検証の式と結果](./RESIDUAL_RATE_THEORY_JA.md)の「枝の微分が固定」の条件を、本人限定L1のCPUで外した。未公開JRGO、PyTorch、実データセット、元の学習は使っていない。

## 固定近似が誤る二層の反例

`x=0.35`、`h=x+r·tanh(5x)`、`y=h+tanh(2h)`、目標微分 `T=1.82` とする。目的は `(dy/dx−T)²`。微分は `(1+r·5sech²(5x))·(1+2sech²(2h))`。後段の微分を `r=0.5` で固定すると、`r≈0.74355` で誤差ゼロと予測する。しかし実際に順伝播すると目的値は **0.03142 → 0.05342（悪化）**。その方向に刻みを9段階に縮めても実測は改善しなかった。従って、棄却だけでは停滞し得る。

この場合、隠れ状態を通る項も微分した **実際の率に対する目的勾配** は +0.18559871（中心差分でも一致）。この勾配を使い逆方向に一歩進むと 0.02242。一般に次を分ける：安価な固定近似で候補を作る。実順伝播で採否を判断する。その方向で進めない場合は、影響を受ける後続層も含めた微分または有界な直接探索へ切り替える。この1例は手順の反証・修正であり、収束や学習成績の保証ではない。

## 18ケースでの比較

4層・幅6の非線形残差モデル（全結合、周期畳み込み、Q/K固定のトークン混合）、各6シード。各ケースは校正入力3件、別の入力2件。目標微分は率から逆算していない。固定近似の一括候補と、順伝播で再線形化・実測悪化なら更新を棄却する手順を比べた。

| 枝 | 初期校正 | 一括候補の予測 | 一括候補の実測 | 再線形化後の実測 | 未使用入力 初期→更新後 |
|---|---:|---:|---:|---:|---:|
| 全結合 | 12.64007 | 2.86316 | 2.92177 | 2.87805 | 13.46483 → 2.74855 |
| 周期畳み込み | 19.59631 | 2.89681 | 2.90835 | 2.89172 | 12.03257 → 2.97874 |
| トークン混合 | 9.44656 | 2.86407 | 2.90456 | 2.84998 | 6.73091 → 2.76414 |

目的値の平均、小さいほど良い。ランダム18ケースには悪化の反例は出なかった（0/18）。同じ初期比較では未使用入力も全18ケースで悪化なし。ただしモデルも目標も人工的で、学習時の一般化を測っていない。実測を見て採用した62ステップのうち縮小が必要だったのは1回。順伝播の解析微分を入力方向の中心差分で検算し、最大絶対差は3.27×10⁻¹¹。

[18ケースのコード](../../experiments/l1_cpu_evaluation/residual_rate_nonlinear_l1.py)・[二層のコード](../../experiments/l1_cpu_evaluation/residual_rate_counterexample_l1.py)。次は、人工的な目標微分の代わりに、独立した検証データ上のタスク損失で率を選び、固定の残差率・全層共通の調整可能な残差率・層別の残差率を同じデータと予算で比較する。ここでは実行していない。

```json
[
  {
    "job_id": "4bd930d23507433a872e094f1a01ef0b",
    "attempt_id": "d58d9cb9431d4cb4968fe744761072eb",
    "execution_manifest": {
      "schema": "l1.execution/v1",
      "runtime": "site-wasi-python",
      "runtime_build": "56dbb5ff8acfe7c9e526a461d56724b2680896101dc4107aa3e644316583c19b",
      "request_fingerprint": "94259994710050aaf97f62575c274e87d7d75d0a00b190a1533f1b8c8758fd67",
      "source_sha256": "43b5fe78906e881e343fc4c83b6f81566ab623c80d4798891288e262611e62c2",
      "source_bytes": 3679,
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
    "fuel_used": 269621203,
    "exit_code": 0,
    "stdout": {
      "columns": [
        "calibration_initial",
        "frozen_predicted",
        "nonlinear_raw",
        "nonlinear_relinearized",
        "holdout_initial",
        "holdout_relinearized"
      ],
      "families": {
        "cyclic_conv": {
          "accepted_steps": 19,
          "holdout_worsens": 0,
          "max_accepted_increase": 0,
          "max_fd_error": 2.7567725879862337e-11,
          "mean": [
            19.59630634,
            2.89680834,
            2.90835046,
            2.8917216,
            12.03256711,
            2.97874216
          ],
          "n": 6,
          "refreshed_calibration_improves": 6,
          "shortened_steps": 0,
          "surrogate_improves_but_actual_worsens": 0
        },
        "dense": {
          "accepted_steps": 18,
          "holdout_worsens": 0,
          "max_accepted_increase": 0,
          "max_fd_error": 1.828136253489987e-11,
          "mean": [
            12.64006633,
            2.86316349,
            2.92177389,
            2.87804769,
            13.46482575,
            2.74854885
          ],
          "n": 6,
          "refreshed_calibration_improves": 6,
          "shortened_steps": 0,
          "surrogate_improves_but_actual_worsens": 0
        },
        "fixed_qk_mixer": {
          "accepted_steps": 25,
          "holdout_worsens": 0,
          "max_accepted_increase": 0,
          "max_fd_error": 3.266298342907703e-11,
          "mean": [
            9.44655898,
            2.86407004,
            2.9045625,
            2.84998443,
            6.73091305,
            2.76414475
          ],
          "n": 6,
          "refreshed_calibration_improves": 6,
          "shortened_steps": 1,
          "surrogate_improves_but_actual_worsens": 0
        }
      }
    }
  },
  {
    "job_id": "68fc1c97795046c4a2da3630663ffb02",
    "attempt_id": "8c6ca1e77c8b485dab5f40cc428a6d65",
    "execution_manifest": {
      "schema": "l1.execution/v1",
      "runtime": "site-wasi-python",
      "runtime_build": "56dbb5ff8acfe7c9e526a461d56724b2680896101dc4107aa3e644316583c19b",
      "request_fingerprint": "88e0bf142792260066be5fefac15251925bb6a13c8b93e2c86d4c3f15ceb0564",
      "source_sha256": "d2aff3375f5c1ffceb85f0804a2382de859c88dd6c02472673a852190058180b",
      "source_bytes": 1070,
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
    "fuel_used": 41336819,
    "exit_code": 0,
    "stdout": {
      "actual_rate_loss_gradient": 0.18559871116187884,
      "baseline_actual_loss": 0.03141549801416493,
      "baseline_r": 0.5,
      "candidate_actual_loss": 0.05342197742436346,
      "candidate_predicted_loss": 0,
      "candidate_r": 0.7435481680593067,
      "loss_after_actual_gradient_step": 0.02242199056968809,
      "rate_gradient_finite_difference": 0.18559871124354532,
      "target": 1.82
    }
  }
]
```
