# 共通の残差率を選ぶとき：平均ではなく最大誤差を抑える

[固定線形化の座標解](./RESIDUAL_RATE_THEORY_JA.md)を、複数の構造・入力条件にまたがる問題へ拡張する。全条件に同じ残差率ベクトル `r` を使う必要がある場合、各条件の固定線形化損失 `L_j(r)` を、あらかじめ定めた固定率0.5の損失で割る。分母が正となる条件だけをここでは扱う。目的を平均（`mean_j L_j(r)/L_j(r_base)`）または最悪（`max_j L_j(r)/L_j(r_base)`）とする。

**一座標だけ動かしたとき、各条件は凸二次式。** 最大値でできる上包絡も凸で、二つの式が交わらない区間の内部では、最大を与える二次式が変わらない。よって閉区間での最小値は、端点、各二次式の区間内の頂点、または異なる二次式の交点で得られる（同一式は重複として扱い、平坦区間なら対応する端を選べる）。これらを全評価して座標更新すれば、他を固定したまま最悪目的は増えない。平均のときは係数を平均した二次式だけでよい。

主張は**固定した校正条件上での一座標の最適性**まで。他の座標と同時に動かす場合は積が非凸になり得る。非線形再評価や未見構造にこの保証は移らない。条件ごとの目的が比較可能になるように正規化するが、その基準値を変えれば最適な選択も変わる。

## L1の実験

全結合・周期畳み込み・注意値混合の固定線形化モデルを各4独立シードで生成。毎回2種類だけ校正に使い、残りの種類は最後まで最適化に使わない。校正の最悪値、および未使用構造の値（どちらも率0.5の基準からの比）を比較。

| 方法 | 校正2種類の最悪値 | 未使用構造の損失 |
|---|---:|---:|
| 平均を最適化 | .454898673 | .344837213 |
| 最悪値を最適化 | .450999310 | .344338522 |

12条件平均。最悪を目的にすると校正最悪値は12/12で平均法より低下。未使用では6/12で低下しただけで、平均差も約.00050。したがって、**既知条件への最悪値対策はできるが、未知構造への移植が良くなるとは、この試験では言えない**。各座標を独立の257点格子と照合し、格子最小より高い例はゼロ、最大の丸め増加1.12×10⁻¹⁶。

[L1コード](../../experiments/l1_cpu_evaluation/residual_rate_minimax_l1.py)。既存L1、終了0、219,593,898／650,000,000 fuel。元のTorch学習、未公開JRGO、長時間・並列性能は対象外。

```json
{
  "job_id": "5c8c7fa4d31149f88ddc3aa742cc5b46",
  "attempt_id": "59961a3127bd4adca0e5be24de3dce63",
  "execution_manifest": {
    "schema": "l1.execution/v1",
    "runtime": "site-wasi-python",
    "runtime_build": "56dbb5ff8acfe7c9e526a461d56724b2680896101dc4107aa3e644316583c19b",
    "request_fingerprint": "41fef15a5c580dae72039624866dcde2024c17913c6e42ca86beb8ebf11d3a0b",
    "source_sha256": "ff688b5963ebf4f0e3af73014956d34a4f22da587aa7e8b13ca86b210c6abe44",
    "source_bytes": 4173,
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
  "fuel_used": 219593898,
  "exit_code": 0,
  "stdout": {
    "baseline_normalized_to": 1,
    "cal_minimax_beats_mean": 12,
    "cases": 12,
    "columns": [
      "cal_worst_mean_objective",
      "cal_worst_minimax",
      "heldout_mean_objective",
      "heldout_minimax"
    ],
    "coordinate_grid_max_excess": 0,
    "coordinate_max_increase": 1.1102230246251565e-16,
    "heldout_minimax_beats_mean": 6,
    "means": [
      0.454898673,
      0.45099931,
      0.344837213,
      0.344338522
    ]
  }
}
```
