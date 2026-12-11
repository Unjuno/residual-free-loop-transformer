# L1 CPU評価：公開RFLTの線形DAG再現と残差capの境界

公開元の基準コミットは [`f1c844d`](https://github.com/Unjuno/residual-free-loop-transformer/commit/f1c844d0b645c437286819af359c9e96b66caf98)。未公開JRGO、学習チェックポイント、追加の学習・探索・Test評価は使用していない。2件とも既存L1のCPU上のCPython/WASIで実行し、MCPで終了結果を取得した。目的はL1の実行適合性の確認と、公開済みの残差capに対する数学的な境界の明確化。

## 1. 元の計算を縮小せず再現：線形DAG

[公開元の `dag_iterations.py`](https://github.com/Unjuno/residual-free-loop-transformer/blob/f1c844d0b645c437286819af359c9e96b66caf98/experiments/residual_topology/dag_iterations.py) の計算本体を変更していない。Torchを読み込む `pilot` を経由しないよう、同じコミットから `EDGES`、`SEEDS`、`ALPHA` の値を固定して読み込みを置換し、ファイルへの結果保存を標準出力に変更した。検算として逆順ブロック再帰と方向有限差分を1ケース追加した。

- 元の240行をすべて実行。厳密モード24条件の8反復最大相対誤差は **8.54×10⁻¹⁶**（元コードの合格条件は `<1e-12`）。全条件で `J⁸=0` の既存assertを通過。
- 追加の逆順ブロック再帰と直接解の相対誤差は **2.53×10⁻¹⁶**。方向有限差分は −13.68896311380041、厳密随伴は −13.688963113412878。
- 8反復の厳密解に対する相対誤差の中央値は、gain2で0.30571（18条件）、meanで0.20381（6条件）。対象条件が同じではないため、この値で手法の優劣は判定しない。修正随伴が厳密勾配ではないことの確認であり、学習成績ではない。

## 2. 新規の境界：capの分母下限が局所方向を反転させる範囲

[公開元の `engine.py`](https://github.com/Unjuno/residual-free-loop-transformer/blob/f1c844d0b645c437286819af359c9e96b66caf98/experiments/residual_topology/residual_filter/engine.py) の枝勾配capは、枝ノルムの分母を ε=10⁻¹² で下から丸める。恒等経路・枝の局所勾配を `s,b`、ノルムを `u,v`、両者の余弦を `c` とする。`α=min(1,u/max(v,ε))`。厳密局所勾配 `g=s+b` とcap後の `g_c=s+αb` の内積は、

`D = u²+αv²+(1+α)uvc = (u−v)(u−αv)+(1+α)uv(1+c)`。

正の `u,v` について、第2項は非負。`v≥ε` なら第1項は非負、`v<ε` でも `u≥v` なら非負。**負になり得るのは `0<u<v<ε` の領域に限る**。その領域では次の余弦境界が必要十分：

`c < −(u²+αv²) / ((1+α)uv)`。

`u=0.2ε, v=0.4ε` では `c<−0.75`。公開元の反平行な一点を、非平行を含む範囲へ拡張した。ゼロノルムケースでは内積は負にならない。

- 事前に固定したFP64の9×9×11＝**891ケース**で、公開ルールは44ケースで負、領域外は0。分類許容誤差は `2e-12`（内積を `ε²` で割った尺度）。実測内積と式の最大差は `7.11e-15`（同じ尺度）。
- ゼロだけを除いて比率を計算する対照capでは891ケースで負は0。ただし局所保証はパラメータ勾配の保証ではない。公開元の固定例では局所内積は +2.05085 でも、パラメータ勾配は厳密 `+1`、cap `−0.44530` となり、同じ仮想一歩で損失は0.5から0.54552へ増えた。有限差分で厳密側を照合した。
- **鋭い下限。** `x=u/ε, y=v/ε` と置く。負になり得る範囲では余弦の係数が正なので、最小は反平行（`c=−1`）。このとき `D/ε²=−x(y−x)(1−y)`。固定した `y` に対し `x(y−x)≤y²/4`、さらに `y²(1−y)/4≤1/27`（最大は `y=2/3`）。したがって全域で `D≥−ε²/27`、等号は `(u,v,c)=(ε/3,2ε/3,−1)`。εが10⁻¹²なら約 −3.70×10⁻²⁶。891ケースの最小 −0.032ε² は格子上の値であり、真の下限ではない。この下限は局所内積の絶対値に関するもので、勾配の角度やパラメータ更新の安全性を保証しない。通常スケールのパラメータ反転は分母下限を外しても残る。
- **過去の頻度は公開ログからは分からない。** [固定版のログ保存コード](https://github.com/Unjuno/residual-free-loop-transformer/blob/f1c844d0b645c437286819af359c9e96b66caf98/experiments/residual_topology/residual_filter/engine.py#L228-L260) は損失・全体勾配ノルム・バッチハッシュなどを記録するが、capを適用する各位置の `u,v,c` は保存しない。cap_earlyの最終チェックポイントも有効区間（1〜300ステップ）後なので、その間の頻度は復元できない。固定初期化での検査は初回だけの証拠であり、区間全体を評価するには同じ条件の再実行と追加計測が必要。
- **次の検証対象は勾配だけでなく、実際の更新。** 同じミニバッチと同じ状態から、厳密なパラメータ勾配 `g`、クリップ・ウォームアップ・AdamW状態を含む提案変位 `Δ`、内積 `g·Δ`、および更新前後の損失差を記録する。例えば初回の[AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html)で、ゼロ初期モーメント・パラメータ0・学習率0.1のとき、厳密勾配 `(1,2)` と入力勾配 `(100,−2)` の内積は正（96）でも、変位は約 `(−0.1,+0.1)` となり、`g·Δ≈+0.1`。これは診断指標のための反例であり、RFLTの学習で発生したという意味ではない。今回の追記では数式と数値の独立検算のみで、Torch実行・追加の学習・Test評価は行っていない。

## 3. L1の適合性と再現

L1 v67、CPython 3.15.2 / NumPy 2.5.4、runtime build `56dbb5ff8acfe7c9e526a461d56724b2680896101dc4107aa3e644316583c19b`。燃料の上限は各650,000,000。cap診断は103,097,609、DAG再現は125,577,564を消費し、どちらも終了コード0。L1内部の開始→終了の記録は順に1.910秒、0.736秒の単発値で、CPU時間・速度比較・スループットではない。この2件に関して複製は不要。

- [cap診断コード](../../experiments/l1_cpu_evaluation/cap_geometry_l1.py)：ソースSHA-256 `a94b3bb887c1601db10a6cc244ec5d1a80dd1e1577f975484fcdce912eeb036a`。
- [DAG再現コード](../../experiments/l1_cpu_evaluation/dag_l1.py)：ソースSHA-256 `7ee68f5839ec6929acf8c426faef2681d76d62d4d58f186019a939b2ad36d31c`。
- 各ファイルをそのまま `runner_submit_site_wasi` に渡し、返る `job_id` を `runner_result` で照会する。ローカル検算はPython＋NumPyで同じスクリプトを実行。厳密なハッシュはL1に送ったUTF-8ソース全体。
- `torch` のimport可能性確認はfalse。公開元の学習entry pointはTorch/autogradを依存に持つため、元の訓練そのものはL1で実行していない。L1を複製しても、この依存やジョブごとの予算は解消しない。

<details><summary>機械可読のL1出力</summary>

```json
{
  "cap": {
    "cases": 891,
    "exact_cap_control_negative_dots": 0,
    "example_cosine_threshold": -0.7500000000000001,
    "finite_difference": 1.000000000001,
    "local_dot": 2.05085107923876,
    "loss_after_cap_step": 0.5455214399536863,
    "loss_before": 0.5,
    "max_formula_abs_error_over_eps2": 7.105427357601002e-15,
    "min_u_v_cos": [
      0.2,
      0.6,
      -1
    ],
    "negative_outside_sub_eps_branch": 0,
    "numpy": "2.5.4",
    "projected_cap": -0.44529980377477085,
    "projected_ground_truth": 1,
    "published_rule_negative_dots": 44,
    "smallest_dot_over_eps2": -0.032,
    "torch_import_available": false
  },
  "dag": {
    "directional_fd": -13.68896311380041,
    "directional_vjp": -13.688963113412878,
    "exact_max_relative_k8": 8.535776135569557e-16,
    "k8": {
      "exact": {
        "cases": 24,
        "median_relative_error": 2.299564558083262e-16,
        "min_cosine": 0.9999999999999998
      },
      "gain2": {
        "cases": 18,
        "median_relative_error": 0.30570960002640324,
        "min_cosine": 0.8839806234007201
      },
      "mean": {
        "cases": 6,
        "median_relative_error": 0.20380640001760203,
        "min_cosine": 0.970888715575075
      }
    },
    "num_virtual_increases": 0,
    "reverse_recurrence_rel": 2.534797266455958e-16,
    "rows": 240
  }
}
```
</details>
