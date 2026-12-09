# 残差接続の次実験：先行研究とSOTAの判定範囲

調査日：2026-12-09。一次論文・著者公式資料を確認した範囲のメモ。網羅性・新規性の証明ではない。ここでは実装・学習を実施していない。

## 1. 結論

**残差の非線形枝を逆伝播するときだけ弱める基本演算は既出である。** Skip Gradient Method（SGM、ICLR 2020）の式9は、恒等経路を保持し、各非線形枝の入力ヤコビアンに減衰係数を掛ける。今回の「枝の入力に、順伝播は恒等・逆伝播だけ係数を掛けるゲートを置く」操作と、入力への勾配伝播という意味で一致する。ただしSGMの主要目的は学習済みネットの入力勾配であり、今回のパラメータ学習・初期のみのスケジュールの有効性を保証しない。[1]

SGMの存在から「新しい逆伝播演算を発明した」とは主張できない。一方、**訓練用途の比較、初期・後期の効果分離、局所の伝播制御とパラメータ勾配の分離、性能と計算費用の独立確認**には検証余地がある。新規性は検索で見つからなかったことから証明できない。

## 2. 比較すべき先行研究

| 手法 | 実際に変えるもの | 今回と区別する点 |
|---|---|---|
| SGM [1] | 恒等経路を残し、非線形枝を通る入力勾配を減衰 | 基本的な逆伝播則は既出。今回のゲートを枝の入力に置くと、その枝のパラメータ勾配を直接は減衰させない。多層全体では上流からの随伴量が変わるのでパラメータ更新も変わる |
| Highway-BP [2] | 残差経路を集約しながら非線形経路の寄与を反復で追加 | 経路の次数を打ち切る近似と、全次数に連続的な重みを掛ける操作は異なる。反復並列化の速度はCPU逐次実装へ移植できない |
| Shake-Shake / ShakeDrop [3] | 学習時の順伝播係数と逆伝播係数を別にする確率的正則化 | 順逆で異なる係数を用いる発想自体は既出。枝の出力に係数を掛ける設計と入力への逆伝播だけを加工する設計を混同しない |
| DropGrad [4] | メタ学習の内側更新のパラメータ勾配へ確率的摂動 | 「勾配の一部を落とす」一般概念は既出。特徴次元の半分だけを通す実験は、固定マスク・ランダムマスク・同平均係数の対照が必要 |
| GradDrop [5] | 複数損失の勾配の符号整合性に基づくactivation勾配マスク | フィルターの有用性の先例だが、単一損失の残差経路を切ることと同一ではない |
| ReZero [6] | ゼロ初期化の学習可能なスカラーで順伝播の枝出力を制御 | 初期の写像・枝パラメータ勾配も変える。元論文のTransformerでは正規化の構成も異なるので、Pre-LNへ単にゲートを足した版は「ReZero風対照」と明示する |
| LayerScale [7] | 小さな値で初期化した学習可能なチャネル別係数を枝出力へ掛ける | 特徴別ゲートの強い既存対照。順伝播も変わる。原論文の深さ依存初期値を無条件に小型モデルへ転用しない |
| GradInit [8] | SGD/Adamの1更新後の損失を用いてパラメータブロックの初期スケールを調整 | 初期条件の学習。全訓練中の随伴量操作ではない。初期化の追加計算も予算に含める |
| DeepNorm [9] | 残差係数、正規化配置、重み初期化を組み合わせる | 単独のゲート追加ではない。Pre-LNのまま係数だけ真似して「DeepNormを比較した」としてはいけない |
| Orthogonal Residual Update [10] | 順伝播の枝出力から入力ストリームと平行な成分を除く | 直交残差更新の先例。backward-onlyの射影とは変更対象が違う |
| AttnRes [11] | 過去の層出力を入力依存の注意重みで選択して順伝播へ集約 | 全接続の選択・フィルタリングの強い現行対照。Block版でメモリ量を抑える。8層の玩具課題での勝利から大規模LMでの優越は言えない |
| mHC [12] | 複数残差ストリームを混合し、混合行列を二重確率制約へ近づける | 恒等写像そのものを各段で保存するわけではない。制約が作用する残差混合行列の性質と、入力依存混合・非線形枝を含む全モデルの安定性を区別する |

追加で、**初期だけの介入も一般的には新規ではない**。Early Dropoutは、学習初期だけdropoutを使い、その後オフにする方式をImageNet等で検討している。初期ゲートの効果が、特有の経路制御なのか、単なる初期正則化なのかを分離する比較に使える。[13]

## 3. 次の実験で誤認しやすい点

以下は論文の結果の引用ではなく、本プロジェクトへの推論・実験設計上の提案である。

1. **減衰すれば安定するとは限らない。** 恒等項と非線形項が打ち消し合う方向では、非線形側を減らすと合計の伝播強度が増える。したがって係数の上限を1にするだけでは収縮や降下は保証されない。
2. **勾配ノルムが小さい、近似勾配がBPに近い、最終精度が高い、CPU時間が短い、は別々の評価項目である。** ひとつを他の代理にしない。
3. **半分だけ渡す操作は座標系に依存する。** 固定半分、毎回ランダムな半分、学習した選択は別手法。ランダム選択を平均係数で補正した場合も、分散が変わる。
4. **ゲートの位置を固定する。** 枝入力、枝出力、残差加算後ではパラメータ勾配と入力勾配への効果が違う。同じ係数というだけで同一の対照にしない。
5. **逆伝播は1回でも、実時間が同じとは限らない。** Python custom-autograd、マスク生成、ノルム集計、状態更新、コンパイラの融合阻害まで計時する。初期限定介入なら総訓練時間を測る。
6. **新規Testを用意し、探索と確認を分ける。** 旧Testで良い係数を選び直さない。シードを選別せず、失敗シードも集計する。通常BPにも同じハイパーパラメータ探索予算を与える。

推奨する最小の原因分離は、通常BP、固定係数、初期限定、後期限定、同平均係数のランダム半分、forward係数の対照。強い候補が残った段階でLayerScale・AttnRes等との比較を増やす。最初から多数の手法を混ぜた「全部入り」が勝っても、何が効いたかは特定できない。

## 4. SOTAに必要な範囲

**事実：現行先行研究の証拠は、単一の小規模合成課題より広い。** Highway-BPはCIFAR10/ImageNet32、WikiText103のGPT-2系、MNLIのRoBERTa等を検証した。[2] AttnResは複数のモデル規模で言語モデル損失を比較し、大規模Kimi Linearへの適用も報告した。[11] mHCは3B・9B・27B規模と下流課題を検証した。[12] これは本プロジェクトでも同じ予算が必須という意味ではなく、現状の主張できる範囲が異なるという意味である。

**提案：目標を段階化する。**

- 第1段階：現在の合成課題で、未使用シード・未使用評価集合・同条件対照に対する改善を再現する。「この条件の改善」と報告する。
- 第2段階：公開データによる小型言語モデルまたは画像モデルへ移し、少なくとも複数の深さと複数シードで確認する。WikiText103の小型GPT系はHighway-BPとの接続が明確。トークナイザ・分割・コンテキスト長が異なるperplexityを直接比較しない。
- 第3段階：明示した計算・パラメータ・データ予算の範囲で、調整済みの強い既存手法と性能／時間／メモリの関係を比較する。最適点を更新して初めて、その条件のSOTA候補と言う。
- 第4段階：別実装・別ハードで再現し、公開コードと全失敗を含む記録を添える。表現を「世界最高」へ広げるには、外部比較の範囲がそれを支持する必要がある。

測定には、モデル規模・データ・学習トークン数・ハイパーパラメータ探索費用・HW・backend・精度型・バッチ・クロック条件・計時範囲を添える。処理時間は中央値と範囲、品質差は対応シードの差と不確かさを示す。文献のGPU性能値を現在のCPU条件へ換算しない。

**別の研究方向：** 2026年のResidual-Free Transformersの量子化研究は、FP性能と低bit圧縮耐性のトレードオフを扱う。[14] 残差接続を改良する価値は最高精度だけでなく、同精度時の通信量・量子化誤差・メモリにも定義できる。ただし当該文献は本実験の有効性の証拠ではない。

## 5. 学際的な接続

- 制御理論：枝利得・経路の相互作用・過渡増幅を分け、係数を小さくしただけで安定としない。
- 数値解析：厳密勾配との誤差、更新方向、浮動小数点の丸めと融合差を分ける。
- 統計学：探索による選択偏り、シード分散、多重比較、独立確認を管理する。
- 計算機アーキテクチャ：演算回数から実時間を断定せず、メモリI/Oとkernel融合を計測する。

## 6. 確認済み一次資料

各資料は機構を説明する根拠であり、今回の実験における性能向上を証明するものではない。直接の長文引用はしていない。

1. Wu et al., **Skip Connections Matter**, ICLR 2020, arXiv:2002.05990. https://arxiv.org/html/2002.05990v1 — 式9、入力勾配における残差枝減衰。
2. Fagnou et al., **Accelerated Training through Iterative Gradient Propagation Along the Residual Path**, ICLR 2025, arXiv:2501.17086. https://arxiv.org/html/2501.17086v2 — 残差経路分解、反復近似、§5.3、Appendix C。初期／後期の傾向はTransformerでは弱く、全モデル共通の急変とはしていない。
3. Yamada et al., **ShakeDrop Regularization for Deep Residual Learning**, arXiv:1802.02375v3. https://arxiv.org/html/1802.02375v3 — Shake-Shakeとの比較、順伝播／逆伝播係数の分離、単純single-branch版の失敗も記載。
4. Tseng et al., **Regularizing Meta-Learning via Gradient Dropout**, ACCV 2020, arXiv:2004.05859. https://arxiv.org/abs/2004.05859
5. Chen et al., **Just Pick a Sign: Optimizing Deep Multitask Models with Gradient Sign Dropout**, NeurIPS 2020. https://proceedings.neurips.cc/paper/2020/hash/16002f7a455a94aa4e91cc34ebdb9f2d-Abstract.html
6. Bachlechner et al., **ReZero is all you need: fast convergence at large depth**, UAI 2021, arXiv:2003.04887. https://proceedings.mlr.press/v161/bachlechner21a.html
7. Touvron et al., **Going deeper with Image Transformers**, ICCV 2021, arXiv:2103.17239. https://arxiv.org/html/2103.17239v2 — LayerScale、ReZero比較、Pre-LNとwarmupの再導入。
8. Zhu et al., **GradInit**, NeurIPS 2021. https://proceedings.neurips.cc/paper_files/paper/2021/hash/88ae6372cfdc5df69a976e893f4d554b-Abstract.html
9. Wang et al., **DeepNet: Scaling Transformers to 1,000 Layers**, arXiv:2203.00555. https://arxiv.org/abs/2203.00555
10. Oh et al., **Revisiting Residual Connections: Orthogonal Updates for Stable and Efficient Deep Networks**, NeurIPS 2025, DOI:10.52202/085713-2409, arXiv:2505.11881. https://proceedings.neurips.cc/paper_files/paper/2025/hash/67c15da4a9340140c60783d9a175fd3f-Abstract-Conference.html
11. Kimi Team et al., **Attention Residuals**, arXiv:2603.15031. https://arxiv.org/pdf/2603.15031 — HTML v1は本文変換不良のためPDFを確認。公式実装：https://github.com/MoonshotAI/Attention-Residuals
12. Xie et al., **mHC: Manifold-Constrained Hyper-Connections**, arXiv:2512.24880v2. https://arxiv.org/html/2512.24880v2 — 二重確率制約、20回のSinkhorn-Knopp近似、実装時のメモリ・通信費用。
13. Liu et al., **Dropout Reduces Underfitting**, ICML 2023, arXiv:2303.01500. https://arxiv.org/abs/2303.01500
14. Ji et al., **The Quantization Benefits of Residual-Free Transformers**, arXiv:2605.25880v2. https://arxiv.org/abs/2605.25880 — 著者はNeurIPS 2026採択と記載。量子化耐性とFP精度のトレードオフ。

### 検索で見つかったが一次本文を確認できなかったもの

2026年のInternal Dual-Wiener routing（arXiv:2609.12890とされる）、部分残差除去の再現研究（2608.14689とされる）、looped Transformerのtruncated BP（2610.28871とされる）は一次URLが取得不能だった。主要根拠には使わず、追加照合候補に留める。二次サイトの記載だけで結果・新規性判定へ採用しない。

## ERROR CHECK

- SGMの入力勾配とパラメータ学習を区別した。
- backward-onlyを「逆伝播不要」と表現していない。
- LayerScale、DeepNorm等の異なる構成を同じゲートと扱っていない。
- 特定論文の改善を、今回の候補・CPU・玩具データへ外挿していない。
- 未取得の新しい一次資料を確定事実として使用していない。
- 検索範囲は有限であり、「新規」とも「全先行研究を調べた」とも結論していない。
