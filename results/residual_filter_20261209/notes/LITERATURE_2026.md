# 2026年の追加先行研究と次の公開ベンチマーク案

調査日：2026-12-09。**現在実行中の32条件探索は変更していない。以下の公開データ実験は提案であり、未実装・未実行である。**

## 1. 一次資料から確認できたこと

| 研究 | 確認した機構と結果 | 本プロジェクトへの含意・限界 |
|---|---|---|
| Review Residuals, arXiv:2606.31859v1 [1] | 現在状態と提案された枝出力の両方を正規化してゲートを計算し、枝出力をチャネル別に選別する。TinyStoriesのみ、60M〜1B、サイズごと2〜3シード。590Mで比較対象との差を報告し、1Bでは差が大きいが本文は有意水準未達としている | ユーザーの「渡す前に選別」の直接的先例。小規模では優位性がない。validation lossだけで下流評価なし。大規模ほど必ず有利、という証明ではない。追加パラメータ・初期係数・単なる縮小効果を対照にする |
| RKSP / KSS, UAI 2026 / arXiv:2602.22988v1 [2] | 初期の残差状態からwhitened DMDによるスペクトル特徴を取り、発散を判別する。KSSは学習中のスペクトルを操作する介入 | **発散予測と、安定に学習するシード間の最終精度予測は別問題。** normalization sweepの群差を学習した判別性能を、そのまま現在のPre-LN固定条件での良シード発見へ転用できない |
| Cutting the Skip, ICLR 2026 / arXiv:2510.00345v1 [3] | skipless ViTのヤコビアンを分析し、attentionとMLPの初期化を調整。AdamWとSOAPで比較し、ImageNet分類とDINOの表現を用いた密予測を評価 | 残差なしを試すなら、通常初期化のまま削除する弱い対照では不十分。効果は初期化・optimizer・評価課題に依存。言語モデル全体への優越はこの結果から言えない |
| mHC for PEFT, arXiv:2607.18130v2 [4] | 凍結したOLMo-2の残差経路を学習。ストリーム間の混合を恒等に固定して、読み書き側を学習する方が良いケースを報告 | 「全部の接続を学習すれば良い」とは限らない。LoRA単独に安定して勝つ結果ではなく、併用も課題依存。凍結モデルの微調整とゼロからの学習を区別する。小さな学習パラメータ数は小さなactivation費用を意味しない |

### Review Residualsの注意点

原稿は、固定されたサイズ別token予算で十分に学習し切れていないことを明記している。パラメータ数は基準モデルの幅を増やして合わせているが、同時間・同FLOPs比較と同義ではない。本文Table 2の差列の見出しと、captionの「baseline minus Review」の符号説明が逆で、Figure 2の1Bに関する有意性の表現と本文の記述にも不整合がある。**比較は元のloss列から方向を確認し、1Bを統計的確認済みと書かない。** またゲートが更新を「信頼できる」と判断することは設計上の解釈であり、更新の正しさを独立した正解情報で検証しているわけではない。[1]

### RKSPが示すこと・示さないこと

arXiv v1では発散を「任意の時点でlossが50を超える、または勾配ノルムが500を超える」と定義する。代表的AUROCはassociative-recallの正規化方式のsweepに対するもの。表には正規化ありの各群で発散ゼロ、No-Normで大半が発散する大きな条件差がある。これは役立つ診断になり得るが、**同じモデル・学習率・正規化の中で、最終OOD精度が良いシードを順位付けできることの証拠ではない。** pretrained大規模モデルの節はforward-only profilingであり、その規模で学習改善を実証したものではない。UAI版abstractは固定スコアと別のheld-out calibratorを区別しており、古いpreprintとの表現差にも注意する。[2]

今後、良シード予測を検証するなら「設定を跨ぐ発散判別」と「固定設定内の最終性能順位」を別の実験として事前登録する。後者では予測器を作るシード群と最終評価するシード群を分ける。シードの数字そのものではなく、初期状態から計算される特徴を入力にする。予測を確認する前に悪そうなシードを除外すると、評価自体が成立しない。

### mHC-PEFTの注意点

v2では主な学習設定のseedを34に固定している。複数シードで再現した改善とは扱わない。LoRAとの併用差は小さく、下流課題でも勝敗が混在する。著者はLoRAをA100、mHCをH100で実行しており、異なる手法群間の時間比較を意味あるものとしていない。今回も学習パラメータ数・総パラメータ数・VRAM・実時間を分けて報告する。[4]

## 2. 次の公開ベンチマーク：WikiText-103での小型言語モデル

以下は**研究計画上の選択**であり、文献の性能値の引用でも、実行済みの設定でもない。目的は、玩具課題で見つけた変更が公開実テキストへ移るかを検証すること。ここで勝っても、そのまま言語モデル全般のSOTAとは言わない。

### データと分割

| 項目 | 固定案 |
|---|---|
| データ | Salesforce/wikitext の `wikitext-103-raw-v1`。提供者の公式train/validation/testを保つ [5] |
| 配布版 | 実行前に提供元commit、ファイルhash、行数、raw bytesを固定。現在は未ダウンロードなのでhashは未確定 |
| tokenization | trainだけでbyte-level BPE、語彙8,192、special token定義・正規化・tokenizer実装版を固定。validation/testを語彙学習へ使わない |
| 境界 | 記事を復元し、記事末にEOSを挿入。分割を跨ぐpackingを禁止。全方式で同じtoken列・同じbatch順 |
| 長さ | 512 tokens。最初の段階ではこの長さを変更しない |
| 評価 | 全公式validationを選択に使用。公式testは候補・optimizer設定・評価実装を凍結後に一度評価する |
| 評価マスク | 1 tokenの重複contextで区切り、各予測対象tokenを一度だけ計上。記事ごとにcontextをリセット。EOSの評価を含めるかを前もって固定 |
| 指標 | 予測対象tokenあたりの平均負対数尤度を主指標。perplexityは補助。このtokenizerの値を、他のtokenizerやword-level文献の数値と直接順位比較しない |
| 診断 | train/testの完全一致記事と正規化後一致記事を確認し、見つかった重複を報告。公式splitを結果確認後に都合よく変更しない |

byte-level BPEを選ぶ理由は、train語彙にない文字列も表現しつつ、出力headの大きさを小型研究向けに抑えるため。公開文献のperplexity記録を直接塗り替える設定ではない。次段階で既存の公開実験と完全に同じtokenizer・評価条件へ合わせる。

### モデル・比較対象

- Decoder-only Pre-LN Transformer、幅256、4 heads、MLP幅1,024、GELU、embeddingと出力headの重み共有、学習可能な位置埋め込み。まず12 blocksを主解析とする。正確な総パラメータ数は実装後に数える。
- 比較する6方式は、通常残差BP、現在の探索から事前ルールで固定した候補1つ、LayerScale、Review Residuals、Block AttnRes、mHC-lite。これらを全部混ぜる実験ではない。
- 方式間で一致するshapeの重みは同じ初期値、追加パラメータの乱数は別stream。初期化規則そのものが手法に含まれる場合は保存し、その差を隠さない。
- 学習率候補は各方式とも0.0003、0.001、0.003の3つ。AdamWの他の設定・warmup・gradient clipping・batchを共通に固定。手法固有の設定は一次資料と実装前の決定から固定し、結果を見て追加探索しない。
- 通常BPには追加のパラメータ数一致版を置く。候補の追加パラメータ分をMLP幅へ配分し、1%以内に合わせる。合わない場合は一致したと書かず、差を明記する。
- 6・24 blocksへの移行は後続の深さ検証として同じ幅で行う。同じ幅の比較は同じ総パラメータ数の比較ではないので、深さ間のraw値から優越を主張しない。

Review Residualsは小規模で優位を示していないため、これに勝つだけでは強い証拠にならない。Block AttnRes等を含む対照のうちvalidationで選ばれた最も強い既存法とも比較する。選んだ候補が既存法そのものであれば、成果は「既存法の再現・適用」であり新手法ではない。

### 段階と最大予算

有効batchは16 sequences × 512 tokens、1更新8,192 tokens。memoryに合わせてmicrobatchとgradient accumulationを調整しても有効batchを保つ。

| 段階 | 実行本数の上限 | 1本の更新数 / tokens | 判断 |
|---|---:|---:|---|
| 実装preflight | 短い複数チェック | 上限100更新／方式 | 出力形状・gradient・causal mask・評価の重複計上・初期係数・有限値を確認。性能選別に使わない |
| validation探索 | 6方式 × 3学習率 × 2シード = 36本 | 512更新 / 4,194,304 tokens | 上位候補と各基準方式の設定を固定。探索のseedは後の確認に再利用しない |
| 独立確認 | 候補・通常BP・パラメータ数一致BP・最強既存法の4方式 × 新規8シード = 最大32本 | 2,048更新 / 16,777,216 tokens | 同じtestで対応比較。全シードを残す |
| 深さ移行 | 候補・最強既存法 × 6/24 blocks × 新規4シード = 16本 | 2,048更新 / 16,777,216 tokens | 別の問いとして方向の移行を確認。4シードでは精密な優越判定を期待しない |

preflightを除く最大84本、合計約9.56億tokens。これは**計算予算の設計上限であり、現在使用した量ではない**。探索で候補を残す根拠がなければ、後続を実行せず記録して終了する。確認開始後は途中のtest結果による勝者選択・シード差替え・予算延長を行わない。深さ移行はtestを見て良い深さだけを選ぶ設計にしない。

### H / T / D / C / U

| 要素 | 事前に固定する内容 |
|---|---|
| H：反証可能仮説 | 候補は12-blockのこの公開データ条件で、通常BPと最強既存法の両方に対して、test平均NLLを少なくとも0.01 nat/token改善し、総訓練時間の中央値を10%より多く増やさない |
| T：最小検証 | validation探索後、独立した8対応シード。通常BPのパラメータ数一致対照も含む。非有限値は失敗として残す。testを見て逐次停止しない |
| D：PASS | 候補対通常BP・候補対最強既存法の2つを主要比較とする。両方で、基準NLLから候補NLLを引いた改善量の多重性補正区間の下限が0.01 nat/tokenを超え、時間条件を満たす。パラメータ数一致BPに対する悪化があれば効率的優越とは結論しない |
| D：FAIL / UNCERTAIN | 明確な悪化・時間制約超過はその採用ルールのFAIL。区間がゼロや目標付近を跨ぐ場合はUNCERTAIN。FAILから方法一般の不可能性を結論しない |
| C：対立仮説 | 実は学習率、初期枝スケール、追加パラメータ、初期ノイズ、特定のbatch順、tokenization、短い訓練予算だけで説明できる |
| U：不確かさ | 対応シード差、有限test記事、固定tokenizer、depth・幅の相互作用、実行順・clock・kernel差。シード差の標準誤差は全誤差源を含む不確かさではない。test記事をclusterとする補助bootstrapで感度を確認する |

主要比較は2本なので、固定されたtest上のseed変動を扱うt区間を使う場合は、各比較97.5%の両側区間とする。母集団への外挿には独立・同分布や分布形の仮定が必要であり、8シードで無条件の厳密保証としない。計測前に統計実装をfreezeする。

### ハード・費用・実時間

現在、実行するGPU種類・clock・価格・実測throughputは未確定。したがって所要時間・料金を断定しない。最初に単一deviceで各方式の100更新を計測し、同期を入れたwall time、VRAM peak、forward/backward/optimizer/データ搬送を含む総時間を記録して、上限予算を見積もる。評価・checkpointの有無も同じ計時定義に統一する。

CUDA・cuDNN・Torch・attention backend・precision・TF32・compileの有無を固定して記録する。原則同じ実装最適化を全方式へ適用する。独立した計時反復の順序をランダム化し、中央値と範囲を報告する。同時間比較には、候補の予算に合うBP checkpointを品質を見ずに選ぶ。比較用のBP延長、ハイパーパラメータ探索、失敗、checkpoint・評価を含む実費も別途集計する。

**費用確定前に有料実行を開始する計画ではない。** 現在のCPU探索と、この公開LM計画の費用・完了状況を混同しない。

## 3. 関連分野

- 制御・力学系：RKSPのスペクトル診断、非正規性と過渡増幅。初期の局所的な安定性から最終汎化を断定しない。
- 統計・実験計画：発散判別、性能順位予測、候補選別後の独立確認を別々に設計する。
- 数値最適化：Cutting the Skipの初期条件とoptimizerの組合せ、ゲートが勾配方向へ与える影響を検証する。
- 計算機システム：mHC-PEFTが示すように、学習パラメータ数とactivation/通信/実時間を分けて評価する。

## 4. 一次資料と取得範囲

1. Kyle Kramer, *Review Residuals: Update-Conditioned Residual Gating for Transformers*, arXiv:2606.31859v1 (2026). https://arxiv.org/abs/2606.31859 — web直取得は失敗。alphaXivのraw PDF page readerでv1 pp.1–6を確認。著者公開記録：https://zenodo.org/records/21053343 、DOI:10.5281/zenodo.21053343。公式code：https://github.com/SixSigmaEngineer/review-residuals 。本文と図注の有意性を区別。
2. Bum Jun Kim et al., *Residual Koopman Spectral Profiling for Predicting and Preventing Transformer Training Instability*, UAI 2026, PMLR 337:3036–3060. https://proceedings.mlr.press/v337/kim26d.html — 採択版abstractを確認。全文確認はpreprint v1：https://arxiv.org/html/2602.22988v1 。最終採択版PDFは取得できなかったため、詳細数値の版を混同しない。
3. Yiping Ji et al., *Cutting the Skip: Training Residual-Free Transformers*, ICLR 2026. https://proceedings.iclr.cc/paper_files/paper/2026/hash/36e3f9e6162d597adada4e0e4fce6861-Abstract-Conference.html — 採択版abstractを確認。全文確認は2025年preprint v1：https://arxiv.org/html/2510.00345v1 。OpenReview PDFは検証wallで読めなかった。最終版との数値同一性は未確認。
4. Valentijn Oldenburg et al., *Manifold-Constrained Hyper-Connections for Parameter-Efficient Finetuning*, arXiv:2607.18130v2 (2026). https://arxiv.org/abs/2607.18130 — alphaXivのraw PDF page readerでv2本文・appendixを確認。v1を返す検索abstractとは著者リスト・主張が異なる。v2はNeurIPS 2026 AXIOM workshopの表記があり、NeurIPS本会議論文と呼ばない。公式code：https://github.com/valentijn7/mHC_PEFT.git 。
5. Salesforce提供WikiText dataset card: https://huggingface.co/datasets/Salesforce/wikitext 。原論文：Merity et al., *Pointer Sentinel Mixture Models*, arXiv:1609.07843, https://arxiv.org/abs/1609.07843 。

## ERROR CHECK

- 先行研究の報告と本プロジェクトの測定を区別した。
- 発散判別を最終精度の良シード予測と言い換えていない。
- 少数seedの傾向、小規模なloss差、validationだけの結果をSOTAの確定証拠にしていない。
- 2026年採択論文の存在と、読めたpreprintの版を区別した。
- GPU種類の異なる速度値を手法間の速度向上として使っていない。
- 現行探索の設定・コード・学習状態へ変更を加えていない。
