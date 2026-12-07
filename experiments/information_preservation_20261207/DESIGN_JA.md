# Query 情報を保つ補助損失: 設計・独立 preflight

2026-12-07。性能改善は未立証。本書は実装と検証対象を定義する。

## 1. 機構と対照

前段の事後診断では、保存済み native Memory モデルは同じ memory の全 query starts に対して一つのラベルしか予測しなかった。今回の仮説は、各 sublayer の query 表現から「開始点 ID と hop bits」を復号させる補助損失が、その入力情報の維持を助けるというもの。

8 sublayers それぞれに bias なし 32→19 の線形補助 head を置く。先頭16出力を start ID の分類に、末尾3出力を hop bits の二値分類に使う。head の入力は affine なし LayerNorm を施した query 表現。補助 head の出力は本来の main forward に戻さない。推論では補助 head を呼ばない。

全8 armsで同じ追加 head と初期値を持つ。native/residual は補助損失を無効にする。候補は係数0.03、0.1、1.0。各候補と同じ係数を持つ shuffled-label control を用意する。通常の残差だけが forward shortcut を持つ対照であり、候補の main forward は通常の残差なしモデルと同じ。

## 2. 変数表

SI単位1は無次元。以下の式の記号を定義する。

| 記号 | 意味 | SI単位 | 定義 | 範囲・前提 | 型 |
|---|---|---|---|---|---|
| \(B,D,m\) | batchサイズ、query幅、補助対象層数 | 1 | 本実験では16、32、8 | 正整数 | 整数スカラー |
| \(n,\ell\) | 標本・層の添字 | 1 | batch内標本、sublayer | \(1\le n\le B,1\le\ell\le m\) | 整数スカラー |
| \(x_n,y_n\) | main入力、main正解 | 1 | 入力memory/queryとtask正解 | 正解は0〜15 | 入力tuple・整数 |
| \(s_n,b_n\) | 開始点ID、hop bits | 1 | 入力から直接取得 | \(s_n\in\{0,\ldots,15\}, b_n\in\{0,1\}^3\) | 整数・ベクトル |
| \(\theta\) | main学習パラメータ | 1 | 推論にも使用する重み | \(\mathbb R^{51424}\) | ベクトル |
| \(\phi\) | 全補助headパラメータ | 1 | 8個の線形headの重み | \(\mathbb R^{4864}\) | ベクトル |
| \(\psi\) | 全学習パラメータ | 1 | \((\theta,\phi)\) | \(\mathbb R^{56288}\) | ベクトル |
| \(f_\theta(x_n)\) | main分類logits | 1 | 元のmain forward | \(\mathbb R^{16}\) | ベクトル |
| \(q_{\ell n}\) | 層ごとのquery表現 | 1 | \(x_n\) の層 \(\ell\) 後の最後のtoken | \(\mathbb R^D\) | ベクトル |
| \(A_\ell\) | 補助headの線形重み | 1 | \(\phi\) の層別成分 | \(\mathbb R^{19\times32}\) | 行列 |
| \(N\) | affineなしLayerNorm | 1→1 | feature軸で正規化、epsilon=1e−5 | 有限query入力 | ベクトル値関数 |
| \(c_{\ell n},v_{\ell n}\) | start用とbits用logits | 1 | \(A_\ell N(q_{\ell n})\) の先頭16、末尾3成分 | \(\mathbb R^{16},\mathbb R^3\) | ベクトル |
| \(\operatorname{CE},\operatorname{BCE}\) | 分類損失 | 1 | categorical cross entropy、bit方向平均のlogit BCE | CEは標本1個、BCEは3bits平均 | スカラー値関数 |
| \(L_{\rm task},L_{\rm aux},L\) | main、補助、合計損失 | 1 | 下式 | 有限実数 | スカラー |
| \(\lambda\) | 補助損失係数 | 1 | armごとに固定 | 0、0.03、0.1、1.0 | 非負スカラー |
| \(\pi\) | shuffled controlの標本置換 | 1 | 独立RNGからbatchごとに生成 | 1〜Bの全単射、微分中固定 | 置換 |
| \(r,e_r,h\) | 微分の座標、単位方向、差分幅 | 1 | パラメータの座標微分用 | rは有効座標、hは実数で零へ近づける | 整数・ベクトル・スカラー |
| \(K,j\) | 固定worldの開始点数とその添字 | 1 | K=16、全開始点を等頻度に評価 | \(0\le j<K\) | 整数スカラー |
| \(p_j\) | 完全に同じquery表現から出る固定decoderの確率 | 1 | start class j のsoftmax確率 | \(p_j>0,\sum_jp_j=1\) | 確率スカラー |
| \(\bar C\) | 固定world・固定層の全開始点平均start CE | 1 | K個の開始点を一度ずつ評価した平均 | 非負、自然対数 | スカラー |

## 3. 目的関数と正確な勾配

\[
L_{\rm task}(\theta)=\frac1B\sum_{n=1}^{B}
\operatorname{CE}(f_\theta(x_n),y_n),
\]

\[
L_{\rm aux}(\theta,\phi)=\frac1{mB}
\sum_{\ell=1}^{m}\sum_{n=1}^{B}
\left[\operatorname{CE}(c_{\ell n},s_n)
+\operatorname{BCE}(v_{\ell n},b_n)\right],
\qquad L=L_{\rm task}+\lambda L_{\rm aux}.
\]

shuffled control は補助損失のラベルだけを \(s_{\pi(n)},b_{\pi(n)}\) に置き換える。mainの入力・正解・forwardは変えない。startとbitsに同じ置換を適用するため、batch内のjoint label multisetも保つ。

**微分の証明。** lambdaとbatchを固定し、各損失が現在のパラメータで微分可能であるとする。各座標について、差分商の定義と極限の線形性から

\[
\frac{\partial L}{\partial\psi_r}
=\lim_{h\to0}
\frac{L_{\rm task}(\psi+he_r)-L_{\rm task}(\psi)
+\lambda\{L_{\rm aux}(\psi+he_r)-L_{\rm aux}(\psi)\}}{h}
\]

\[
=\lim_{h\to0}\frac{L_{\rm task}(\psi+he_r)-L_{\rm task}(\psi)}h
+\lambda\lim_{h\to0}\frac{L_{\rm aux}(\psi+he_r)-L_{\rm aux}(\psi)}h
=\frac{\partial L_{\rm task}}{\partial\psi_r}
+\lambda\frac{\partial L_{\rm aux}}{\partial\psi_r}.
\]

全座標で成立するので、合計目的関数の勾配は各損失勾配の加重和である。mainのforwardは補助headに依存しないから、その損失の補助headに関する微分は零。従って

\[
\nabla_\phi L=\lambda\nabla_\phi L_{\rm aux}.
\]

これは**合計目的関数の正確な勾配**であって、main損失だけの正確な勾配と同じではない。前段の custom backward による代理随伴とは区別する。

**単位チェック。** CE、BCEはいずれも無次元で、lambdaも無次元なので加算可能。標本と層の平均を取る係数も無次元。main重みと補助head重みも同じく無次元で、微分式の両辺は同じ単位を持つ。

## 4. 固定worldにおける完全collapseとstart CEの下限

**命題。** 一つの固定memory worldと一つの層を考え、全K=16開始点に対するquery表現が厳密に同一だとする。decoderの重みを固定し、decoderにはそのquery表現以外の開始点依存入力を与えない。このとき、全開始点を等頻度に評価したstart CEは自然対数のlog16以上になる。

**証明。** query表現が同一ならLayerNorm後の値もdecoder logitsも同一であり、どの開始点にも同じ確率ベクトルが出る。各start classは一度ずつ正解になるため、平均CEは

\[
\bar C=-\frac1K\sum_{j=0}^{K-1}\log p_j.
\]

負の対数の二階微分は正であり、正の確率上で厳密に凸である。

\[
\frac{d^2(-\log p_j)}{dp_j^2}=\frac1{p_j^2}>0.
\]

従って等重みのJensen不等式と確率の和の定義より

\[
\bar C\ge-\log\left(\frac1K\sum_{j=0}^{K-1}p_j\right)
=-\log(1/K)=\log K=\log16\approx2.772588722.
\]

等号は全classに同じ確率1/Kを割り当てるときに成立する。確率零のclassがある場合、そのclassのCEは無限大であり、同じ下限を満たす。証明は完了する。

**この命題から言える範囲。** 同じ条件で測った層別・world別のstart CEがlog16より小さければ、その層・worldが完全に同じquery表現へ潰れている可能性を排除できる。これはMemoryの正しいvalueとの対応付け、十分な分類margin、すべての開始点の正解、将来のOOD汎化を保証しない。

通常の訓練minibatchは異なるmemory worldsを含むので、その損失値を上の固定world全開始点平均と置き換えてはならない。8層の平均補助損失だけが小さくても、全層でcollapseを排除したことにはならない。複数world平均で小さくても、すべてのworldが非collapseとは限らない。現在の補助損失を追加するだけで、この条件や低いCEを即時に満たす保証もない。

**単位チェック。** 確率、負の対数、その平均はすべて無次元。値2.772588722は自然対数の情報量単位としてnatsと呼べるが、SI上は無次元であり、accuracyのpercentage pointsとは別の測度である。

**ERROR CHECK。** 固定decoder、固定world、全開始点の一様評価、厳密な表現同一性を前提にした。小さい非零分散を表現同一性と同一視していない。start復号とMemory competenceを区別した。

## 5. 実装前提と有限検証

CPU FP32、PyTorch2.10.0+cpu、CPU SDPA、deterministic algorithms、1threadで独立preflightを実行した。勾配の加法性は別途FP64で検証した。AdamWはforeach/fused無効、warmup1step相当の学習率、同じgradient clippingを使った。

`preflight.json` は167有限チェックのPASSを記録する。主要結果は以下。

- 全8armsの初期mainパラメータと全パラメータが一致する。補助head初期化は元のmain初期値と外側Torch RNGを変更しない。
- 両taskのmain logitsは、該当する元のnative/residualモデルとbitwise equal。
- nativeの全main勾配、clip後の勾配、AdamW一回後の重み・optimizer stateは元のモデルとbitwise equal。**optimizer stepは両モデル一回ずつ、計2回だけ**。
- lambda=0では補助headを呼ばず、補助勾配はNoneのまま。AdamWも補助headの状態を作らず、weight decayで補助headを更新しない。推論では全8armsで補助headを呼ばない。
- 全6非零係数arms×両taskのFP64勾配分解で、最大要素絶対誤差1.56e−15未満、最大相対L2誤差8.87e−16未満。検証許容値はatol=1e−10、rtol=1e−9。
- 実際にcriterionへ渡るshuffled labelsを観測し、8headsすべてで同じ置換、joint marginals保存を確認した。補助用RNGは訓練データRNGを進めない。
- default constructor seed=0で全8armsのcheckpointを再ロードし、全パラメータdigestと推論logitsが復元された。

追加の独立解析レビューでは `auxanalyze.py` の30境界ケースがPASS。Memory主導のnative/shuffle比較、OOD主導のresidual比較、9比較のBonferroni区間、厳密な閾値、不適格時のnative fallbackを確認した。学習成果を読まずに実施し、Testは生成していない。

## 6. 解釈上の限界

1. **情報保持とtask能力は異なる。** query IDの復号に成功しても、正しいmemory valueを検索できるとは限らない。補助損失の減少だけをMemory改善とは呼ばない。
2. **推論計算は同じでも、訓練計算は増える。** mainは51,424params、補助headは4,864params、全armsに56,288paramsを保持する。非零係数armだけ補助headも学習する。同じ1,800updatesは同じwalltime/FLOPsではない。
3. **global clipが共有される。** 補助headの勾配も全体normに加わるため、main更新の実効倍率が変わりうる。shuffled controlはこれを部分的に揃えるが、勾配の分布まで同じではない。
4. **shuffleは完全な無情報化ではない。** Memoryのhop bits、Mod4のstart IDはtask内で定数なので、その部分はshuffleしても変わらない。置換の固定点や同じ値同士の交換も残る。
5. **正しい勾配でもmain損失が下がる保証はない。** 合計損失の最適化は複数目的の競合を含み、補助項を大きくしすぎればmain能力やOOD汎化を損なえる。
6. **query collapseの既存理論との区別。** token間のrank collapseと、同じworldのquery starts間で測る感度低下は別の量。前段の診断だけで既存のrank-collapse定理の仮定成立を主張しない。

## 7. 既存研究との関係

DSNは、中間のhidden layersにも補助的な目的関数を付けて表現と最適化を学習する先行研究である。今回の「層ごとの補助head」という大枠は新規ではない。[Lee et al., Deeply-Supervised Nets, AISTATS2015](https://proceedings.mlr.press/v38/lee15a.html)、[arXiv:1409.5185](https://arxiv.org/abs/1409.5185)。

DeepMIMは、Vision Transformerのmasked image modelingで中間表現への深い監督を用いる先行研究である。入力由来の再構成信号で中間表現を学習する点は関連するが、今回のquery start/hop復号とMemory評価とはtask・構成が異なる。[Ren et al., DeepMIM, arXiv:2303.08817](https://arxiv.org/abs/2303.08817)。

これらの研究は今回のtaskでの成功を保証しない。本実験は既存のdeep supervisionを、観測したquery感度低下に対して具体化し、同じ限られた学習予算とshuffled controlで検証する試みである。未検証の新規性は主張しない。

## 8. H / T / D / C / U

**H。** 同じCPU FP32・batch16・1,800updatesの条件で、入力情報の復号を補助する候補がnativeよりMemoryを改善し、Mod4 ID/OODを許容幅以上には損なわない。通常の残差の代替という主張は別に評価する。

**T。** 8arms×2tasks×3discovery seedsの48runs。未完了・数値失敗を保存する。事前に固定したMemory validation基準で候補を一つ選び、適格な場合だけnative/residual/候補/対応shuffleを新しい10seedsで独立確認する。Testに基づく係数変更や候補変更をしない。

**D。** nativeとmatched shuffleに対する採用は、Memoryの平均差が10ppを超え、区間下端が零より大きく、Mod4 ID/OODの両区間下端が−2ppを上回る場合。residualに対する採用は、Mod4 OODの平均差が2ppを超え、区間下端が零より大きく、両IDの区間下端が−2ppを上回る場合。主改善の区間上端が零以下、またはguardの区間上端が−2pp未満ならFAIL。それ以外はUNCERTAIN。9contrastsを同時に扱う。実装の厳密な不等号とfallbackは独立境界検証済み。

**C。** query情報が保持されてもMemory検索が成立しない、shuffleでも同じだけ改善する、追加勾配によるclip倍率の変更が主因、補助係数がmain損失と競合する、discoveryの偶然で選ばれる、という対立説明が残る。

**U。** 主な不確かさはseed間変動、共通の有限Test標本、合成taskへの限定、FP32/backend、候補選択。確認区間は10paired seedsの平均に対するt近似、df9、9比較のBonferroni補正。対応するcoverage factorは約3.621868で、平均の標準不確かさはpaired差の標本標準偏差を10の平方根で割った値。これは固定Testに条件付けたseed不確かさであり、hardwareやtask分布まで合成した不確かさではない。正規性近似とn=10の限界を明示し、全paired値・中央値・範囲も示す。

## ERROR CHECK

係数と置換を微分中に固定する条件を明記した。元のmain損失と変更後の合計損失を混同していない。追加パラメータ数とactive gradient数を区別した。有限preflightを性能・新規性・収束の証明と呼んでいない。

## 関連分野と次の問い

| 分野 | 関連 | 転用 |
|---|---|---|
| 表現学習 | 入力属性を中間層で復号する | query以外の文脈属性・位置属性の保持 |
| 多目的最適化 | taskと補助損失の勾配が競合する | 勾配角度・係数感度の診断 |
| 情報理論 | 復号可能性とtaskに必要な情報を区別する | 不要情報だけ保持する失敗の検出 |
| 実験計画 | marginalを合わせたshuffle、paired seeds、独立確認 | 追加監督信号の効果と計算量の効果を切り分ける |

**次に考える問い。** query IDが復号できてもMemoryが解けない場合、queryとmemory valueの対応付けがどの層で成立しているかを、入力介入でどう確かめるか。
