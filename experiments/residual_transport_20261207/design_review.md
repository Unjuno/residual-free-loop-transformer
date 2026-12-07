# Backward-only residual transport: 設計レビュー

作成日: 2026-12-07。これは実験前の設計・数学的検討であり、性能改善を示す実験結果ではない。実装・学習・GitHub の変更は本レビュー担当では行っていない。

## 1. 目的、根拠、制約

**事実。** `recovery_repo/AGENTS.md` は、候補実験の forward identity shortcut と入力の再注入を禁止し、通常の残差接続を明示的な対照にすることを要求する。`retention_grid_20261207/pilot.py` の基準モデルは幅 32、17 tokens、4 attention heads、attention/MLP 交互の 8 sublayers、51,424 parameters。Memory の出力は最後の query token のみから求める。通常の残差を外すと、各 sublayer の forward は変換の出力だけを次層へ渡す。

**事実。** `retention_grid_20261207/REPORT_JA.md` の 620 logical cells では、local-off Memory は約 6–7% のままであり、local-on Memory の基準は 100% だった。Mod4 の optimizer reset 候補は独立 10 seeds の確認で安定した改善を立証していない。従って今回も reset 率を増やすより、forward を固定して backward transport 自体を比較する方が異なる原因仮説を検証できる。

**仮説。** backward の方向と振幅を分離し、query token に限って伝達を補うことで、全 token への単純な加算より有効な学習信号を作れる可能性がある。ただし「forward で消失した情報を backward の変更が必ず回復する」とは主張しない。

主目標は、同じ 1,800 optimizer updates で (a) Mod4 OOD の改善、または (b) local-off Memory の救済を確認すること。通常の残差より劣る候補については「残差の代替が完成した」と呼ばない。

## 2. 変数表

SI 単位の `1` は無次元を表す。このモデルの活性・重み・cross entropy は無次元である。下表は以下のすべての式で共通に使用する。

| 記号 | 意味 | SI 単位 | 定義 | 定義域・前提 | 型 |
|---|---|---|---|---|---|
| \(T,D\) | token 数、hidden 幅 | 1 | 本実験では 17、32 | 正整数 | 整数スカラー |
| \(t\) | token 添字 | 1 | query は最後の token | \(1\le t\le T\) | 整数スカラー |
| \(x,y\) | ある sublayer の入力・出力、一標本分 | 1 | flatten した全 token の活性 | \(\mathbb R^{TD}\) | ベクトル |
| \(F_\theta\) | sublayer の forward 変換 | 1→1 | attention または MLP と LayerNorm | 入出力が同じ形状 | ベクトル値関数 |
| \(\theta\) | その sublayer の学習パラメータ | 1 | 重み、LayerNorm パラメータ | 有限実数 | ベクトル |
| \(L\) | 学習損失 | 1 | minibatch cross entropy | 有限実数 | スカラー |
| \(J\) | sublayer の入力 Jacobian | 1 | \(\partial F_\theta/\partial x\) | \((TD)\times(TD)\) | 行列 |
| \(g\) | 出力から届く随伴量 | 1 | backward の incoming adjoint | \(\mathbb R^{TD}\) | ベクトル |
| \(a\) | 現在の sublayer が本来返す局所 VJP | 1 | \(J^\top g\) | \(\mathbb R^{TD}\) | ベクトル |
| \(h\) | 採用する入力の代理随伴量 | 1 | 選んだ transport rule の出力 | \(\mathbb R^{TD}\) | ベクトル |
| \(a_t,g_t,h_t\) | token ごとの随伴量 | 1 | 上記ベクトルの連続する D 要素 | \(\mathbb R^D\) | ベクトル |
| \(A,G,B\) | native、incoming、目標随伴ノルム | 1 | \(A=\|a_t\|_2,\ G=\|g_t\|_2,\ B=\max(A,\eta G)\) | 非負有限実数 | スカラー |
| \(\rho\) | transport の相対強さ | 1 | 本探索では 0.5 に固定 | \(0\le\rho<1\) | スカラー |
| \(\eta\) | incoming 量に対する norm floor | 1 | floor arm は 0.1、通常 arm は 0 | 非負 | スカラー |
| \(N(z)\) | 単位方向を返す操作 | 1 | 非零なら \(z/\|z\|_2\)、零なら零 | 任意の有限実ベクトル z | ベクトル値関数 |
| \(u,v,q\) | native 方向、incoming 方向、その直交成分 | 1 | \(u=N(a_t),v=N(g_t)\)、q は本文で定義 | \(\mathbb R^D\) | ベクトル |
| \(r,w\) | 追加随伴、正規化前の合成随伴 | 1 | \(r=\rho B N(q),w=a_t+r\) | \(\mathbb R^D\) | ベクトル |
| \(\varepsilon,\delta\) | 絶対零判定、方向の相対消去判定 | 1 | 実装提案は 1e−12、1e−6 | 正実数 | スカラー |
| \(\phi\) | さらに前段にあるパラメータ | 1 | x を作るパラメータ | 有限実数 | ベクトル |
| \(K\) | 前段パラメータから x への Jacobian | 1 | \(\partial x/\partial\phi\) | 行数は x の次元 | 行列 |
| \(p,\tilde p\) | native と代理の前段パラメータ勾配 | 1 | \(K^\top a,K^\top h\) | \(\phi\) と同形状 | ベクトル |
| \(\lambda\) | counterexample の SGD 学習率 | 1 | 更新幅 | 正実数 | スカラー |
| \(x_1,x_2\) | 情報欠落の反例に使う入力成分 | 1 | 二次元入力の各座標 | 実数 | スカラー |

`g` は後段ですでに変更された代理随伴かもしれない。従って `a` を「元の損失の大域的な真の勾配」と呼んではならない。正しい表現は「その incoming adjoint に対する、当該 sublayer の通常の局所 VJP」である。

## 3. Forward を変えない Fork/Attach

forward と通常の局所 backward はそれぞれ

\[
y=F_\theta(x),\qquad a=J^\top g
\]

である。Fork は x の view を二つ返し、一方を通常の sublayer に、もう一方を Attach に渡す。Attach の forward は y の view だけを返す。したがって入力 x の値を forward 出力へ加えず、候補の forward は変更されない。

Attach の custom backward は二入力に同じ incoming adjoint を返す。Fork の custom backward は通常の sublayer を通った a と、追加経路を通った g の両方を受け取り、規定した h を返す。二出力は同じ autograd node に属するので、その node が実行されるときには必要な両経路の勾配寄与が揃う。状態を共有する hook や backward の再計算は不要である。

```python
# 設計を示す擬似コード。combine は本書の tokenwise rule。
# 初期対象は eager PyTorch、first-order backward のみ。
class Fork(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rule):
        ctx.rule = rule
        ctx.set_materialize_grads(False)
        return x.view_as(x), x.view_as(x)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, native, incoming):
        if native is None and incoming is None:
            return None, None
        if native is None:
            native = torch.zeros_like(incoming)
        if incoming is None:
            incoming = torch.zeros_like(native)
        return combine(native, incoming, ctx.rule), None

class Attach(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, shadow):
        return y.view_as(y)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, incoming):
        return incoming, incoming

xf, shadow = Fork.apply(x, fixed_rule)
y = Attach.apply(op(xf, attention_mask), shadow)
```

**厳密性。** Attach の数学的な forward は第二入力を無視するので、本来その第二入力への微分は零である。上記 custom backward は意図的にこれと異なる。また二つの identity 出力を持つ通常の Fork の backward は両随伴の和だが、ここでは combine で置き換える。よって個々の custom function は真の微分ではない。`native` mode が a だけを返すときは、合成した全体の入出力微分が元の sublayer と一致する。候補 mode の有限差分 gradcheck が一般に一致しないことは、設計上当然であり、正確な勾配である証拠に用いてはならない。

同じ sublayer 内のパラメータは op へ渡された incoming g に対して通常の VJP を受ける。それより前の層のパラメータ更新は h に依存し、変更される。異なる層を含む全パラメータ勾配が基準モデルと一致するという意味ではない。

実装前提は入出力の shape / dtype / device が一致すること、view への in-place 更新がないこと、first-order eager 実行であること。初回検証の保証範囲に torch.compile、checkpointing、AMP、double backward、distributed execution は含めない。複数出力の custom backward の引数、未使用出力の None 処理、`once_differentiable` の意味は [PyTorch 2.10 の公式説明](https://docs.pytorch.org/docs/2.10/notes/extending.html) に従う。

## 4. 探索する有限 10 arms

すべての候補は local-off、同一の forward topology、同じパラメータ数。通常の残差だけが明示的な forward 変更対照である。ノルムは各標本・各 token の D 軸だけで求め、batch 全体や全 token を混ぜない。

| ID | arm | 変更する部分 | 切り分けたい原因 |
|---|---|---|---|
| 0 | native-off | a をそのまま返す | 基準 |
| 1 | ordinary-residual | 通常の forward 残差 | 残差置換の到達目標 |
| 2 | native-off, LR×2 | AdamW 学習率のみ 2 倍 | 単純な更新幅増加 |
| 3 | raw-all | 全 token で \(h_t=a_t+\rho g_t\) | 制御しない backward bridge |
| 4 | raw-gain-all | \(h_t=\|a_t+\rho g_t\|_2N(a_t)\) | arm 3 と同じ局所ノルム、native 方向 |
| 5 | normadd-all | \(h_t=A N(a_t+\rho A v)\) | ノルムを固定した方向混合 |
| 6 | ortho-all | 次節の直交 transport、\(B=A\) | 直交化の効果 |
| 7 | ortho-query | 最後の token だけ arm 6、他は a | query 特異的 routing |
| 8 | ortho-floor-query | query のみ直交 transport、\(B=\max(A,0.1G)\) | native 勾配が弱い場合の救済 |
| 9 | floor-gain-query | query のみ \(h_t=BN(a_t)\)、他は a | arm 8 と同じ floor、native 方向 |

arm 4 と arm 9 は a が厳密に零なら零を返す。方向を作らずに非零ノルムだけを一致させることは不可能なので、この場合の norm matching 不成立は必ず記録する。native 零からの救済そのものが arm 8 の機構の一部になる。

arm 5–7 の局所 input-adjoint ノルムは native と同じだが、前段全パラメータの勾配ノルム、AdamW の更新ノルム、clip 発火率まで一致するわけではない。したがって gain/LR controls と実測ログを併用する。

追加の仮定として、g は出力側の feature 座標、a は入力側の feature 座標で表される。identity bridge は両者の座標対応を仮定する。同じ shape であることだけでは意味的な対応は保証されない。本設計の「直交」は native 随伴に対する追加成分の直交化であり、学習済みの層間直交変換や、表現の意味を保存する写像を構成したという意味ではない。今回の bridge は 8 sublayers 各々の隣接局所経路であり、1→8 の long edge を加える案でもない。

## 5. 直交 transport の定義と証明

まず単一 token で A が正の場合、incoming の単位方向から native 方向への射影を除く。

\[
u=\frac{a_t}{A},\quad v=N(g_t),\quad q=v-\langle u,v\rangle u,
\quad r=\rho B N(q),\quad w=a_t+r,\quad h_t=B N(w).
\]

A が零の場合は q を v と定義する。q が零なら r も零とする。A、B とも零なら h も零とする。

### 5.1 ノルムを保存する arm の局所保証

ここでは実数演算、A が正、B が A と等しい場合を考える。まず

\[
\langle a_t,q\rangle
=\langle A u,v-\langle u,v\rangle u\rangle
=A\langle u,v\rangle-A\langle u,v\rangle\|u\|_2^2=0
\]

なので r も a に直交する。q が非零なら r のノルムは rho A、零なら零であり、いずれも

\[
\|r\|_2\le\rho A,\qquad
\|w\|_2^2=A^2+\|r\|_2^2>0.
\]

したがって最後の正規化により

\[
\|h_t\|_2=A,
\qquad
\frac{\langle a_t,h_t\rangle}{\|a_t\|_2\|h_t\|_2}
=\frac{A}{\sqrt{A^2+\|r\|_2^2}}
\ge\frac{1}{\sqrt{1+\rho^2}}>0.
\]

rho が 0.5 の場合、方向 cosine の下限は約 0.8944。この保証は **その token の局所 VJP に対する角度とノルムだけ**である。

数値例として native が (3,0)、incoming が (0,4) なら A=3、r=(0,1.5)、正規化前は (3,1.5)、出力は約 (2.6833,1.3416)。ノルムは 3、native との cosine は約 0.8944。

### 5.2 零勾配への限界と floor

ノルム保存 arm では A が零なら B も零なので h も零。従って、この arm は厳密な零勾配を復活させられない。floor arm では A が零、G が正なら q=v、B=eta G で、rho が正のとき

\[
h_t=Bv=\eta g_t.
\]

この場合は非零の代理随伴を返せる。ただし native との角度は未定義であり、先の cosine 下限を主張できない。A が正でも B が A より大きい場合の一般的な下限は

\[
\frac{\langle a_t,h_t\rangle}{\|a_t\|_2\|h_t\|_2}
\ge\frac{A}{\sqrt{A^2+\rho^2B^2}},
\]

であり、A が B より著しく小さければほぼ零まで弱くなる。

### 5.3 次元・単位チェック

a と g は同じ shape と無次元単位を持つ。u、v、q は方向ベクトル、rho と eta は無次元係数。B を掛けた r と h は a と同じ単位であり、加算は整合する。異なる hidden 幅や単位を持つ二層を直接つなぐ案ではこの証明をそのまま使えず、写像の定義が別途必要になる。

### 5.4 FP32 における退化ケース

絶対ノルム閾値は eps=1e−12 とする。単純に全ての分母を clamp すると、非常に小さいベクトルに対して unit vector と直交性の証明が成立しない。そこで小ノルムを明示的に分類し、その頻度を記録する。

1. A が eps 以下なら native の単位方向を零と扱う。native-only control は元の a を返す。
2. G が eps 以下なら incoming の方向を零と扱う。
3. A、G が十分大きいときは単位方向で射影を計算し、残った native 成分をもう一度引く。二回目は FP32 誤差の軽減であり、数学的に異なる候補を増やすものではない。
4. 射影残差のノルムが delta=1e−6 以下なら q を零にする。ほぼ平行なベクトルの丸め誤差を正規化し、有限の大きさへ増幅することを防ぐ。
5. 現在の `transport.py` は、各 unit 操作で eps 以下の入力を零にする。そのため通常の norm-preserving arm も、非常に小さい非零 native を零へ変える場合がある。normadd は正規化前の合成ベクトルが eps 以下になる領域も対象。floor arm と gain control の退化領域を別々に記録し、この領域では exact matching も角度保証も主張しない。ここを都合よく「厳密な零だけを処理した」と説明しない。
6. 実装は rho=0 を探索しない。native-equivalence の検証は native mode を使う。単に rho=0 と置いただけでは unit の零判定・再正規化が残り、さらに floor が有効なら norm-only 変更も残るため、「rho=0 は常に native」とは言わない。

**ERROR CHECK。** 実数演算での証明は A>0、B=A の条件を明示した。floor、零ベクトル、FP32 閾値領域は区別した。局所ノルム保存を global gradient norm 保存や損失減少と取り違えていない。

## 6. 局所で鋭角でも、パラメータ損失が下がるとは限らない

前段パラメータに対する通常の勾配と代理勾配は

\[
p=K^\top a,\qquad \tilde p=K^\top h,
\qquad \langle p,\tilde p\rangle=a^\top KK^\top h.
\]

ここで a と h の内積が正でも、右端の内積が正とは限らない。具体的に二次元の局所活性と一つの前段パラメータを取り、

\[
a=(1,0)^\top,\quad h=(1,0.5)^\top/\sqrt{1.25},
\quad K=(1,-3)^\top
\]

とする。これは rho=0.5 の norm-preserving orthogonal transport で実際に作れる h である。a と h は同じ単位ノルムを持ち、cosine は約 0.8944 だが、

\[
p=1,\qquad \tilde p=(1-1.5)/\sqrt{1.25}<0.
\]

前段を x=K phi、目的関数を L=a の転置と x の内積とすれば、損失は phi に等しく、代理 SGD の更新後の損失増分は厳密に

\[
L(\phi-\lambda\tilde p)-L(\phi)
=-\lambda\tilde p>0.
\]

従って、この transport は local acute-angle 条件と norm preservation を満たしても global parameter descent を保証しない。AdamW の座標別倍率、moment、weight decay、clipping が加われば、そのままの SGD の議論すら適用できない。

**ERROR CHECK。** 反例は本探索の rho=0.5 と一致し、単に大きすぎる transport を使った反例ではない。損失が線形なので Taylor 近似の省略項もない。

## 7. Backward identity が forward の情報欠落を直せない場合

**数学的反例。** 入力が二成分で、許される forward 関数が常に

\[
F_\theta(x_1,x_2)=\theta x_1
\]

だけであるとする。入力 (0,1) と (0,−1) は、どの theta でも同じ出力零になる。この二つの正解ラベルが異なれば、theta の更新方法をどれほど変えても同時に正しく区別できない。backward-only identity を加えても、forward が第二成分を一切参照しないという構造は変わらない。

**今回への推論。** attention と MLP の重みは変化するため、今回の Memory 失敗がこの反例と同じ構造的不可能性だとは言えない。現在の重みで情報が潰れていても、別の重みなら保持できる場合がある。代理随伴が助けうるのは主にこの後者である。したがって「勾配が通った」と「正解に必要な forward 表現が保持された」を別に測定する必要がある。

最小の補助診断は固定 probe batch に対する query 表現の標本間距離、token 表現の分散・有効ランク、layer ごとの query/native adjoint ノルム、clip 発火率。collapse 指標が改善しても因果証明にはならない。必要なら固定された数 checkpoint で同一重み・同一 batch の通常パラメータ勾配と代理勾配の cosine を比較する。その追加 backward 計算の時間も別途計上する。

## 8. 有限探索と独立確認

**H — 反証可能仮説。** CPU FP32、batch 16、幅 32、8 sublayers、1,800 updates の同じ学習条件で、上記候補が native-off の Mod4 OOD または Memory ID を改善する。最終採用では通常の残差との性能差も別に評価する。

**T — 最小検証。** 10 arms × 2 tasks × 3 discovery seeds の 60 logical runs。seed 内では初期重み、訓練データ、validation を共有する。rho、eta、閾値、selector を実行前に固定し、途中の Test で変更しない。数値破綻による停止も失敗として保存する。同一 updates は同一 FLOPs や同一 wall time を意味しないので、実時間と処理量も報告する。

候補選択は arm 5–8 に限定し、Mod4 の平均 ID validation が native より 2 pp を超えて下回らない候補の中から平均 OOD validation 最大を一つ選ぶ。同値時の優先順位も事前固定する。全候補が ID gate に失敗したら native に戻し、「新しい改善法なし」と判定する。失敗後に最高点候補を復活させて PASS にしない。

選ばれた一つの方法を、両 task で新しい 10 seeds に適用し、native と ordinary-residual に paired 比較する。Memory は選択に使っていない task への transfer 評価として解釈する。

**D — 合否条件。** native 超えと ordinary residual の代替を区別する。最終プロトコルは Memory ID、Mod4 OOD、Mod4 ID の各々について native/residual と比較する 6 contrasts を採用し、Bonferroni による各約 99.1667% 両側信頼区間を用いる。平均 paired difference の区間下端が正なら、対応する superiority 比較で正の差を支持する。区間が零を含めば UNCERTAIN、区間上端も非正なら当該 superiority 仮説を棄却する方向の結果である。採用に必要な実用差の閾値は別途事前固定し、単なる統計的正差と同一視しない。

ロックされた複合採用規則は comparator ごとに、Mod4 OOD の平均差が 2 pp を超え、同区間下端が零より大きく、さらに Mod4 ID と Memory ID の両区間下端が −2 pp を上回る場合を PASS とする。Mod4 OOD の区間上端が零以下、またはどちらかの ID の区間上端が −2 pp 未満なら FAIL。それ以外は UNCERTAIN。特に guard 境界の −2 pp と等しいことを、PASS と誤判定しない。

点推定だけで統計的非劣性を立証したとは呼ばない。全 seed の paired 値と中央値を掲載し、平均だけで採否を説明しない。Bonferroni の同時被覆率も、各区間推定法の被覆率が妥当であるという条件付きである。

**C — 破れ方。** (1) norm matching の control も同じだけ改善すれば、方向設計の独自効果は未支持。(2) LR×2 が同じなら更新幅だけの説明が残る。(3) floor arm だけが改善して floor-gain と差がなければ主因は弱い随伴の増幅かもしれない。(4) Mod4 OOD が上がって ID が落ちれば一般的改善とは呼べない。(5) backward 指標が改善しても Memory が解けなければ forward 表現形成が残る障害である。

**U — 不確かさ。** 主な誤差源は seed 間変動、有限評価サンプル、3 seeds からの選択、FP32 投影誤差。seed と評価例のばらつきは単位の異なる独立測定誤差として安易に二乗和にしない。同一評価例と seed の paired 構造を保った区間推定を使う。非正規・外れ値依存が強い 10 seeds では区間自体も不安定であり、合成標準不確かさや coverage factor を機械的に一つへ潰さない。採用する区間推定法、再標本化単位、同時被覆率を明記する。

## 9. 最小実装検証

1. 同じ重みと入力で、全 candidate の logits が native forward と一致する。residual control は比較対象から分ける。
2. native Fork/Attach composite の全パラメータ勾配と入力勾配が、wrapper なしの通常 autograd と一致する。非 native rule を有限差分の正確な微分と検証しない。
3. ゼロ、平行、反平行、直交、極小ノルムの固定 vector で、分岐・finite 値・目標ノルム・query 以外の不変性を確認する。
4. norm-preserving arm の適用領域だけで norm と angle の bound を確認する。floor/閾値領域を同じ保証へ混ぜない。
5. 二つの独立 forward を合わせて一回 backward する場合も、別々の場合と同じ結果になることを確認する。これは共有された可変 gradient buffer がないことの検証になる。
6. 一つの sublayer の parameter VJP は、与えられた同じ incoming g に対して通常 VJP と一致することを確認する。全ネットの native gradient と一致するとの誤主張を避ける。

## 10. 既存研究との関係と転用

**確認済みの先行研究。** LinBP は通常の forward を維持し、一部 nonlinear activation を通らなかったかのように backward を計算する。目的は adversarial example の入力勾配の転移であり、この parameter-training 候補の有効性を立証するものではない。[Guo et al., NeurIPS 2020, arXiv:2012.03528](https://arxiv.org/abs/2012.03528)

Direct Feedback Alignment は output から hidden layer へ固定 random feedback を送って学習する。正確な backpropagation 以外でも学習可能な事例があるという先行例だが、この tokenwise local bridge と同じ方式ではない。[Nøkland, NeurIPS 2016, arXiv:1609.01596](https://arxiv.org/abs/1609.01596)

PCGrad は衝突する task 間のパラメータ勾配を射影する。本候補も射影という線形代数操作を使うが、対象は token の activation adjoint であり、別タスクの勾配衝突を解いているわけではない。[Yu et al., NeurIPS 2020, arXiv:2001.06782](https://arxiv.org/abs/2001.06782)

新規性は未立証であり、候補名を付けただけで新手法の発明とは主張しない。

| 関連分野 | この設計で使う考え方 | 転用案 |
|---|---|---|
| 数値線形代数 | 射影、再直交化、ノルムと角度の分離 | attention 内で弱い随伴方向を診断する |
| 制御理論 | 入出力のエネルギー制限と、局所安定性から全系安定性を推論しない姿勢 | 多段 recurrent 系の代理フィードバックの暴走を測る |
| 情報理論・表現学習 | 固定 forward での識別不能と、訓練可能な collapse を区別する | 圧縮 bottleneck の修復可能性を検査する |
| 実験計画・統計 | paired seeds、gain control、独立確認、選択と評価の分離 | optimizer・quantization・routing の比較全般 |

**次に考える問い。** norm を合わせた control と比べて改善しない場合、設計のどの部分を「方向伝達の改善」と呼ぶ根拠が残るか。
