# Query は保持できたが、Memory の正解には結びつかなかった

**事実。** 係数0.1と1.0の補助損失で学習したモデルは、各層のqueryから開始点IDを高精度で復号できた。しかしmainのMemory正解率は低いままだった。入力情報の保持と、queryに対応するmemory valueの検索は分けて評価する必要がある。

本診断は候補選択後の事後解析である。事前に固定した5methods（native、residual、aux003、aux010、aux100）×3discovery seedsの**全15checkpoints**を、選択結果によらず評価した。改善候補は選ばれておらず、確認学習・confirmatory Testは行っていない。本結果で候補やPASS条件を変更していない。

## 1. 測定条件

- 新規固定RNG seed 2026121710による16memory worlds。各worldのmemoryを固定し、query startを全16通りに変更する。計256例を全checkpointsで共有。
- AMD EPYC9V74、CPU FP32、PyTorch2.10.0+cpu、CPU SDPA、1worker・1thread、probe batch16。クロックは固定していない。
- main幅32、17tokens、4heads、8sublayers、各checkpointは1,800updates後。補助decoderは実際に保存された8個の32→19線形headを使用し、probeで新しいdecoderを学習していない。
- optimizer updates0、backward calls0。captureと通常forwardを各240回、main forward example passes計7,680。補助headのforwardは計1,920回、head example passes計30,720。
- native/residualの補助headは訓練中未使用のrandom headである。その復号精度を、表現から情報が復号不能である証拠にはしない。

## 2. Main正解率と、最終層からのstart復号

表は3seedsの中央値と範囲。query正規化分散は、各seedで16worldsの中央値を取った値のseed間集計。正規化分散は固定world内の開始点間feature分散をfeature二乗平均で割り、world間の違いを混ぜていない。

| method | main Memory正解率：中央値［範囲］ | 最終補助headのstart正解率：中央値［範囲］ | 最終query正規化分散：中央値［範囲］ |
|---|---:|---:|---:|
| native | 6.25%［6.25–6.25］ | 未訓練headにつき比較しない | 6.74e−15［5.89e−15–6.88e−15］ |
| residual | 100%［15.63–100］ | 未訓練headにつき比較しない | 0.995［0.153–0.996］ |
| aux003 | 7.81%［6.25–8.98］ | 30.08%［25.00–43.75］ | 0.0250［0.0132–0.0296］ |
| aux010 | 5.08%［5.08–5.86］ | 100%［94.14–100］ | 0.146［0.0998–0.161］ |
| aux100 | 5.47%［2.73–7.42］ | 100%［99.61–100］ | 0.718［0.702–0.730］ |

aux010の2seedsは全8層のstart decoderが100%。残るseedも最初の7層は100%、最後は94.14%だった。aux100は最終headのstart CEが0.0147–0.0398であり、256例中255–256例の開始点を復号した。その一方でmain Memoryは256例中7–19例しか正解しなかった。

aux003では前半層の復号は強いが、最終headの正解率は25–43.75%まで落ちる。係数を大きくすると入力復号は改善したが、そのことからtask改善は導けなかった。

全学習済み補助headのhop-bit正解率は100%だった。ただしこのMemory診断のhop bitsは常に同じ値なので、この値だけではqueryを区別できる証拠にならない。

## 3. Queryを固定し、memory worldを変えた場合

保存済みNPZを別の軸から集計した。ここでは新しいforwardも学習も行っていない。各query startについて16worldsで最頻の予測ラベルを求め、そのラベルへの一致率を全開始点で平均した。

| method | 固定queryに対する、worldを跨ぐ最頻予測への一致率：3seedsの範囲 |
|---|---:|
| native | 100% |
| aux003 | 99.61–100% |
| aux010 | 99.61–100% |
| aux100 | 97.66–100% |
| residualの成功2seeds | 19.14% |
| residualの低成績seed | 40.63% |

同じ開始点でも、実際の正解はmemory worldによって変わる。補助損失の候補では、この16worldsの範囲でmain予測ラベルがほとんど変わらない。入力queryの復号ができても、mainの予測をmemoryの内容に応じて正しく変える能力が不足している、という記述的な証拠になる。

## 4. 結論の範囲

**事実。** 今回の候補は、入力queryを復号する補助目標をかなり達成しても、Memory本来の正解率を改善できなかった。したがって「queryを保持すればMemoryが解ける」という十分条件は、この実装と予算では支持されない。

**推論。** 次に検討すべき対象は、query単体の保存に加え、queryとmemory key/valueの対応が中間表現と予測に反映されるかである。開始点の復号精度だけをさらに押し上げる方針には、今回の結果から強い根拠がない。

**未立証。** どのattention演算、token表現、optimizer挙動が主因かは特定していない。16worldsでの予測の不変性を、あらゆる入力でmemoryを一切使わないという定理には拡張しない。補助損失の強さを別の設定にすれば成功する可能性も、今回の結果だけでは排除できない。通常の残差にも低成績seedがあり、seed依存性が消えたという主張はできない。

## ERROR CHECK

- 全15checkpointsを固定リストどおり評価し、良い復号例だけを選んでいない。
- 240組のcapture/通常forward logitsはすべてbitwise equal。checkpoint hashesとparameter digestは診断前後で一致。
- 全入力、9段階のquery状態、main logits・予測、8headsのlogits・start/hop予測・CE/BCEをraw NPZに保存。
- native/residualの補助headを学習済みと誤表示していない。
- 診断値とdiscovery validationの数値を混ぜていない。上表は新しい固定worldsでの記述値であり、確認Test成績ではない。
- optimizer・backwardは零。追加のworld感度集計は保存済みraw配列だけを使用。

**次に考える問い。** queryは正しく保持されているのにmemoryが変わっても予測が変わらない場合、query-keyの照合とvalueの取り出しを、どの入力介入で分離して測るか。
