"""Build Japanese report from frozen exact summaries, without fitting or selection."""
from pathlib import Path
import json

root=Path('.')
d=json.loads((root/'summary/discovery/summary.json').read_text())
selection=json.loads((root/'selection.json').read_text())
cp=root/'summary/confirmation/summary.json'
c=json.loads(cp.read_text()) if cp.exists() else None
protocol=json.loads((root/'protocol.json').read_text())
da=d['audit'];ca=c['audit'] if c else None
chosen=selection['selected_policy_id']
grid={(x['task'],x['local'],x['policy_id']):x for x in d['grid']}
baseline='m100_v100_c0';full='m000_v000_c1'

def desc(x):
    return f"{x['mean']:.2f}% / {x['median']:.2f}% [{x['minimum']:.2f}, {x['maximum']:.2f}]"

def ci(x):
    return f"{x['mean']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"

lines=[
'# Optimizer状態の部分保持：50方策の総当たりと独立検証',
'',
'実施日：2026年12月7日（日本時間）。基準リポジトリ：`Unjuno/residual-free-loop-transformer`。',
'',
'## 1. 〈本論〉 結果と対象範囲',
'',
f"**事実：探索{da['completed_cells']}／600条件を完了。失敗{da['failures']}件。** 一次・二次モーメントを残す比率をそれぞれ0、25、50、75、100%の5段階とし、カウンター維持／リセットの2通りを合わせた全50方策を比較した。各方策について2課題、局所残差あり／なし、新しい3シードを揃えた。各1,800更新を予定し、失敗は実完了更新数とともに残した。性能を理由とする途中打切りや悪いシードの除外はしていない。",
'',
'今回の総当たりは、この有限な50方策と設定の範囲に対して完了した。連続的な全保持率、全残差トポロジー、過去の19,714経路の列挙探索まで完了したという意味ではない。',
'',
f"探索の選定方策：**{chosen if chosen else '該当なし'}**。選定対象はMod4・局所残差なしに事前固定。全3シードで失敗なし、ID検証平均が通常AdamWから2ポイント以内、OOD検証平均が通常AdamWを上回る方策だけを候補とした。OOD正答数、ID正答数、識別子の順で一意に決定した。",
'',
'### 1.1 検証データだけによる全50方策の比較',
'',
'下表は各3シードの平均正答率（%）。各シードの整数正答数、中央値、最小・最大値は `summary/discovery/counts.tsv`、`grid_summary.tsv`、`all_cells.tsv` に全件収録。ここは探索結果であり、多数比較後の最高値を優位性の証拠にはしない。',
'',
'| 一次を残す | 二次を残す | カウンター | Memory 残差なし | Memory 残差あり | Mod4 ID 残差なし | Mod4 OOD 残差なし | Mod4 ID 残差あり | Mod4 OOD 残差あり |',
'|---:|---:|:---|---:|---:|---:|---:|---:|---:|']
if c and 'contrasts' in c:
    z=c['contrasts']['selected_vs_baseline'];o=z['ood_test'];v=c['decisions']['selected_vs_baseline']
    at=lines.index('### 1.1 検証データだけによる全50方策の比較')
    lines[at:at]=[f"**主要結果：独立TestのOOD平均差は{o['mean']:+.2f}ポイント、補正区間[{o['ci'][0]:+.2f}, {o['ci'][1]:+.2f}]ポイント。{o['wins']}勝・{o['ties']}同点・{o['losses']}敗、判定は{v['status']}。採用条件は未達。**" if not v['criteria_met'] else f"**主要結果：独立TestのOOD平均差{o['mean']:+.2f}ポイント、判定PASS。適用範囲は本実験条件に限定。**",'']
for p in protocol['policies']:
    pid=p['policy_id']
    vals=[]
    for task,local,metric in [('memory',0,'id_accuracy'),('memory',1,'id_accuracy'),
                              ('addition',0,'id_accuracy'),('addition',0,'ood_accuracy'),
                              ('addition',1,'id_accuracy'),('addition',1,'ood_accuracy')]:
        z=grid[task,local,pid]
        vals.append(f"{z[metric]['mean']:.2f}" if z['n_failed']==0 else 'FAIL')
    lines.append('| '+ ' | '.join([f"{p['retain_m']*100:g}%",f"{p['retain_v']*100:g}%",'リセット' if p['reset_counter'] else '維持']+vals)+' |')
lines+=['','![全50方策の検証結果](figures/retention_grid_validation.png)','',
'### 1.2 シードと介入機会', '',
'| 課題 | 局所残差 | 最初の介入条件を満たしたシード数 | 通常AdamWのID平均／中央値［範囲］ | 通常AdamWのOOD平均／中央値［範囲］ |',
'|---|---|---:|---|---|']
for task in ['memory','addition']:
    for local in [0,1]:
        q=grid[task,local,baseline]
        lines.append(f"| {task} | {'あり' if local else 'なし'} | {q['eligible_gate_seeds']} / 3 | {desc(q['id_accuracy'])} | {desc(q['ood_accuracy']) if q['ood_accuracy'] else '対象外'} |")
lines += ['',
f"介入が一度も発生しなかったパネルは{da['no_trigger_panels']}。その{da['no_trigger_identical_cells']}条件では最終重みも完全一致する。これは方策として同じ結果を生んだという観測であり、独立した多数の成功例ではない。各設定の独立な反復単位は3つの学習シードである。全600条件中、異なる最終重みは{da['unique_parameter_digests']}種類だった。",'']

lines += ['### 1.3 探索で分かった範囲','',
'**事実:** Mod4・残差なしのOOD検証平均は、全リセット48.89%、次点の一次0%・二次25%保持＋カウンターリセット43.49%。通常AdamWは34.05%。いずれも3シードの探索値であり、介入が起きたのは1シード。',
'',
'**事実:** Mod4・残差ありでは一次50%・二次0%保持＋カウンターリセットのOOD検証平均69.92%が最大だった（シード間範囲55.27〜82.03%、通常AdamW61.26%、全リセット61.72%）。この設定でも介入は3シード中1シードであり、この方策の独立Test確認は実施していない。',
'',
'**事実:** Memory・残差なしでは50方策のID検証平均は5.73〜7.36%に留まった。残差ありの通常AdamWは100%で、一次100%・二次0%保持＋カウンターリセットは68.75%まで低下した。今回の状態変更では残差なしMemoryの問題を解消できず、既に解ける設定を悪化させる操作もあった。',
'',
'**推論:** 残差設定と課題によって良い状態操作が異なる。単一の保持率を全設定の標準として採用する根拠はない。','']
lines += ['## 2. 独立した10シードによる確認','']
if c and 'primary' in c:
    lines += [f"探索後に方策を固定し、別の10シードで通常AdamW、全リセット、選定方策のうち重複を除いた{len(c['primary'])}方策・{ca['completed_cells']}条件を実行した。各1,800更新。全学習の完了後に、探索とは別のID／OOD Test各2,048例を生成した。Testでの候補の選び直しはしていない。",'',
              '| 方策 | ID Test 平均／中央値［シード間範囲］ | OOD Test 平均／中央値［シード間範囲］ | 停滞条件を満たしたシード |',
              '|---|---|---|---:|']
    for x in c['primary']:
        label='通常AdamW' if x['policy_id']==baseline else '全リセット' if x['policy_id']==full else '選定方策'
        lines.append(f"| {label} `{x['policy_id']}` | {desc(x['id_accuracy'])} | {desc(x['ood_accuracy'])} | {x['trigger_count']} / 10 |")
    confidence=100*(1-.05/c['family_size'])
    lines += ['',f"下表は同一シード内の差を集計したもの。単位はパーセントポイント。{c['family_size']}個の評価項目をBonferroni補正した各{confidence:g}%両側t区間で、同時信頼水準を少なくとも95%とする構成。t区間の仮定に依存し、10シードでは正規近似の頑健性に限界がある。",'',
              '| 比較 | IDの差［補正区間］ | OODの差［補正区間］ | OOD 勝／同／負 | 判定 |',
              '|---|---|---|---|---|']
    for key,values in c['contrasts'].items():
        o=values['ood_test'];status=c['decisions'][key]['status']
        label='選定 − 通常AdamW' if key=='selected_vs_baseline' else '選定 − 全リセット'
        lines.append(f"| {label} | {ci(values['test'])} | {ci(o)} | {o['wins']} / {o['ties']} / {o['losses']} | **{status}** |")
    lines += ['',
              '事前の合格条件は、OODの平均改善が2ポイントを超え、補正区間の下限が0を上回り、かつID差の下限が−2ポイントを上回ること。通常AdamWとの比較と、全リセットとの比較を別々に判定する。部分保持の新方式を採用するには両方の条件を満たす必要がある。',
              '',f"**今回の採用条件：{'達成' if c['adoption_criteria_met'] else '未達'}。** `UNCERTAIN`は改善がないと証明した意味ではなく、事前基準を支持する精度まで証拠が揃っていないことを表す。`FAIL`は定めた害の区間条件を満たす場合に限定する。合格基準の未達と、効果ゼロの証明を区別する。",'',
              '補足：今回のOOD対応差の中央値は−0.15ポイント、範囲は−7.62〜+33.35ポイント。平均+2.66ポイントは1シードの+33.35ポイントに強く影響されている。良いシードだけを残す集計はしていない。','',
              '![確認用の全10シード](figures/confirmation_all_seeds.png)','']
else:
    lines += ['事前の選定条件を満たす候補がない、または確認学習に失敗があるため、合格の主張はしない。詳細は選定記録・監査記録に保持した。Test未実行の場合は、そのまま未実行として扱う。','']

lines += ['## 3. 測定条件と計算量','',
'| 項目 | 設定 |','|---|---|',
'| モデル | 51,424パラメータ、幅32、4 heads、attention/MLP交互8サブレイヤ、系列長17、長距離残差なし |',
'| 課題 | Memory：16ラベルの対応検索。Mod4：0〜3の値を加算した剰余。IDは1〜4個、OODは5〜7個の加数 |',
'| バッチ／学習長 | batch16、各1,800更新 |',
'| Optimizer | AdamW、lr0.001、warmup30、betas0.9/0.999、eps1e-8、wd0.01、clip norm1 |',
'| 介入判定 | 300更新ごとに監視し、600〜1,500更新の間で監視CEの相対改善5%未満かつ正答率95%未満 |',
'| CPU／クロック | AMD EPYC 9V74、9可視コア、4プロセス各1スレッド。クロック未固定・未測定 |',
'| 実装 | Python3.12.16、PyTorch2.10.0+cpu、NumPy2.3.5、SciPy1.17.0、CPU FP32 SDPA、deterministic有効 |',
'| 最適化backend | foreach=False、fused=False。GPU・量子化は使用せず、zero-pointなし |',
'',
'| 段階 | 論理条件数 | 条件別の更新数合計 | 実際の更新実行数 | 学習呼出しの経過時間 |',
'|---|---:|---:|---:|---:|',
f"| 探索 | {da['logical_cells']} | {da['logical_updates']:,} | {da['physical_updates']:,} | {da['invocation_wall_seconds']:.2f}秒 |"]
if ca:
    lines.append(f"| 独立確認 | {ca['logical_cells']} | {ca['logical_updates']:,} | {ca['physical_updates']:,} | {ca['invocation_wall_seconds']:.2f}秒 |")
lines += ['',
'同じパネルで最初の介入まで全方策が同一なので、その部分を一度だけ計算して完全に複製した。介入なしの同一経路も再利用した。これは実験実施の重複計算を減らす方法であり、提案された学習方策が高速化したという評価ではない。事前検査86更新は上表と別計上。比較用の処理時間は共通prefixと固有branchから再構成され、通常の検証・複製・入出力を含まない。',
'',
'## 4. 解釈、反証条件、不確かさ','',
'**事実:** 50方策は予定した全設定で記録された。モデルの重みと学習データ列を介入時に変えず、一次・二次モーメントとカウンターの状態だけを変更した。',
'',
'**推論:** 保持率を変えるとモーメントの履歴と座標ごとの更新倍率が同時に変わる。カウンターのリセットはバイアス補正を変えるため、勾配そのものの変形と同一視できない。途中から停滞判定の時刻も方策間で分岐するので、最終精度だけから単独の機構は確定できない。更新式、変数表、単位検査は [MECHANISM_JA.md](MECHANISM_JA.md) に示す。',
'',
'**仮説:** 特定の停滞状態では古いOptimizer状態の部分的な破棄が有効かもしれない。ただし新しいデータ列、学習率変更、残差構造、追加計算量に対する優越は今回の結果だけでは確定しない。',
'',
'| 項目 | 固定した内容／今回の限界 |','|---|---|',
'| H：反証可能仮説 | 選定方策が別の10シード・本モデル・1,800更新でOODを平均2ポイント超改善し、IDを2ポイント超悪化させない |',
'| T：最小検証 | 全600探索条件後に方策固定、別10シードで通常／全リセットとの対応比較。逐次的な結果依存の停止・追加なし |',
'| D：判定 | OOD平均と補正区間下限、IDの非劣性下限の3条件。平均上昇だけではPASSとしない |',
'| C：対立仮説 | 1シードへの探索適合、更新倍率や補正係数だけの効果、介入機会の差、課題や残差構造への依存 |',
'| U：不確かさ | 3シードの探索、多数候補、10シードの確認、合成課題、固定Test、FP32丸め、単一モデルと閾値 |',
'',
'固定Test条件下で学習シード変動に由来する平均差の標準誤差と、包含係数に相当するtの臨界値は、確認結果の各比較の `standard_error` と `critical_t` に保存した。これはTestデータの再抽出、分布変更、ハード変更などを含めた全誤差源の合成不確かさではない。独立な複数Test集合まで再抽出していないため、その追加の不確かさは未定量。',
'',
'## 5. ERROR CHECK','',
f"- 探索：全{da['logical_cells']}条件の構成・データ列・初期重みを照合。{da['checkpoint_hash_comparisons']}件の論理チェックポイント照合、{da['recomputed_validation_metric_comparisons']}件の検証指標照合を完了。重複状態の推論はキャッシュし、独立計算数も別記した。",
f"- 介入操作：全50通りのテンソル操作、3通りのprefix複製と独立実行の一致、全リセットと新規Optimizerの1更新一致を事前検査。探索の介入イベント{da['reset_events_checked']}件を監査。",
'- 学習・選定・確認・Test生成の順序を固定。元の学習コードと解析コードのハッシュを検査し、選定後の変更を拒否する。']
if ca and 'test_count_comparisons' in ca:
    lines += [f"- 独立確認：{ca['completed_cells']}条件、Testの正答数{ca['test_count_comparisons']}件を保存済み予測から再集計。失敗{ca['failures']}件。",
              '- 入力の完全一致を、探索・確認の学習／監視／検証／Test間で検査した。順序付き入力の一致検査であり、置換同値・意味的同値の例まで排除するものではない。結果は確認監査JSONの `overlap` に収録。']
lines += ['',
'## 6. 〈応用・転用例〉','',
'| 関連分野 | 今回から試せること |','|---|---|',
'| 数値最適化 | モーメントの保持と学習率パルスを、更新ノルム・方向を合わせて比較する |',
'| 制御・システム同定 | 停滞検出器と介入方策を分け、固定時刻の介入で機構を調べる |',
'| 実験計画・統計 | 共通乱数による対応比較、有限な全要因探索、独立した選定後検証を組み合わせる |',
'',
'## 7. 〈次に考える問い〉','',
'次の目的は、平均正答率の改善と、悪いシードでの崩れにくさのどちらか。再スタートを選ぶなら、その追加計算量を含めた基準を先に決める必要がある。',
'',
'## 原典と再現用資料','',
'- 学習前固定コミット： https://github.com/Unjuno/residual-free-loop-transformer/commit/41a928a7cbad88738e249baf008a8a887e5bcdeb',
'- 選定前解析固定コミット： https://github.com/Unjuno/residual-free-loop-transformer/commit/06f2d79fbc3502353df95c79d396732fc536547b',
'- Adam原論文： https://arxiv.org/abs/1412.6980',
'- AdamW原論文： https://arxiv.org/abs/1711.05101',
'- Optimizerリセットの既存研究： https://arxiv.org/abs/2306.17833 （NeurIPS2023。変化する強化学習目的を扱い、本実験とは条件が異なる）',
'- 実行手順： [README_REPRO.md](README_REPRO.md)',
'',
'## 〈50字超要約〉','',
'状態を残す比率50通りを600条件で比較し、選定と確認を分離した。差が出ないシードや失敗も残し、良い平均値だけで成功とは判定しない。適用できる範囲は本モデル・課題・保持率・停滞基準に限られる。','']
(root/'REPORT_JA.md').write_text('\n'.join(lines))
combined=dict(discovery=da,confirmation=ca,selected_policy_id=chosen,
              decisions=c.get('decisions') if c else None,
              total_logical_cells=da['logical_cells']+(ca['logical_cells'] if ca else 0),
              total_logical_updates=da['logical_updates']+(ca['logical_updates'] if ca else 0),
              total_physical_updates=da['physical_updates']+(ca['physical_updates'] if ca else 0),
              preflight_physical_updates=86)
(root/'audit_combined.json').write_text(json.dumps(combined,indent=2)+'\n')
print('Built REPORT_JA.md and audit_combined.json')
