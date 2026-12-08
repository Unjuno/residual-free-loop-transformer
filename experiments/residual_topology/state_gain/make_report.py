"""Render a Japanese results report from completed, verified experiment outputs.

This reporting script does not train, select candidates or change study files.
It refuses to run before all audits/diagnostics are present, and will not
overwrite REPORT_JA.md. The numerical protocol remains in protocol.json.
"""
import csv
import hashlib
import importlib.metadata
import json
import math
import statistics
from pathlib import Path


MODES = ('bp', 'two', 'teacher', 'phase', 'state', 'shuffled')
LABELS = dict(bp='BP', two='Two', teacher='Teacher', phase='Phase', state='State', shuffled='Shuffled')
TASKS = dict(memory='Memory', addition='Mod4')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def num(value, digits=2, signed=False):
    if value is None:
        return '—'
    return format(value, ('+' if signed else '') + f'.{digits}f')


def median_range(value, digits=2, scale=1.):
    if value['n'] == 0:
        return '—'
    return f"{num(value['median']*scale,digits)} [{num(value['minimum']*scale,digits)}, {num(value['maximum']*scale,digits)}]"


def md_table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |']
    lines.extend('| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows)
    return '\n'.join(lines)


def verify_heldout(heldout, protocol, audit):
    assert heldout['protocol_sha256'] == sha('protocol.json')
    assert heldout['fitted_sha256'] == sha('fitted.json')
    assert heldout['evaluation_lock_sha256'] == sha('evaluation_lock.json')
    assert heldout['diagnostic_source_sha256'] == sha('heldout_prediction.py')
    expected = {f"evaluation/{t}_{s}_teacher.json" for stage,t,s,m in protocol['evaluation_jobs'] if m == 'teacher'}
    assert len(expected) == 20 and set(heldout['inputs']) == expected
    assert all(h == audit['record_sha256'][p] == sha(p) for p,h in heldout['inputs'].items())
    assert heldout['metadata']['total_runs'] == 20 and heldout['metadata']['total_events'] == 1800
    assert len(heldout['per_run']) == 20
    for task in ('memory','addition'):
        rows = [r for r in heldout['per_run'] if r['task'] == task]
        assert sorted(r['seed'] for r in rows) == protocol['evaluation_seeds']
        assert all(r['n_events'] == 90 for r in rows)
        task_data = heldout['per_task'][task]
        assert task_data['n_seed_runs'] == 10 and task_data['n_events_per_run'] == 90
        for mode in ('phase','state','shuffled'):
            errors = [r['mean_squared_l2_coefficient_error'][mode] for r in rows]
            saved = task_data['per_run_error_summary'][mode]
            assert math.isclose(statistics.mean(errors), saved['mean'], rel_tol=1e-12, abs_tol=1e-12)
        comparison = task_data['paired_comparisons']['state_vs_phase']
        reductions = [r['relative_error_reduction_vs_phase_percent']['state'] for r in rows]
        saved = comparison['per_seed_relative_error_reduction_percent']
        for actual, key in ((statistics.mean(reductions),'mean'),(statistics.median(reductions),'median'),(min(reductions),'minimum'),(max(reductions),'maximum')):
            assert math.isclose(actual, saved[key], rel_tol=1e-12, abs_tol=1e-12)
        errors = task_data['per_run_error_summary']
        relative = 100.*(errors['phase']['mean']-errors['state']['mean'])/errors['phase']['mean']
        assert math.isclose(relative, comparison['relative_reduction_of_mean_error_percent'], rel_tol=1e-12, abs_tol=1e-12)
        assert comparison['seeds_with_lower_error'] == sum(r['mean_squared_l2_coefficient_error']['state'] < r['mean_squared_l2_coefficient_error']['phase'] for r in rows)


def heldout_section(heldout, decision):
    rows = []
    for task in ('memory','addition'):
        value = heldout['per_task'][task]
        errors = value['per_run_error_summary']
        comparison = value['paired_comparisons']['state_vs_phase']
        rows.append([TASKS[task],num(errors['phase']['mean'],6),num(errors['state']['mean'],6),
                     num(errors['shuffled']['mean'],6),num(comparison['relative_reduction_of_mean_error_percent'],2),
                     median_range(comparison['per_seed_relative_error_reduction_percent'],2),
                     f"{comparison['seeds_with_lower_error']}/{value['n_seed_runs']}"])
    table = md_table(['課題','Phase平均誤差','State平均誤差','Shuffled平均誤差','平均誤差から計算した低減率%','seed別低減率% 中央値 [範囲]','State低誤差seed数'],rows)
    return ('#### 凍結した予測器を未使用seedの教師軌道で調べる追加診断\n\n'
            '[事実・事後診断] CVとは別に、評価用の新しい10seed／課題から得たTeacherの20学習軌道、各90イベント、計1800イベントで、凍結済みPhase・State・Shuffledの係数予測を比較した。各予測器は同じ教師状態を入力とし、受理された教師係数、または棄却時の元配分を目標とする。10係数にわたる二乗差の和をrun内90イベントで平均し、seed間を等重みで集計した無次元誤差。計算はNumPy FP64で、追加のモデル学習・forward・backwardは行わない。\n\n'
            +table+'\n\n'
            'Stateは両課題とも10/10seedでPhaseより係数誤差が小さかった。「平均誤差から計算した低減率」と「seed別低減率の平均・中央値」は集計順序が違うため一致しない。表では両者を区別し、全seed別値を [heldout_prediction.json](heldout_prediction.json) に保存した。\n\n'
            '**この診断で再fit・正則化の再選択・新しいモデル選択・候補変更はしていない。** 評価前に固定した予測器をそのまま使用した。ただし測ったのはTeacherが進んだ軌道上の予測であり、State自身が進む軌道上で教師を再計算した誤差ではない。適用時の状態分布ずれ全体を測定したとはいえない。\n\n'
            '[推論] この教師軌道と候補集合では、段階だけの平均より有用な係数予測情報が状態特徴に含まれることを支持する。一方、係数誤差の低減は最終精度・損失・計算効率の改善を証明しない。これは新しい評価seedを使った**事後の記述的診断**であり、独立に事前登録した確認実験や独立最終Testではない。イベントを独立1800試行として検定せず、既存の主要判定 '+decision+' と判定規則を変更しない。')


def memory_ceiling_note(panels, primary):
    if all(panels['memory',m]['id']['minimum'] == panels['memory',m]['id']['maximum'] == 100. for m in MODES):
        assert primary[3]['sd'] == 0 and primary[3]['ci_lower'] == primary[3]['ci_upper'] == 0
        return ('**Memoryは全6方式・全10seedで512/512、正解率100%の天井に達した。** '
                'State−BPのt区間 [0, 0] は、観測した対応差がすべて0で標本標準偏差も0になったための機械的な計算結果である。'
                'この有限の共有評価例とseed群で精度差を識別できなかったという意味で、未知seed・別データでの不確かさが消えたわけでも、一般的な非劣性が保証されたわけでもない。')
    return None


def render_report():
    """Validate immutable inputs and render the complete report without writes."""
    needed = ('summary.json', 'audit.json', 'diagnostics.json', 'fitted.json',
              'protocol.json', 'evaluation_lock.json', 'counts.tsv', 'preflight.json',
              'METHODS_JA.md', 'README_REPRO.md', 'heldout_prediction.json', 'heldout_prediction.py')
    assert all(Path(p).is_file() for p in needed), 'Wait for completed audits and diagnostics'
    summary, audit, diagnostics, fitted, protocol = map(read, needed[:5])
    assert audit['status'] == 'PASS' and audit['runs'] == 128
    assert audit['final_validation_metrics_recomputed'] == 180
    assert audit['statistical_decision'] == summary['decision']
    assert diagnostics['observed_result_files'] == 128 and diagnostics['failures'] == []
    assert diagnostics['declared_collection_runs'] == 8 and diagnostics['declared_evaluation_runs'] == 120
    assert diagnostics['inputs'] == audit['record_sha256']
    assert diagnostics['protocol_sha256'] == audit['protocol_sha256'] == sha('protocol.json')
    assert diagnostics['fitted_sha256'] == audit['fitted_sha256'] == sha('fitted.json')
    assert audit['outputs_sha256']['summary.json'] == sha('summary.json')
    assert audit['outputs_sha256']['counts.tsv'] == sha('counts.tsv')
    assert all(sha(p) == h for p,h in protocol['sources'].items())
    assert all(sha(p) == h for p,h in audit['record_sha256'].items())
    heldout = read('heldout_prediction.json')
    verify_heldout(heldout, protocol, audit)
    with Path('counts.tsv').open() as handle:
        counts = list(csv.DictReader(handle, delimiter='\t'))
    assert len(counts) == 120
    count_lookup = {(r['task'], int(r['seed']), r['mode']):r for r in counts}
    panels = {(r['task'],r['mode']):r for r in summary['panels']}
    diag = {(r['stage'],r['task'],r['mode']):r for r in diagnostics['equally_weighted_run_summaries']}
    assert len(panels) == 12
    primary = summary['primary_contrasts']
    assert len(primary) == 4
    decision = summary['decision']
    costs = summary['costs']
    total = costs['total']
    assert total['main_optimizer_updates'] == 230400
    additional = costs['preflight']['optimizer_updates']
    assert additional == 16
    sections = []
    def add(text):
        sections.append(text.strip())

    add('# 状態依存の更新配分は残差学習を改善するか — 2026-12-08\n\n固定128試行の実行報告。元の残差なし経路総当たりとは別枠の、通常の残差接続を持つモデルの学習法改善実験。')
    add('## 1. 〈本論〉')
    verdict = {
        'PASS':'事前に固定した探索的な採用基準を通過した。ただし独立Testによる確認や時間効率の優位を意味しない。',
        'FAIL':'事前に固定した採用基準を満たさなかった。今回の方法・特徴・教師・予算に対する判定であり、状態依存更新の全方式が無効という証明ではない。',
        'UNCERTAIN':'事前に固定した採用基準に対して結論未確定。成功として採用しない。'
    }[decision]
    add(f"### 1.1 結論\n\n**状態依存配分の判定は {decision}。{verdict}** 教師収集8試行と、2課題・10対応seed・6方式の評価120試行をすべて1800更新まで実行した。主実験は230,400更新、強制棄却検査の16更新を加えて230,416更新。失敗・欠落・seed除外はなく、最終重み128個と最終評価180指標を監査した。\n\n[事実] StateのMod4 OOD平均はBPに対して **{num(primary[2]['mean'],2,True)}百分率点**、補正済み区間は **[{num(primary[2]['ci_lower'],2)}, {num(primary[2]['ci_upper'],2)}]**。Memoryは **{num(primary[3]['mean'],2,True)}百分率点**、区間 **[{num(primary[3]['ci_lower'],2)}, {num(primary[3]['ci_upper'],2)}]**。根拠：[summary.json](summary.json)、[counts.tsv](counts.tsv)、[audit.json](audit.json)。")
    if decision == 'FAIL':
        reasons = []
        for r in primary[:3]:
            if r['mean'] <= 0:
                reasons.append(f"Mod4 OODのState−{LABELS[r['second']]}平均差が{num(r['mean'],2,True)}百分率点で0以下")
        if primary[3]['mean'] <= -2:
            reasons.append(f"MemoryのState−BP平均差が{num(primary[3]['mean'],2,True)}百分率点で許容幅−2以下")
        add('FAILを決めた条件は、' + '、'.join(reasons) + '。この判定は「統計的に全比較で劣る」と同義ではない。区間と点推定を分けて読む。')
    add('### 1.2 今回どこを変えたか\n\n前回の平均・EMA再利用は通常BPを安定して上回らなかった。今回は、現在の損失、勾配、実際のAdamW提案から45個の特徴を取り、10パラメータブロックへの更新配分を予測した。単純な段階平均、状態と教師ラベルの対応を崩した対照、直接教師を再計算する方式を同時に比較した。\n\n前回の比率ラベルに対する−2から2のクリッピングをやめ、受理された正規化係数の補正そのものを教師ラベルにした。これは教師が使った値と学習する表現の不一致を減らす設計変更であり、性能差の原因を特定する単独アブレーションではない。教師頻度・seed・予測器も異なるため、前回との数値差をこの変更の効果とは断定できない。\n\n順伝播は全方式で同じ通常の残差接続。BP以外は二段の局所VJPを使い、ネットワーク全体をつなげた完全逆伝播で更新しない。ただし局所微分と出力部の微分は使う。残差接続そのものの削除・全接続最適化・完全な微分不要学習の実験ではない。根拠：[state_gain.py](state_gain.py)、[residual_feedback.py](residual_feedback.py)。')
    add(md_table(['方式','更新・配分','評価1 runのオンラインJVP方向数'],[
        ['BP','完全逆伝播＋AdamW。基準方式。','0'],
        ['Two','二段局所VJP＋AdamW。配分変更なし。','0'],
        ['Teacher','Twoの提案を20更新ごとにJVP／GGNで評価し、16回反復して配分を選ぶ。','900'],
        ['Phase','収集データから学習した、300更新ごとの6段階平均補正。','0'],
        ['State','段階平均に、45状態特徴から予測するリッジ回帰補正を加える。','0'],
        ['Shuffled','同じ更新番号の訓練seed間で教師ラベルを巡回移動し、同規模の回帰器を学習。','0']]))
    add('配分を試す4方式は、各run90イベントで元のAdamW提案と候補を同じ訓練バッチで比較する。候補CEが元提案より10⁻⁷を超えて低ければ受理し、そうでなければ保存した元提案後の重みを正確に復元する。AdamWのモーメント・カウンターは元の局所勾配によるものを維持する。各イベントにはガード用2順伝播と診断用2順伝播がある。')
    add('### 1.3 測定条件とデータ\n\n'+md_table(['項目','条件'],[
        ['CPU / 実行','Intel Xeon Platinum 8573C、可視論理CPU 9、CPU quotaは環境で未公開。4プロセス、各1スレッド、クロック未制御。'],
        ['数値backend','CPU、deterministic algorithms、FP32 math SDPA。GGN行列・回帰・係数はFP64。GPU／有料GPUを使用しない。'],
        ['実行版',f"Python {protocol['python']}、PyTorch {protocol['torch']}、NumPy {protocol['numpy']}。解析SciPy {importlib.metadata.version('scipy')}、作図Matplotlib {importlib.metadata.version('matplotlib')}。"],
        ['モデル','幅32、4 heads、attention/MLP交互の8 sublayers、17 tokens。推論backboneは全方式51,424パラメータ。'],
        ['最適化','バッチ16、1800更新、AdamW学習率0.001、30更新warmup、weight decay 0.01、global clip 1、foreach=False。'],
        ['教師収集','各課題4 seed：2026122100–2026122103。全8run、720教師イベント。収集runではvalidationを評価しない。'],
        ['最終比較','各課題10新seed：2026122200–2026122209。6方式で初期重み・訓練streamを対応させる。'],
        ['評価例','各課題ID 512例。Mod4 OOD 512例。ID seed 2026122230、OOD seed 2026122231。'],
        ['Memory','16ノードの生成サイクルで、指定した位置の次の値を1段検索する合成課題。'],
        ['Mod4','値の和を4で割った余り。訓練／IDは活動slot 1–4、OODは5–7。'],
        ['Test','独立最終Testは生成・評価していない。固定した探索的validation比較。']])+'\n\n根拠：[protocol.json](protocol.json)、[pilot.py](pilot.py)、[README_REPRO.md](README_REPRO.md)。特徴・係数・ガードの厳密な定義、変数表、単位確認、ノルム制約の完全な証明は [METHODS_JA.md](METHODS_JA.md) に記載する。')
    add('### 1.4 最終精度\n\n以下は10 seedの平均正解率（%）。各seedの評価分母は512。通常BPを含め、学習に失敗したseedも残している。\n\n'+md_table(['方式','Memory ID平均','Mod4 ID平均','Mod4 OOD平均'],[
        [LABELS[m],num(panels['memory',m]['id']['mean']),num(panels['addition',m]['id']['mean']),num(panels['addition',m]['ood']['mean'])] for m in MODES]))
    add('平均だけで分布を隠さないため、同じ正解率を**中央値 [最小, 最大]**でも示す。\n\n'+md_table(['方式','Memory ID','Mod4 ID','Mod4 OOD'],[
        [LABELS[m],median_range(panels['memory',m]['id']),median_range(panels['addition',m]['id']),median_range(panels['addition',m]['ood'])] for m in MODES]))
    if Path('results.png').is_file():
        add('![seed別精度と主要対応差](results.png)\n\n図の点は各seed、菱形は平均、箱は中央値と四分位範囲。右側の区間は以下の主要4比較の補正済み区間。')
    add('### 1.5 主要仮説の判定\n\n主要比較はMod4 OODのState−Phase、State−Shuffled、State−BP、およびMemoryのState−BPの4本に固定した。10対応seedの差から自由度9のt区間を計算し、Bonferroni補正により各98.75%、家族全体で名目95%とした。値は百分率点。\n\n'+md_table(['比較','平均差','中央値差','補正済み区間','勝 / 同 / 負'],[
        [f"{'Memory ID' if r['task']=='memory' else 'Mod4 OOD'}: State−{LABELS[r['second']]}",num(r['mean'],2,True),num(r['median'],2,True),f"[{num(r['ci_lower'])}, {num(r['ci_upper'])}]",f"{r['wins']} / {r['ties']} / {r['losses']}"] for r in primary]))
    ceiling = memory_ceiling_note(panels, primary)
    if ceiling is not None:
        add(ceiling)
    add(md_table(['H / T / D / C / U','内容'],[
        ['H：仮説','StateのMod4 OODが3対照を平均2百分率点超で上回り、MemoryがBPに対して許容差−2百分率点以内。'],
        ['T：検証','収集8＋評価120の全128runを1800更新まで実行。新しい対応seed10個、途中の良否で停止・除外しない。'],
        ['D：PASS','Mod4 OODの3平均差がすべて2超かつ補正区間下限が0超、Memoryの区間下限が−2超。真の改善幅2超を区間で証明する条件ではない。'],
        ['D：FAIL / UNCERTAIN','Mod4 OODの平均差に0以下がある、またはMemory平均差が−2以下ならFAIL。それ以外でPASSでなければUNCERTAIN。今回の採用基準であって普遍的不可能性の判定ではない。'],
        ['C：対立仮説','同一バッチへの適合、二段近似の方向不足、AdamW状態との不一致、特徴不足、適用後の状態分布ずれ、seed依存。'],
        ['U：不確かさ',f"対応差の標準誤差はsummaryに保存。区間の包含係数は{summary['primary_confidence']['critical']:.6f}。これは固定評価例に条件付けたseed変動であり、全誤差源を合成した標準不確かさではない。"]]))
    add('区間は10 seedという小標本の近似であり、分布の歪み・極端なseed・共有する有限評価例の影響を完全には扱わない。評価例の有限性をseed誤差と独立とみなして二重に合成していない。研究を繰り返してきたことによる選択の影響、2つの合成課題から他領域への外挿も残る。独立Testによる優位性・等価性・LLM規模での有効性は主張しない。')
    add('### 1.6 全seedの正解数\n\n各セルは512例中の正解数。Memory IDとMod4 OODを省略せず示す。Mod4 ID、損失、各runの時間を含む全120行は [counts.tsv](counts.tsv)。')
    for task,field,title in [('memory','id_correct','Memory ID'),('addition','ood_correct','Mod4 OOD')]:
        add('#### '+title+'\n\n'+md_table(['seed']+[LABELS[m] for m in MODES],[
            [s]+[count_lookup[task,s,m][field] for m in MODES] for s in protocol['evaluation_seeds']]))
    add('### 1.7 教師の配分は予測できたか\n\n教師は現在のAdamW提案から作る10ブロック方向の範囲だけを探索する。45状態特徴は教師の計算前に利用可能で、候補適用後損失・独立monitor・validation・Testは入力に含まれない。各訓練fold内で段階平均と標準化尺度を推定し、教師収集seedを丸ごと1つ除外する4-fold CVを使った。行単位の無作為分割は行わない。\n\n回帰の正則化候補は0.01、0.1、1、10。StateとShuffledは同じ候補・fold・真の除外seedラベルを使い、それぞれ最良の値を選ぶ。Shuffledは同じ更新番号の訓練seed間で10次元の教師ラベル全体を巡回移動し、時点ごとのラベル集合と段階平均を保存する。共通の学習段階の情報まで消す対照ではない。')
    cvrows = []
    for task in ('memory','addition'):
        f = fitted['models'][task]
        c = next(v for v in fitted['cv'][task] if v['alpha'] == f['alpha'])
        s = next(v for v in fitted['cv'][task] if v['alpha'] == f['shuffled_alpha'])
        phase_error = statistics.mean(v['phase'] for v in c['folds'])
        state_error = statistics.mean(v['state'] for v in c['folds'])
        shuffled_error = statistics.mean(v['shuffled'] for v in s['folds'])
        cvrows.append([TASKS[task],f['alpha'],f['shuffled_alpha'],num(phase_error,6),num(state_error,6),num(shuffled_error,6)])
    add('選択後の4-fold平均係数誤差を示す。射影後の正規化係数の二乗距離をイベント平均した無次元値で、低い方がよい。\n\n'+md_table(['課題','State正則化','Shuffled正則化','Phase誤差','State誤差','Shuffled誤差'],cvrows))
    add('**このCVは正則化選択にも使ったため、選択後の誤差には楽観的な偏りがあり、独立Test誤差ではない。** 正確なfold別値は [fitted.json](fitted.json)。係数予測が段階平均より良くても、それが最終精度や汎化を改善することは保証しない。収集時と予測器を使う学習軌道が異なること、元更新ノルムの小さいイベントも同じ重みで係数誤差に入ることに注意する。\n\nState予測器は課題ごとに450個の回帰係数と60個の段階補正値を持ち、加えて270個の特徴中心と45個の尺度を保存する。Shuffledも同規模。これは学習時だけ使う追加状態であり、推論backboneの51,424パラメータには含めない。追加コストを「無料の学習」として扱わない。')
    add(heldout_section(heldout, decision))
    add('### 1.8 同一バッチの改善は別バッチへ移るか\n\nmonitorは訓練分布から別RNGで新しく生成する16例の診断用バッチ。教師ラベル・回帰・採否・早期停止に使用しない。したがって採否とは分離した別バッチ評価になるが、将来の更新を先読みした評価でも、最終性能やOODの代理保証でもない。同一run内の90イベントは依存しており、独立した90試行とは数えない。\n\n各方式の学習軌道は異なるので、方式間の受理率は同じモデル状態での因果比較でもない。以下の改善・悪化閾値はCE差10⁻⁷。')
    gate_rows = []
    for task, mode in itertools_product(('memory','addition'),('teacher','phase','state','shuffled')):
        g = panels[task,mode]['guards']
        ds = diag['evaluation',task,mode]['overall']['statistics']
        conditional = ds['monitor_improvement_fraction_among_accepted']
        gate_rows.append([TASKS[task],LABELS[mode],f"{g['accepted']}/{g['events']}",
                          f"{g.get('accepted_monitor_improves',0)}/{g['accepted']}",
                          f"{g.get('accepted_monitor_worsens',0)}/{g['accepted']}",
                          median_range(conditional,1,100.)+f" (n={conditional['n']})"])
    add(md_table(['課題','方式','訓練バッチ受理','受理中monitor改善','受理中monitor悪化','seed別monitor改善率 中央値% [範囲]'],gate_rows))
    add('条件付き率は受理イベントがあるseedだけで定義し、そのseed数を併記した。集約した分子・分母は監査可能な記述値であり、イベントを独立として信頼区間を作っていない。採択してもmonitorで悪化した更新は、同一バッチのガードが汎化を保証しない具体的な反例になる。ただし、その一歩の悪化だけで最終精度への因果効果は特定できない。根拠：[diagnostics.json](diagnostics.json)。')
    add('### 1.9 状態のずれと方向集合の制約\n\n状態特徴は、収集データ由来の段階平均と尺度で標準化し、−5から5へクリップする。以下はStateの評価runで、標準化特徴が制限を超えた割合。1run内の45特徴・90イベントをまとめた比率を、10seed間で中央値・範囲として集計した。')
    drift_rows = []
    for task in ('memory','addition'):
        d = diag['evaluation',task,'state']['overall']['statistics']
        c = diag['collection',task,'teacher']['overall']['statistics']
        drift_rows.append([TASKS[task],median_range(c['clip_entry_fraction'],2,100.),median_range(d['clip_entry_fraction'],2,100.),median_range(d['clip_event_fraction'],2,100.)])
    add(md_table(['課題','収集teacher 特徴要素clip率%','評価State 特徴要素clip率%','評価State 1要素以上clipしたイベント率%'],drift_rows))
    accepted_diag = [r['overall'] for r in diagnostics['run_level'] if r['stage']=='evaluation']
    absolute = max(r['allocation']['positive_absolute_norm_excess']['maximum'] for r in accepted_diag)
    relative = max(r['allocation']['positive_relative_norm_excess']['maximum'] for r in accepted_diag)
    add(f"[推論] クリップ率や特徴分布の差は、収集時と適用時の状態が同じではないことを調べる診断になる。ただし、それだけで精度低下の原因は確定しない。詳細なphase別・特徴別値はdiagnosticsに保存した。\n\n[数学的事実] 各ブロックの候補は、そのブロックの元AdamW提案を実数倍する。全体の方向はブロック間の配分で変えられるが、各ブロック内部で新しい独立方向を作ることはできない。正の係数は向きを保ち、負なら反転、ゼロなら抑制する。この表現上の制約が今回の結果を引き起こしたという因果証明ではない。\n\n[数値的事実] 実数演算のノルム上限とFP32適用誤差を区別した。コードの絶対許容幅は2×10⁻⁵。評価イベントで観測された正の上乗せの最大値は絶対 **{absolute:.9g}**、元ノルムに対する相対値は **{relative:.9g}**。ゼロに近い更新に対して絶対許容幅を相対誤差保証と読み替えない。完全な証明と次元チェックは [METHODS_JA.md](METHODS_JA.md)。")
    add('### 1.10 計算コストと時間\n\n評価1runの時間を秒で、**中央値 [最小, 最大]**として示す。CPU・backend・バッチは第1.3節の条件。4プロセス同時実行で、クロックや同時実行の組合せは厳密には制御していない。')
    add(md_table(['課題','方式','更新処理 monitor込み 秒','更新処理 monitor差引 秒','run全体 wall 秒'],[
        [TASKS[t],LABELS[m],median_range(panels[t,m]['seconds_including_monitor'],3),median_range(panels[t,m]['seconds_excluding_monitor'],3),median_range(panels[t,m]['wall_seconds'],3)]
        for t,m in itertools_product(('memory','addition'),MODES)]))
    add('更新処理時間はガード・教師計算・特徴抽出・予測・monitorを含み、サンプル生成、通常validation、checkpoint I/Oを除く。wall時間はそれらを含むrun内計測。monitor差引値は同じrunで記録した診断時間を引いた会計値であり、monitorを除いて別実行した実測ではない。プロセス時間の和は、実験全体の実経過時間とも異なる。')
    count_columns = [('runs','run数'),('main_optimizer_updates','主更新'),('local_vjps','局所VJP'),('full_bp','完全BP'),('jvp_directions','JVP方向'),('guard_forwards','ガード順伝播'),('diagnostic_forwards','診断順伝播')]
    add(md_table(['区分']+[v for k,v in count_columns],[[name]+[f"{costs[key][k]:,}" for k,v in count_columns] for key,name in [('collection','教師収集'),('evaluation','最終比較'),('total','合計')]]))
    pf = costs['preflight']
    add(f"このほか、preflightで **{pf['optimizer_updates']}更新、局所VJP {pf['local_vjps']}、完全勾配呼出し{pf['full_bp_gradient_calls']}、JVP方向{pf['jvp_directions']}、ガード順伝播{pf['guard_forwards']}、棄却検証順伝播{pf['rejection_verification_forwards']}** を使用した。教師収集のrun内wall時間の和は **{costs['collection']['sum_worker_wall_seconds']:.3f}秒**、回帰fitは **{costs['fit_seconds']:.6f}秒**。監査用再fitの **{costs['audit_refit_seconds']:.6f}秒** は別計上。これらは予測器を作るための追加作業であり、予測時のJVPが0でも無料にはならない。\n\nJVP方向数の削減は全FLOPsや実時間の同率削減ではない。二段局所VJPのコスト、特徴抽出、追加forward、教師収集を含めた同一資源予算の比較は行っていない。正解率の判定から速度向上・GPU効率・推論圧縮を推定しない。")
    add('### 1.11 監査と残る不確かさ\n\n'+md_table(['検査','結果・範囲'],[
        ['保存重み','128/128のSHA256を確認。各runのraw記録もhash照合。'],
        ['データと初期値','28訓練stream、28monitor stream、14初期重みを再生成して一致。対応方式間の同一条件を確認。'],
        ['最終評価','120評価モデルから180個の最終ID/OOD指標を再計算し、正解数・分母・CEが完全一致。'],
        ['予測器',f"教師入力8ファイルから回帰・CVを再実行し、計測時間以外を完全再現。{audit['predictor_events_reproduced']:,}予測イベントの係数を凍結モデルから再現。"],
        ['採否と制約',f"全{audit['events_checked']:,}イベントで、採否・ラベル・phase・特徴範囲・係数ノルム・記録された更新ノルムを検査。教師{audit['teacher_events_checked']:,}イベントで二次目的履歴を検査。"],
        ['復元','8強制棄却ケースで、重みとAdamW状態が対照とビット単位一致。通常イベントは保存記録の不変条件を検査。'],
        ['検査していないもの','全中間重み・optimizer状態の完全replay、一般データのexact／semantic重複、FLOPs・GPU・大規模モデル、独立Test。']])+'\n\n記録された監査PASSは整合性検査の成功であり、研究仮説のPASSと別物。主実験の判定は '+decision+'。監査は全訓練ステップを再実行していない。標準化やguardに未来の損失を使わない設計はソースで確認し、独立monitorを診断専用としているが、これをあらゆる意味のデータ重複不存在の証明とはしない。')
    add('### 1.12 先行研究との関係\n\n以下は直接関係する一次研究。今回の実装は各論文の完全再現比較ではなく、新規手法であるとの主張もしない。\n\n'+md_table(['一次研究','今回との関係・限界'],[
        ['[L3RS: Narrowing the Focus: Learned Optimizers for Pretrained Models](https://arxiv.org/abs/2408.09310)','状態から層別更新の混合と大きさを学習する先行研究。状態依存の層別配分という発想自体の新規性を主張できない。'],
        ['[Highway-BP: Accelerated Training through Iterative Gradient Propagation Along the Residual Path](https://arxiv.org/abs/2501.17086)','残差経路に沿った勾配伝播と局所逆伝播の反復。今回の二段局所VJPに関連するが、本CPU実装の速度は別に測定する必要がある。'],
        ['[A Simple Guard for Learned Optimizers, ICML 2022](https://proceedings.mlr.press/v162/premont-schwarz22a.html) / [arXiv:2201.12426](https://arxiv.org/abs/2201.12426)','学習済み更新と既存更新の損失比較によるガード。滑らかさ・強凸性等を要する保証を、非凸Transformerと近似局所勾配に移植しない。有限ミニバッチの比較にも限界がある。']]))
    add('### 1.13 再現・保全\n\n基点コミットは [377ee3e71a9613112051f6c593f0837b8a862b56](https://github.com/Unjuno/residual-free-loop-transformer/commit/377ee3e71a9613112051f6c593f0837b8a862b56)。コードとプロトコルは実行前、回帰器は評価開始前にローカルで固定した。外部への事前登録ではない。既存の結果・元の経路総当たり・過去の失敗を変更していない。大型checkpointは完全archiveに保存し、公開Gitへは含めない。\n\n新しい空ディレクトリでの再現手順は [README_REPRO.md](README_REPRO.md)。今回の結果ディレクトリに再実行して上書きしない。中断した試行がある場合はログを保全し、未完了を完了扱いしない。今回の完了した128runに実行中ジョブはない。主要なファイルと入力固定は次のとおり。')
    add(md_table(['ファイル','SHA256'],[[name,sha(name)] for name in ('protocol.json','fitted.json','evaluation_lock.json','summary.json','audit.json','diagnostics.json','heldout_prediction.json','counts.tsv')]))
    add('この報告は保存済み集計から [make_report.py](make_report.py) で生成した。集計値の出典は各節のJSON／TSV、詳細な方法と証明は [METHODS_JA.md](METHODS_JA.md)。報告生成は追加学習・候補選択・既存記録の変更を行わない。')
    add('## 2. 〈応用・転用例〉\n\n'+md_table(['分野','今回の知見を使う場合'],[
        ['数値最適化','高価な教師が選ぶ方向係数を、安価な状態特徴で近似する。ただし係数誤差、実損失、一連の最適化結果を別々に評価する。'],
        ['制御理論','観測した状態から補正を出し、基準方式より良いかをguardで判定する。単一の観測バッチの改善を系全体の安定性と混同しない。'],
        ['メタ学習','過去の学習軌道から更新配分を学び、新seedの軌道で検証する。軌道単位の分割、選択に使ったCVの楽観偏り、適用後の分布ずれを扱う。']]))
    add('## 3. 〈次に考える問い〉\n\n**教師の係数を正確に予測できても最終性能が改善しないなら、予測器の観測情報、教師が評価する目的、候補方向の不足のうち、どれを変えるべきか。どの対照実験ならそれらを区別できるか。**\n\n次の3経路は条件付き仮説であり、この報告では実装・実行していない。\n\n1. **教師の同一バッチ改善が別バッチへ移らない場合**：別の訓練バッチ、または短い将来区間で教師を評価する。候補ごとの追加計算をすべて数え、単に多くの例を見せた対照と比較する。\n2. **教師は別バッチにも効くが予測器が失敗する場合**：今のノルム要約に加える方向・感度情報、または低頻度の教師再計算を固定した候補集合で比較する。大きい予測器を作るだけで解決すると仮定しない。\n3. **教師自体が通常BPへ届かない場合**：各ブロックに複数方向を用意する、あるいは必要な部分だけ局所伝播段数を増やす。配分変更のみの対照と、同じ実資源予算で比較する。\n\n原因の識別と候補選択を先に行い、有望な方式が固定された段階で新しいseed・未使用Testによる確認へ進む。今回の結果を見て同じTestを繰り返し使う手順は採らない。')
    add('## ERROR CHECK\n\n- 実験整合性の監査PASSと、仮説の'+decision+'を区別した。\n- 平均差とseed分布、区間、採用閾値を併記し、失敗seedを除外していない。\n- CVによる正則化選択後の誤差を独立評価と呼んでいない。\n- 局所VJPが残ること、教師が10ブロックの既存方向内だけを探索することを明記した。\n- 同一バッチのguardを汎化・収束・通常BPへの優位性の保証と表現していない。\n- ノルムの実数上の証明とFP32の絶対許容幅、観測された超過を区別した。\n- 教師収集・fit・monitor・preflightを計上し、JVP削減を速度向上に読み替えていない。\n- 独立Test、一般データ重複監査、未実行の3つの次段階を実施済みと表現していない。')
    add(f"## 〈50字超要約〉\n\n現在の状態から10ブロックへの更新配分を予測する方式を、教師収集8試行と新しい10seedによる120比較で検証した。採用判定は{decision}。係数予測の良さ、同一バッチの改善、別バッチへの転移、最終精度、実計算コストを分けて記録し、全重み・stream・最終評価を監査した。今回の結果から一般的優位性、新規性、GPU速度、独立Testでの汎化は主張しない。")
    document = '\n\n'.join(sections)+'\n'
    return document, decision


def main():
    target = Path('REPORT_JA.md')
    assert not target.exists(), 'Refusing to overwrite REPORT_JA.md'
    document, decision = render_report()
    with target.open('x') as handle:
        handle.write(document)
    print(json.dumps(dict(report=str(target),bytes=target.stat().st_size,sha256=sha(target),decision=decision),ensure_ascii=False))


def itertools_product(first, second):
    return ((a,b) for a in first for b in second)


if __name__ == '__main__':
    main()
