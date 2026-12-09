"""Render audited results without selection or new model evaluation."""
import json
import statistics
from pathlib import Path


def pct(x):
    return f'{x:.3f}'


def main():
    s = json.loads(Path('summary.json').read_text())
    t = json.loads(Path('timing.json').read_text())
    p = json.loads(Path('protocol.json').read_text())
    a = s['audit']
    assert a['passed'] and t['complete']
    mainstats = {r['mode']: r for r in s['stats'] if r['task']=='addition'}
    memstats = {r['mode']: r for r in s['stats'] if r['task']=='memory'}
    modes = p['modes']
    adaptive = ('adapt_010','adapt_003','hybrid_010')
    primary = {r['mode']:r for r in s['contrasts'] if r['primary']}
    diag = {(r['task'],r['mode']):r for r in s['diagnostics']}
    pf = json.loads(Path('preflight.json').read_text())
    counter = json.loads(Path('theory/linear_check.json').read_text())['counterexample']
    outcome = {}
    for m in adaptive:
        quality = primary[m]['quality_gate']
        efficiency = 'PASS' if t['timing_gate'][m]['all_four_le_090'] else 'FAIL'
        decision = 'FAIL' if 'FAIL' in (quality,efficiency) else 'PASS' if quality==efficiency=='PASS' else 'UNCERTAIN'
        outcome[m] = dict(quality=quality, efficiency=efficiency, adoption=decision,
                          quality_interval_pp=primary[m]['interval_pp'],
                          timing_four_state_ratios=t['timing_gate'][m]['four_state_median_paired_ratios'])
    Path('decisions.json').write_text(json.dumps(outcome,indent=2)+'\n')
    hybrid=primary['hybrid_010']; hlo,hhi=hybrid['interval_pp']
    ratios=t['timing_gate']['hybrid_010']['four_state_median_paired_ratios']
    text = ['# 残差経路の適応打切りと正確な補完 — 2026-12-09',
    '', '## 1. 〈本論〉', '',
    f"**実行事実:** 14条件・112試行、計{a['main_updates']:,}回の主学習更新を完了した。112重みと196件の最終評価を監査した。独立Testは生成していない。",
    'この研究は通常の残差forwardを保ち、学習時に使う逆方向の信号を近似・適応配分する検証である。元の19,714経路探索の完了を意味しない。',
    '', f"**主結果:** 正確な補完を組み込むhybrid_010はMod4 OOD平均{mainstats['hybrid_010']['ood_mean_percent']:.4f}%、BPは{mainstats['bp']['ood_mean_percent']:.4f}%。対応差{hybrid['mean_pp']:+.4f}pp、6シードすべてで上回った。ただし補正区間[{hlo:+.4f}, {hhi:+.4f}]ppは0を含み、優越性は未確認。−2ppの非劣性条件はPASS。固定勾配計時はBPの{min(ratios):.3f}–{max(ratios):.3f}倍（4状態それぞれの対応中央値）となり、速度条件と総合採用条件はFAILだった。",
    '【推論】少数の近似更新を正確な逆伝播と組み合わせる余地はあるが、毎回の反復と判定の費用が重い。精度の探索的改善を、そのまま計算効率の改善と扱うことはできない。',
    '', '### 1.1 先に固定した問いと判定', '',
    '- **H（仮説）:** 反復間の変化に応じた打切りにより、Mod4 OOD精度のBPとの差を−2ポイント以内に保ち、固定状態の勾配計算をBPより10%以上短縮できる。期限は今回の1,800更新・112試行の完了時点。',
    '- **T（最小検証）:** 14条件を新規Mod4 6シード、Memory 2シードで対応比較。全条件1,800更新、batch16。途中打切り・シード交換・条件削除なし。3つの適応方式を事前に主要比較へ指定。',
    '- **D（判定）:** 品質は3比較Bonferroni補正の同時95%区間を用い、下端が−2ppより大ならPASS、上端が−2pp未満ならFAIL、それ以外UNCERTAIN。計時は4固定状態それぞれで、BP時間比の対応7反復中央値が0.90以下ならPASS。それ以外FAIL。採用には両方のPASSが必要。採用PASSでも独立確認ではない。',
    '- **C（破れ方）:** 隣接反復差が残りの経路誤差を代表しない、学習後期ほど高次数が必要、閾値計算や重複VJPの費用が利益を上回る、誤差縮小と最終OOD改善が一致しない。',
    '- **U（不確かさ）:** シード数6/2、共通の512例評価集合、CPUクロック未固定、FP32、合成課題、実装固有費用。区間は固定評価集合に条件付けたシード差の標準誤差を用い、母集団データの不確かさとの合成は行っていない。',
    '', '| 主要方式 | 品質判定 | 計時判定 | 今回の採用判定 |', '|---|---|---|---|']
    for m in adaptive:
        o=outcome[m]; text.append(f"| {m} | {o['quality']} | {o['efficiency']} | {o['adoption']} |")
    text += ['', 'FAILは定めた採用条件の未達を指す。残差接続改善一般の不可能性、全環境での劣位、あらゆる適応法の否定を意味しない。',
    '', '### 1.2 測定条件', '',
    '| 項目 | 条件 |', '|---|---|',
    '| モデル | 幅32、attention/MLP交互8サブレイヤ、4 heads、17 tokens、51,424パラメータ、通常の局所残差、追加の長距離edgeなし |',
    '| 最適化 | AdamW、学習率0.001、30更新warmup、weight decay 0.01、全勾配norm clip 1、foreach=False |',
    '| 学習 | 1,800更新、batch16。同一task/seedで全方式の初期値・バッチ列を一致 |',
    '| シード | Mod4 2026122500–2026122505、Memory 2026122500–2026122501。学習RNGは700000+seed |',
    '| 評価 | ID seed2026122510、OOD seed2026122511、各512例。300更新ごと。Test未生成 |',
    '| 課題 | Mod4はactive slots 1–4個の和mod4を学習し、5–7個でOOD評価（値0も含む）。Memoryは16-node cycleの1-step lookup |',
    f"| 実行環境 | {p['cpu']}、Python{p['python']}、PyTorch{p['torch']}、NumPy{p['numpy']} |",
    f"| 並列・backend | 4 workers×1 thread、CPU FP32 math SDPA、norm集計FP64、決定的計算設定。可視CPU/affinity各{p['visible_cpus']}/{p['affinity']}、quota未公開、clock未固定・未測定 |",
    '| 比較予算 | 主学習の更新数・サンプル数は一致。演算量・実時間の一致はない。追加教師/校正バッチなし |',
    '', '### 1.3 実装した方式', '',
    '| 方式 | 動作 | 1更新の局所VJP呼出し数 |', '|---|---|---:|',
    '| bp | 通常の全グラフ逆伝播 | 0（全グラフBPを1回。局所呼出しと同等の費用ではない） |',
    '| local_exact | 独立局所グラフで入力随伴を後方に正確に伝え、その後パラメータ勾配を計算 | 18 |',
    '| k0–k8 | 非恒等残差枝の次数を0–8回まで固定。確定した下流VJPを再利用 | 10,18,25,31,36,40,43,45,46 |',
    '| adapt_010 / adapt_003 | 最小2回。隠れ状態随伴の隣接差比が0.10/0.03以下になれば停止。最大8回 | 選択次数による |',
    '| hybrid_010 | 最大4回まで同じ0.10判定。未達なら正確な下流随伴を起点に前半4層を逐次補完 | 閾値停止時25/31/36、補完時40 |',
    '', '固定次数条件では不要な停止比計算を省いた。適応条件では判定費用も計時した。補完は数学的に正確な逆伝播であり、「逆伝播なし」とは呼ばない。全方式ともforwardの値を変更しない。',
    '', '## 2. 結果', '',
    '精度は%で表示。平均に加えシード中央値と範囲を残す。Memoryは2シード、Mod4は6シード。標準誤差の単位はpercentage point（pp）。',
    '', '| 方式 | Memory平均 [最小,最大] | Mod4 ID平均 [最小,最大] | Mod4 OOD平均 | OOD中央値 [最小,最大] | 主学習時間中央値秒 [最小,最大] |',
    '|---|---:|---:|---:|---|---|']
    for m in modes:
        r=mainstats[m];lo,hi=r['ood_range_percent'];tl,th=r['training_seconds_range']
        mm=memstats[m];ml,mh=mm['id_range_percent'];il,ih=r['id_range_percent']
        text.append(f"| {m} | {pct(mm['id_mean_percent'])} [{pct(ml)}, {pct(mh)}] | {pct(r['id_mean_percent'])} [{pct(il)}, {pct(ih)}] | {pct(r['ood_mean_percent'])} | {pct(r['ood_median_percent'])} [{pct(lo)}, {pct(hi)}] | {r['training_seconds_median']:.3f} [{tl:.3f}, {th:.3f}] |")
    text += ['', '主学習時間は並行実行であり、勾配・判定・clip・AdamWを含む。データ生成/hash、通常評価、checkpoint IO、別途のBP診断を除く。これを制御された高速化ベンチマークとは扱わない。',
    '', '### 2.1 主要な対応差', '',
    'Mod4 OODで各シードの方式−BPを取る。3比較の各98.333…% t区間により家族として95%を目標とする。正規性・独立シードという近似に依存し、6標本では頑健性に限界がある。',
    '', '| 方式−BP | 平均差pp | 補正区間pp | 勝/同/負 | 標準不確かさpp | t係数 |',
    '|---|---:|---|---|---:|---:|']
    for m in adaptive:
        r=primary[m];lo,hi=r['interval_pp']
        text.append(f"| {m} | {r['mean_pp']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {r['wins']}/{r['ties']}/{r['losses']} | {r['standard_uncertainty_pp']:.4f} | {r['t_multiplier']:.6f} |")
    text += ['', '他の固定次数間比較は探索的であり、最大平均の条件を新たな成功例として確認したとは扱わない。全差分・未補正区間と各シードの正解数はsummary.json/counts.tsvに保持した。',
    '', '### 2.2 適応停止と実際の勾配誤差', '',
    '| 課題・方式 | 平均反復数 | 停止理由ごとの更新数 | 診断相対誤差中央値 [最小,最大] | 閾値停止診断の誤差>閾値 |',
    '|---|---:|---|---|---|']
    for task in ('addition','memory'):
        stats=mainstats if task=='addition' else memstats
        for m in adaptive:
            r=stats[m];d=diag[task,m];lo,hi=d['relative_error_range']
            text.append(f"| {task} / {m} | {r['rounds_mean']:.4f} | {r['stop_histogram']} | {d['relative_error_median']:.6g} [{lo:.6g}, {hi:.6g}] | {d['threshold_stop_gradient_error_exceeds_tolerance']}/{d['threshold_stop_diagnostics']} |")
    text += ['', '勾配診断は更新直前の実際の学習バッチを用い、clip前に真のBPと比較した。診断BPを更新や停止判断へ混ぜていない。300更新ごとの6観測なので、その間の安全性は保証しない。観測は同じ学習軌跡内で従属し、独立試行数には数えない。8回目の閾値成立は計算の節約にならないため、8回未満の停止件数はsummary.jsonで別集計する。',
    '特にMod4 hybridの36診断は全て正確な補完側だった。10,800更新中840回の早期停止に対する直接的な勾配精度診断はなく、表の0/0を成功率100%と読んではならない。残る9,960更新（92.22%）は正確な補完を使用した。',
    '', '### 2.3 他の学習・監査が停止した後の固定状態計時', '',
    '同じCPU、FP32 math SDPA、1 process×1 thread、batch16。Memory/Mod4×初期/1,800更新後のBP状態の4点。各方式2warmup、方式順を無作為化した7対応反復×5回。forward・勾配・停止判定を含み、optimizerを含まない。BP比は同じ反復の5回平均時間同士の比。表は比の7反復中央値 [最小,最大]。',
    '', '| 状態 | BPの1勾配中央値ms [最小,最大] | adapt_010/BP | adapt_003/BP | hybrid_010/BP |',
    '|---|---|---|---|---|']
    for state in t['states']:
        r=state['summary']['bp']['per_call_wall_seconds'];cells=[f"{state['task']} / {state['step']}",f"{1000*r['median']:.3f} [{1000*r['minimum']:.3f}, {1000*r['maximum']:.3f}]"]
        for m in adaptive:
            r=state['summary'][m]['paired_repeat_wall_ratio_summary'];cells.append(f"{r['median']:.3f} [{r['minimum']:.3f}, {r['maximum']:.3f}]")
        text.append('| '+' | '.join(cells)+' |')
    text += ['', 'クロック固定なし、無関係なhost負荷は排除できない。固定状態の勾配計時はend-to-end学習/GPU実装の性能ではない。元の論文の並列化条件も再現していない。',
    '', '### 2.4 後解析: 近似を使った時期', '',
    '【観測事実・結果を見た後の解析】Mod4 hybridの840回の早期停止は、全て更新21–278に集中し、全件4回反復だった。更新279–1,800の6シード計9,132更新は全て正確な補完。最初の300更新では6シード計1,800更新中840回（46.67%）が近似、以後の各300更新区間は0回である。各シードの件数・最初/最後・全適応条件の時間帯別集計はmechanism_profile.jsonに保存した。',
    '【推論】今回のhybridとBPの学習軌跡の相違は、初期の近似更新によって生じたと考えられる。これは初期更新の変更が汎化改善の原因だという検証でも、反復回数を増やすほど良いという証拠でもない。',
    '【未検証仮説】最初の一定期間だけ適応判定/4次近似を用い、その後は通常BPへ戻す方式なら、後半の重複した局所VJPを減らせる可能性がある。初期だけ固定4回、初期だけ適応、同数の無作為な近似更新、通常BPを新シードで比較し、学習時間を揃えて確認するのが次の候補。現在のシードで得た278という境界を独立な発見のように扱わない。この対照学習は未実行。',
    '', '![Audited results](results.png)',
    '', '## 3. 理論上わかったこと', '',
    '【証明済み・実数算術】局所随伴反復は厳密上三角作用素の有限展開であり、8層なら8回で正確となる。確定した下流部分をキャッシュでき、4回後の補完は先頭4層だけでよい。完全導出、全変数の意味・単位・定義域・型、誤差上界、単位チェックは[theory.md](theory/theory.md)に収録した。',
    f"【反例を実行】本実装と同じterminal除外の隣接差比が2回目で{counter['main_predicate_hidden_ratio_round2']:.12g}でも、真の入力勾配の相対誤差は{100*counter['relative_input_adjoint_error']:.6f}%となる3層線形残差ネットワークを構成した。したがって0.03/0.10の停止閾値を、そのまま勾配誤差保証と解釈することは誤りである。これは全ての実用例で失敗するとの主張ではない。",
    '【既知研究との関係】残差経路の次数分解・反復VJPはHighway-BPの既存領域である。今回の固定/適応/補完比較はこの小型モデル上の独自実験であり、新規アルゴリズムの発明を主張しない。適応TBPTTには期待値での幾何減衰等の仮定があり、今回の閾値に自動的には移らない。誤差上界には逆作用素の増幅または局所Jacobian上界が必要である。',
    '', '## 4. ERROR CHECK と費用', '',
    f"- {a['completed']}試行、{a['main_updates']:,}更新、{a['final_checkpoints_hash_verified']}最終重みhash、{a['final_metrics_recomputed']}最終評価、{a['step_stop_records_verified']:,}停止レコードを確認。8学習stream・6初期値を独立再生成した。",
    f"- BPとlocal_exact/k8の最終モデル比較{a['exact_control_pairs']}組中{a['exact_control_pairs_bitwise_equal']}組で全state tensorがビット一致。8回までの展開と正確な局所逆伝播が通常BPを再現することを、この全学習結果で確認した。",
    f"- 主学習のlocal VJPは{a['main_local_vjp_calls']:,}呼出し。内訳{a['main_counts']}。prefix_vjpsはinput_vjpsの内数。全グラフBP {a['main_counts']['full_bp']:,}回とは仕事量が違う。別途{a['diagnostic_bp_calls']}回の診断BP。",
    '- 数値preflightは初期/過去の学習済み×2課題で全次数のキャッシュ一致と正確な補完を検証。診断有無で更新・AdamW内部状態が一致する4対照を検証。',
    '- preflight初回は報告用dictのmodeキー重複により停止（学習更新0回）。失敗ソース/tracebackを保存。修正後のpreflightは8更新でPASS。その後固定次数条件の不要な比率計測を削除し、最終preflightを8更新で再実行してPASS。主学習前の計16optimizer更新、元状態を使用し直すので主学習には引き継がない。',
    '- 線形理論検査は54種類。定義をmainと揃えたterminal除外比を追記して同じ54種類を再実行。旧JSONも保存し、108独立ケースとは数えない。',
    '- 固定計時はwarmup112＋測定1,960＋別数値比較60＝2,132勾配計算、optimizer更新0。全モデルstate_dict・バッチ不変を確認した。',
    '- 監査は全201,600更新の再学習ではない。保存されていない更新直前状態の勾配を独立に再計算したとの主張はしない。中間BP snapshots 300/900はhash保存、initial/finalは値照合。完全/意味的なtrain-evaluation重複検査は未実施。',
    '', '## 5. 〈応用・転用例〉', '',
    '| 関連分野 | 今回の示唆と転用案 |', '|---|---|',
    '| 数値線形代数 | 反復差と解誤差を区別する。非正規な三角系では、固有値0でも途中の増幅が大きい。停止条件を逆作用素の大きさと結び付ける |',
    '| 制御理論 | フィードバック強度の小ささだけで閉ループ全体の誤差を判断しない。停止判断と正確な補完を別機能として評価する |',
    '| 統計的実験設計 | 共通乱数でシード差を対応付け、候補選択と独立確認を分ける。多数候補の最大値をそのまま改善証拠にしない |',
    '| 並列計算 | 演算数とクリティカルパス長、実時間を別々に測る。逐次CPUで局所VJPを増やすと層並列化の潜在利益は実現しない |',
    '', '## 6. 再現・ファイル構成', '',
    '元のcommon sourceは先行archive SHA256 647a5f575c0c9434c687ad23a4f67a2877e2f350554dfbeba8aec8f4b0b94f68 から取得。base commitはdfefa44936a995b23f079339541ed051f19225b4。全主学習source hashとprotocol hashを固定し、実験中に変更していない。外部機関への事前登録ではない。',
    'CPU PyTorch2.10.0+cpu、NumPy2.3.5、SciPy、Matplotlibを用意。適切なPython環境でOMP_NUM_THREADS=1、OPENBLAS_NUM_THREADS=1、MKL_NUM_THREADS=1を設定。新しい作業コピーで実行する。既存run/protocolを上書きしない。',
    '過去checkpointを参照するpreflightには先行archiveを../path_priorに展開する。mainソースはrelative pathsを前提とする。新規再実行では出力JSONとruns/snapshotsを含まないコピーを用意し、preflight.py → experiment.py --lock-only → experiment.py → audit.pyの順。その環境用に計時lockを作り直す場合は元lockを保持し、新しい実験として変更を記録する。',
    '今回の成果物にはruns/（全重み・全ステップ）、snapshots/（32BP状態）、protocol.json、preflight各版、training.log、audit/summary/counts、timing全ログ、theory/、図、sourceを含む。大きな重みはGitへ入れず別アーカイブに保持する。',
    '', '## 7. 一次資料', '',
    '1. Fagnou et al. Accelerated training through iterative gradient propagation along the residual path. ICLR2025. https://arxiv.org/abs/2501.17086 — 経路分解・有限回数での正確性・学習中の必要次数。',
    '2. Aicher, Foti, Fox. Adaptively Truncating Backpropagation Through Time to Control Gradient Bias. UAI/PMLR115,2020. https://proceedings.mlr.press/v115/aicher20a.html — 期待値での減衰を仮定した適応打切り。',
    '3. Ehrhardt & Roberts. Analyzing Inexact Hypergradients for Bilevel Learning. https://arxiv.org/abs/2301.04764 — 事後誤差上界を組む際の参照。強凸下位問題等の保証を本件へ直輸入しない。',
    '4. Prémont-Schwarz et al. A Simple Guard for Learned Optimizers. ICML2022. https://proceedings.mlr.press/v162/premont-schwarz22a.html — fallback枠組みの関連研究。今回の非凸AdamW/OOD保証を与える資料ではない。',
    '', '## 8. 〈次に考える問い〉', '',
    '停止判定のために必要な情報を、通常の逆伝播より安く得られるか。その条件を満たせない場合、同じ計算予算をどこへ使うべきか。',
    '', '## 〈50字超要約〉', '',
    '112試行を完了。正確な補完付きはMod4 OODでBPを6シード全て上回り平均+3.42ppだが、優越性の補正区間は0を含む。勾配計算時間は約2.90–3.46倍で採用条件未達。反復差による停止は誤差保証ではなく、早期近似の効果と判定費用を分ける必要がある。']
    text += ['', '## 付録: 完全導出と独立線形検査', '', '以下は設計時の独立理論検討の記録である。この付録内の提案は、本文の固定した主実験プロトコルを変更するものではない。', '', Path('theory/theory.md').read_text()]
    Path('REPORT_JA.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(outcome,indent=2))


if __name__ == '__main__':
    main()
