"""Presentation-only derivations from locked raw results; no selection changes."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]


def load(p):return json.loads((R/p).read_text())
def span(xs,dec=2):return f'{np.mean(xs):.{dec}f} [{min(xs):.{dec}f}, {max(xs):.{dec}f}]'
def interval(r):
    if r['interval'] is None:return '算出なし'
    return f"{r['mean']:+.4f} [{r['interval'][0]:+.4f}, {r['interval'][1]:+.4f}]"


def main():
    protocol=load('protocol.json');s=load('summary.json');screen=load('screen_summary.json')['rows'];audit=load('audit.json');tests=load('test_results.json');selection=load('selection_lock.json')
    assert audit['passed']
    selected=s['selection'];names=[selected['baseline'],selected['backward'],selected['forward']]
    label={names[0]:'調整済み通常BP',names[1]:'逆伝播側の選抜候補',names[2]:'順伝播側の選抜候補'}
    counts=[]
    for seed in protocol['confirm_seeds']:
        for name in names:
            key=f'{seed}_{name}_1800.pt';r=tests['models'][key]
            counts.append(dict(seed=seed,name=name,id_correct=r['test_id'][0],ood_correct=r['test_ood'][0],n=r['test_id'][1],id_ce=r['test_id'][2],ood_ce=r['test_ood'][2]))
    with (R/'counts.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(counts[0]),delimiter='\t');w.writeheader();w.writerows(counts)
    with (R/'screen_counts.tsv').open('w') as f:
        fields=['seed','name','family','id_correct','ood_correct','n','cpu_seconds','parameters']
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t');w.writeheader()
        for seed in protocol['screen_seeds']:
            for name,c in protocol['configurations'].items():
                r=load(f'screen/{seed}_{name}.json');fin=r['final']
                w.writerow(dict(seed=seed,name=name,family=c['family'],id_correct=fin['id'][0],ood_correct=fin['ood'][0],n=fin['id'][1],cpu_seconds=fin['cpu'],parameters=r['params']))

    # Display the whole prespecified finite grid, including poor and baseline cells.
    colors={'baseline':'#183b56','backward':'#2685a6','forward':'#d08236','reference':'#8462a0'}
    fig,ax=plt.subplots(figsize=(11,11))
    y=np.arange(len(screen));means=[r['ood_mean'] for r in screen]
    err=np.array([[r['ood_mean']-min(r['ood_values']) for r in screen],[max(r['ood_values'])-r['ood_mean'] for r in screen]])
    ax.barh(y,means,color=[colors[r['family']] for r in screen],alpha=.78)
    ax.errorbar(means,y,xerr=err,fmt='none',ecolor='#333333',elinewidth=.8,capsize=2)
    ax.set_yticks(y,[r['name'] for r in screen],fontsize=8);ax.invert_yaxis();ax.set_xlim(0,100)
    ax.set_xlabel('Validation OOD accuracy (%) | mean and min–max across 4 seeds')
    ax.set_title('32 fixed configurations, 128 completed training runs\nExploration only; selection uses fresh-seed confirmation next')
    ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(R/'screen_results.png',dpi=180);fig.savefig(R/'screen_results.pdf');plt.close(fig)

    fig,(a,b)=plt.subplots(1,2,figsize=(13,5),gridspec_kw={'width_ratios':[1,1.35]})
    for j,name in enumerate(names):
        values=s['arms'][name]['ood_values'];a.scatter([j]*10,values,s=30,color=['#183b56','#2685a6','#d08236'][j],alpha=.8)
        a.plot([j-.18,j+.18],[np.mean(values)]*2,color='black',lw=2)
    for i in range(10):a.plot(range(3),[s['arms'][name]['ood_values'][i] for name in names],color='#aaaaaa',lw=.6,alpha=.5,zorder=0)
    a.set_xticks(range(3),['Tuned BP',selected['backward'],selected['forward']],rotation=14,fontsize=8)
    a.set_ylim(0,100);a.set_ylabel('Locked Test OOD accuracy (%)');a.set_title('10 new paired seeds; every seed retained');a.grid(axis='y',alpha=.2)
    labels=[];j=0
    for family in ('backward','forward'):
        for endpoint in ('eq_ood','eq_id','ceiling_ood'):
            r=s['comparisons'][family+'_'+endpoint]
            if r['interval'] is not None:
                b.errorbar(r['mean'],j,xerr=[[r['mean']-r['interval'][0]],[r['interval'][1]-r['mean']]],fmt='o',color='#2685a6' if family=='backward' else '#d08236',capsize=4)
            labels.append(f'{family}: {endpoint} (n={r["n"]})');j+=1
    b.set_yticks(range(6),labels,fontsize=8);b.invert_yaxis();b.axvline(0,color='black',lw=1)
    b.set_xlabel('Candidate − tuned BP (percentage points)')
    b.set_title('Six prespecified comparisons\nBonferroni familywise 95% t intervals when n=10');b.grid(axis='x',alpha=.2)
    fig.tight_layout();fig.savefig(R/'confirmation.png',dpi=180);fig.savefig(R/'confirmation.pdf');plt.close(fig)

    lines=['# 残差信号フィルターの32条件探索と独立確認 — 2026-12-09 JST','',
           '## 1. 結論と主張範囲','']
    for fam in ('backward','forward'):
        x=s['adoption'][fam];c=s['comparisons'][fam+'_eq_ood']
        lines.append(f"- **{fam}: {x['name']}**。採用条件: **{'PASS' if x['adopt'] else 'FAIL（条件未達）'}**。同一更新数でのOOD差は {interval(c)} pp。優越性の区間判定は {x['quality_status']}。")
    lines += ['', '合成Mod4課題での限定的検証である。公開実データのSOTA、普遍的な学習改善、GPU/LLM高速化、機構の新規発明は達成・実証していない。条件未達は全ての規模・課題で無効という証明ではない。',
        '', '確認比較の通常BPは学習率0.0005、2候補は0.001である。調整済みの通常BPに勝てるかという実用的比較であり、確認段階では同じ学習率のBPを追加していない。したがって、成績差をフィルターの効果だけに因果分解できない。候補側の学習率との交互作用や最適値は未検証。探索予算も逆伝播24条件・順伝播4条件・BP3条件で同数ではない。これらは明記した有限探索の範囲である。',
        '', '実行したのは32条件×4探索シード=128試行と、選抜2候補＋調整BP×別10シード=30試行。合計158試行、主学習・BP延長合計302,400 optimizer更新。最終ソースに結び付けたpreflight4更新と、保存した最初のpreflight4更新を合わせて8更新。独立レビューは勾配評価2回、optimizer更新0回。元の19,714経路・3,000更新探索は進捗を変更していない。',
        '', '## 2. 反証可能な仮説と固定手順','',
        '|項目|事前に固定した内容|','|---|---|',
        '|H|残差の順伝播・逆伝播信号の安価な調整により、Mod4の未使用Testで調整BPを上回り、ID性能と計算費用を維持できる。|',
        '|T|探索4シード、32条件、各1,800更新。Validation各1,024例。逆伝播側と順伝播側から各1候補を固定。確認10新規シード、各1,800更新、BPのみ3,600まで継続。Testは全学習と比較checkpoint固定後に生成し、ID/OOD各2,048例。|',
        '|D|採用には同一更新数OOD平均差>2pp、補正OOD区間下端>0、ID下端>−2pp、全10シードで予算対応が可能、候補以上のCPU時間を使ったBPに対しても補正OOD下端>0、候補/BP CPU比中央値≤1.10を全て要求。|',
        '|C|学習率差で説明できる／初期介入が有害／有益な相殺信号を除去する／追加費用をBPに使った方が有利／探索シードへの選択過適合。|',
        '|U|固定Test集合に条件付けた10シードの標準誤差。6主比較の族95%Bonferroni対応t区間。CPU周波数・共有負荷・探索選択・有限Test・モデル規模差を単一の合成不確かさに押し込めない。系統誤差を含む総合u_cは推定していない。|',
        '', '外部事前登録ではなく、実行前にローカルのソース・選択・判定規則をSHA-256で固定した。探索後の選択ロック、確認後のTest/予算ロックを別に保存している。Testによる再選択は行っていない。',
        '', '## 3. 何を比較したか','',
        '|系統|条件数|処理|','|---|---:|---|',
        '|通常BP|3|学習率0.0005/0.001/0.002。既定BPからID平均が2ppを超えて落ちるものを除外し、OODで選択。|',
        '|枝入力の逆伝播係数|10|0/0.5/0.75/1.25/1.5、それぞれ初期300更新だけ／全期間。|',
        '|係数の線形移行|2|0.5から1へ、300または1,800更新で移行。|',
        '|固定半分マスク|4|層ごとに固定した16/32特徴、係数1または平方根2。初期のみ／全期間。後者は実測ノルム一致ではない。|',
        '|信号の選別|6|各トークン・各層で、経路間の成分積が大きい半分を選ぶ／恒等経路に逆向きの射影を除去／枝のノルムを恒等経路以下に制限。各初期のみ／全期間。|',
        '|全層強度の調整|2|8層の枝/恒等経路勾配ノルム比をEMAで集約し、次の更新の係数を0.5〜1.5で調整。|',
        '|順伝播係数|4|固定0.5/0.75、層別の学習可能スカラー（初期0）、特徴別の学習可能係数（初期0.1）。後2つは既存法に着想を得た対照で、原論文の完全再現ではない。|',
        '|過去手法の参考対照|1|初期300更新のみk4、以降通常BP。候補選抜の対象外。|',
        '', '逆伝播側の候補は同じ重みでforward出力が同じで、元の損失の厳密勾配を意図的に変更する。順伝播側の候補は関数そのものを変更する。両者を同一機構として扱わない。全て通常の逆伝播または局所VJPを使い、逆伝播不要の方式ではない。',
        '', '## 4. 探索結果（全32条件）','',
        '|条件|系統|ID平均 [最小,最大] %|OOD平均 [最小,最大] %|CPU中央値 [最小,最大] s|',
        '|---|---|---:|---:|---:|']
    for r in screen:
        lines.append(f"|{r['name']}|{r['family']}|{span(r['id_values'])}|{span(r['ood_values'])}|{r['cpu_median']:.3f} [{r['cpu_range'][0]:.3f}, {r['cpu_range'][1]:.3f}]|")
    lines += ['',f"選抜: 通常BP=`{selected['baseline']}`、逆伝播側=`{selected['backward']}`、順伝播側=`{selected['forward']}`。ID適格候補内でOOD平均、ID平均、名前の順に決める固定規則。探索の最大値は独立確認済みの性能ではない。",'',
        '![全探索](screen_results.png)','', '## 5. 新しい10シードでの固定Test','',
        '|方式|ID平均 [最小,最大] %|OOD平均 [最小,最大] %|CPU中央値 [最小,最大] s|対応CPU比中央値 [最小,最大]|パラメータ数|',
        '|---|---:|---:|---:|---:|---:|']
    for name in names:
        r=s['arms'][name]
        lines.append(f"|{label[name]} / {name}|{span(r['id_values'],4)}|{span(r['ood_values'],4)}|{r['cpu_median']:.3f} [{r['cpu_range'][0]:.3f}, {r['cpu_range'][1]:.3f}]|{r['cpu_ratio_median']:.4f} [{r['cpu_ratio_range'][0]:.4f}, {r['cpu_ratio_range'][1]:.4f}]|{r['params']}|")
    lines+=['','|候補/評価項目|平均差と補正区間 pp|勝/分/敗|n|標準誤差 pp|係数k|','|---|---:|---:|---:|---:|---:|']
    for family in ('backward','forward'):
        for endpoint in ('eq_ood','eq_id','ceiling_ood'):
            r=s['comparisons'][family+'_'+endpoint]
            lines.append(f"|{family}/{endpoint}|{interval(r)}|{r.get('wins','-')}/{r.get('ties','-')}/{r.get('losses','-')}|{r['n']}|{r.get('standard_error',float('nan')):.4f}|{r.get('coverage_factor',float('nan')):.5f}|")
    lines+=['','全10対が揃う主比較は99.1667%の対応t区間（6比較で族95%）。予算対応が10対未満なら、その行だけは未補正95%の探索的区間であり、採用条件を満たさない。10シードという小標本に対する正規近似の限界がある。同じTest集合を全シードで共有しているため、2048×10例を独立標本として数えていない。',
        '', '![独立確認](confirmation.png)','', '### 採用条件の内訳','', '```json',json.dumps(s['adoption'],ensure_ascii=False,indent=2),'```','',
        '### 全シードの正答数（分母2048）','', '|seed|方式|ID|OOD|','|---:|---|---:|---:|']
    for r in counts:lines.append(f"|{r['seed']}|{r['name']}|{r['id_correct']}|{r['ood_correct']}|")
    lines+=['','## 6. CPU予算を考慮した比較','',
        '候補が1,800更新に使ったprocess CPU時間に対し、BPの500〜3,600更新・100更新刻みから下側と上側のcheckpointを固定した。主比較は上側であり、BPに候補以上のCPU時間を与える。100更新刻みで上側へ丸めるため、同一時間の完全な一致ではない。所定範囲外の予算は外挿せず欠測として採用条件を落とす。CPU時間は周波数・キャッシュ・共有資源の影響を受けるため、隔離環境での速度測定ではない。',
        '', '|系統|seed|候補CPU s|BP下側更新|BP上側更新|BP上側CPU s|','|---|---:|---:|---:|---:|---:|']
    for m in s['matches']:
        lines.append(f"|{m['family']}|{m['seed']}|{m['budget']:.3f}|{m.get('floor_step','欠測')}|{m.get('ceiling_step','欠測')}|{m.get('ceiling_cpu',float('nan')):.3f}|")
    semantic=load('semantic_slice.json') if (R/'semantic_slice.json').exists() else None
    if semantic is not None:
        lines+=['','### 事後診断：値の組合せが既知か未知か','',
            '主判定を変更しない事後の記述的診断。固定した30最終モデルと同じOOD Testを、非ゼロの値が4個以下（訓練で既知の多重集合）965例と、5個以上（訓練の多重集合範囲外）1,083例に分けた。両群ともhopsの入力ビットはOODであり、順序付き入力が漏洩したという意味ではない。閾値4は訓練生成器の上限から決まり、予測結果に合わせて選んでいない。モデルの再学習・再選択は0回。',
            '', '|方式|既知の値の組合せ：平均 [最小,最大] %|未知の値の組合せ：平均 [最小,最大] %|','|---|---:|---:|']
        for name in names:
            q=semantic['summary'][name]
            lines.append(f"|{name}|{span(q['seen']['values'],4)}|{span(q['unseen']['values'],4)}|")
        lines+=['','この分割結果は追加の優越性検定や新しい採用基準ではない。平均OOD改善がどの部分から来るかを記述するもので、主判定の不確かさ、ID低下、CPU費用条件の未達を取り消さない。`semantic_slice_protocol.json`、全30モデルの整数カウント、予測配列を保存した。']
    lines+=['','## 7. 測定条件・費用・監査','',
        'CPU '+protocol['environment']['cpu']+'。クロックは未固定・未測定、可視CPU9、quotaは非公開。4worker×各1thread、CPU FP32、math SDPA、決定論的演算、batch16、幅32、8サブレイヤ、4head、17tokens。Python '+protocol['environment']['python']+'、PyTorch '+protocol['environment']['torch']+'、NumPy '+protocol['environment']['numpy']+'。AdamW、weight decay0.01、global clip1、warmup30、foreach=False。追加の学習ゲートもweight decay対象。',
        '', '時間にはデータ生成・hash・zero_grad・forward・勾配・フィルター/全層制御・clip・optimizerを含む。初期化、評価、checkpoint保存、ログappendを除く。job順序は段階ごとに固定乱数でシャッフルした。探索費用も全て保存・報告するが、候補1モデルの時間比に探索128試行を加算した値ではない。モデル/データ設定は同じシードごとに対応させ、成績の悪いシードを削除していない。',
        '', '|項目|実測/監査値|','|---|---:|',
        f"|探索壁時計 s|{load('screen/completion.json')['wall']:.3f}|",f"|確認壁時計 s|{load('confirm/completion.json')['wall']:.3f}|",f"|学習更新数|{audit['training_updates']}|",f"|checkpoint SHA検査|{audit['weights_sha_verified']}|",f"|Testモデル数|{audit['test_models']}|",f"|Test評価指標数|{audit['test_metrics']}|",f"|再生成した訓練例抽出数|{audit['draws_regenerated']}|",f"|独立訓練stream|{len(audit['streams'])}|",'',
        '完全なoptimizer軌跡を再学習して照合した監査ではなく、保存重み・Validation再評価・Test・各更新の入力hash・初期値・全件記録の監査。最終1,800更新とBP最終3,600更新にはoptimizer/RNG/controller状態も保存し、中間BP checkpointは重みとRNG/controller情報を保存する。',
        '', '### 入力重複と課題の意味的な範囲','',
        '```json',json.dumps({k:audit[k] for k in ['exact_train_eval_overlap','exact_eval_pair_overlap','eval_unique_ordered','train_unique_value_multisets','train_unique_multiset_hops','eval_multiset_train_seen_examples','eval_multiset_hops_train_seen_examples']},ensure_ascii=False,indent=2),'```','',
        '完全に同じ順序の入力とラベルの漏洩は上記のhashで検査した。さらに、16個の値0/1/2/3の個数だけを残す多重集合、およびそれにhopsを加えた表現の既知/未知も数えた。Mod4は並び順に依存しないため、順序付き入力が異なることだけでは未知の数学的問題への汎化を意味しない。このデータ構造の制約は、大規模言語理解への外挿を制限する。',
        '', '### 固定した識別情報','',f"- プロトコルSHA-256: `{hashlib.sha256((R/'protocol.json').read_bytes()).hexdigest()}`",f"- 選択ロックSHA-256: `{hashlib.sha256((R/'selection_lock.json').read_bytes()).hexdigest()}`",f"- TestロックSHA-256: `{audit['test_lock_sha256']}`",'',
        '## 8. 残差接続の解説と証明','']
    theory=(R/'notes'/'THEORY_JA.md')
    lines += [theory.read_text() if theory.exists() else '理論ノートは notes/THEORY_JA.md を参照。']
    cap_geometry=R/'notes'/'CAP_GEOMETRY_JA.md'
    if cap_geometry.exists():
        lines+=['','### 探索終了後の理論補足：局所的な方向整合とパラメータ更新','',cap_geometry.read_text()]
    lines += ['','## 9. 先行研究と次の判定段階','',
        '残差枝の逆方向微分を減衰する操作にはSGM（ICLR2020、arXiv:2002.05990）があり、forward/backwardで係数を分ける学習にはShake-Shake/ShakeDropがある。半分の信号を通す一般概念や初期限定介入も、それだけで新規発明とはいえない。今回の選抜結果はその訓練用途の限定評価である。詳細は notes/next_gain_literature.md と notes/LITERATURE_2026.md。',
        '', 'SOTAに近付くには、公開実データ、複数深さ、調整済みの既存方式、総探索予算を含む比較、別シード・未使用Test、推論/訓練の時間とメモリを揃えた検証が必要。AttnRes・mHC・Orthogonal Residual Updateの公表値と、この小型CPU合成課題の値を直接比較して勝利を主張することはできない。',
        '', '一次資料:',
        '- He et al., Deep Residual Learning for Image Recognition: https://arxiv.org/abs/1512.03385',
        '- Wu et al., Skip Connections Matter: https://arxiv.org/abs/2002.05990',
        '- Fagnou et al., Highway-BP: https://arxiv.org/abs/2501.17086',
        '- Liu et al., Dropout Reduces Underfitting: https://arxiv.org/abs/2303.01500',
        '- Oh et al., Orthogonal Residual Update: https://arxiv.org/abs/2505.11881',
        '- Xie et al., mHC: https://arxiv.org/abs/2512.24880',
        '- Kimi Team, Attention Residuals: https://arxiv.org/abs/2603.15031','',
        '## 10. 次に考える問い','',
        '**改善の価値を「同じ計算予算での精度」「同じ精度までの時間」「より深いモデルの安定性」のどれで最初に証明すべきか。今回の結果は、その選択にどの制約を与えるか。**',
        '', '## 11. 再現','', 'REPRODUCTION.md に新規作業コピーでの実行手順、依存条件、結果の上書き禁止、状態保存範囲を記載した。ソース・プロトコル・全158試行・Test・重み・失敗/監査記録をアーカイブに含む。']
    (R/'REPORT_JA.md').write_text('\n'.join(lines)+'\n')
    print('REPORT WRITTEN',len(lines),'blocks',flush=True)


if __name__=='__main__':main()
