#!/usr/bin/env python3
"""Generate a descriptive n=2 report from already completed, locked results.

This program never instantiates a model, samples examples, trains, evaluates a
model or selects candidates. Selected roles come exclusively from the immutable
Validation selection lock. The heatmap is ordered by topology, never Test score.
Matplotlib labels are English to avoid dependence on a Japanese font install.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASK_NAMES = {"memory": "Memory", "addition": "Mod4"}
ROLE_NAMES = {"primary": "全体の主候補", "secondary": "再訪・重複なし副候補",
              "serial": "固定直列基準", "residual": "残差あり対照"}
ROLE_ENGLISH = {"primary": "Primary", "secondary": "Secondary", "serial": "Serial", "residual": "Residual"}


def read_json(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, content):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def same_float(actual, expected, label):
    if not math.isfinite(float(actual)) or not math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-12):
        raise RuntimeError(f"CSV disagrees with its locked source: {label}")


def route_notation(stages):
    return " -> ".join("(" + "|".join(stage) + ")" for stage in stages)


def markdown_route(stages):
    return route_notation(stages).replace("|", " / ")


def role_ids(lock, task):
    primary = lock["selected_by_task"][task]
    rows = [("primary", primary["selected_job_id"])]
    secondary = lock.get("secondary_revisit_candidates", {}).get(task)
    if secondary and secondary.get("selected_job_id"):
        rows.append(("secondary", secondary["selected_job_id"]))
    rows.extend((("serial", primary["serial_baseline_job_id"]),
                 ("residual", primary["residual_control_job_id"])))
    return rows


def load_inputs(blocks, runs_dir, summary_path, diagnostic_path, progress_path):
    lock_path = ROOT / f"selection_lock_n{blocks}.json"
    lock = read_json(lock_path)
    digest = sha_file(lock_path)
    sidecar = Path(str(lock_path) + ".sha256").read_text().strip().split()
    if sidecar != [digest, lock_path.name]:
        raise RuntimeError("Selection lock SHA-256 sidecar mismatch")
    if lock["blocks"] != blocks or not lock["analysis_policy"]["no_reselection_after_test"]:
        raise RuntimeError("Unexpected selection stage or policy")
    for filename, expected in lock["source_sha256"].items():
        if sha_file(ROOT / filename) != expected:
            raise RuntimeError(f"Training source changed: {filename}")
    if sha_file(ROOT / "evaluate_locked.py") != lock["evaluation_source_sha256"]:
        raise RuntimeError("Evaluation source changed after selection")
    with summary_path.open(newline="") as source:
        csv_rows = list(csv.DictReader(source))
    csv_by_id = {row["job_id"]: row for row in csv_rows}
    entries = {entry["job_id"]: entry for entry in lock["jobs"]}
    if len(csv_rows) != len(csv_by_id) or set(csv_by_id) != set(entries):
        raise RuntimeError("Summary must contain exactly all locked candidates and controls")
    if blocks == 2 and len(entries) != 58:
        raise RuntimeError("n=2 report requires 56 candidate runs and two residual controls")
    records = {}
    input_hashes = {str(lock_path): digest, str(summary_path): sha_file(summary_path)}
    for job_id, entry in entries.items():
        row, job = csv_by_id[job_id], entry["job"]
        run = runs_dir.resolve() / job_id
        result_path, test_path = run / "result.json", run / "test_result.json"
        if sha_file(result_path) != entry["result_sha256"]:
            raise RuntimeError(f"Training result changed: {job_id}")
        result, test = read_json(result_path), read_json(test_path)
        if result["status"] != "completed" or result["completed_updates"] != 3000:
            raise RuntimeError("Only fully trained runs can enter this report")
        if (test["selection_lock_sha256"] != digest or test["job_id"] != job_id
                or test["checkpoint_sha256"] != entry["checkpoint_sha256"]
                or test["training_result_sha256"] != entry["result_sha256"]
                or test["evaluation_source_sha256"] != lock["evaluation_source_sha256"]
                or test["test_spec"] != lock["test_spec"]):
            raise RuntimeError(f"Test result does not belong to this selection lock: {job_id}")
        if sha_file(run / "test_predictions.npz") != test["predictions_sha256"]:
            raise RuntimeError(f"Test prediction archive changed: {job_id}")
        if row["selection_lock_sha256"] != digest or row["task"] != job["task"] or row["route_id"] != job["id"]:
            raise RuntimeError("CSV identity mismatch")
        if json.loads(row["stages"]) != job["stages"]:
            raise RuntimeError("CSV topology differs from the selection lock")
        for prefix, metric in (("train_probe", entry["train_probe_in_sample"]),
                               ("validation", entry["validation"]), ("test_id", test["id"])):
            same_float(row[prefix + "_accuracy"], metric["accuracy"], job_id + " " + prefix)
            same_float(row[prefix + "_loss"], metric["loss"], job_id + " " + prefix + " loss")
            if int(row[prefix + "_n"]) != metric["n"]:
                raise RuntimeError("CSV sample size mismatch")
        for key, bound in (("test_id_ci95_low", 0), ("test_id_ci95_high", 1)):
            same_float(row[key], test["id"]["accuracy_ci95_wilson"][bound], job_id + " CI")
        if test.get("ood") is not None:
            same_float(row["test_ood_accuracy"], test["ood"]["accuracy"], job_id + " OOD")
            same_float(row["test_ood_loss"], test["ood"]["loss"], job_id + " OOD loss")
        records[job_id] = {"job": job, "entry": entry, "training": result,
                           "test": test, "run_dir": str(run)}
        input_hashes[str(test_path)] = sha_file(test_path)
    diagnostic = read_json(diagnostic_path) if diagnostic_path.exists() else None
    if diagnostic is not None:
        if (diagnostic["status"] != "completed" or diagnostic["test_data_used"]
                or diagnostic["optimizer_updates"] != 0
                or diagnostic["training_source_sha256"] != lock["source_sha256"]):
            raise RuntimeError("Unexpected diagnostic state/source")
        for item in diagnostic["jobs"]:
            record = records[item["job_id"]]
            if item["measurements"]["trained"]["parameter_sha256"] != record["entry"]["final_parameter_sha256"]:
                raise RuntimeError("Diagnostic refers to different trained parameters")
        input_hashes[str(diagnostic_path)] = sha_file(diagnostic_path)
    progress = read_json(progress_path) if progress_path.exists() else None
    if progress is not None:
        stage = progress["by_blocks"][str(blocks)]
        if stage["discovery"]["completed"] != 56 or stage["control"]["completed"] != 2:
            raise RuntimeError("progress.json is stale; run make_progress.py before this n=2 report")
        input_hashes[str(progress_path)] = sha_file(progress_path)
    return lock, records, diagnostic, progress, input_hashes


def descriptive_groups(records):
    output = {}
    for task in TASK_NAMES:
        candidates = [record for record in records.values()
                      if record["job"]["task"] == task and record["job"]["scope"] == "discovery"]
        task_groups = {}
        for field in ("has_path_revisit", "duplicate_branch", "min_serial_depth"):
            groups = defaultdict(list)
            for record in candidates:
                groups[str(record["job"][field])].append(record)
            task_groups[field] = {}
            for value, group in sorted(groups.items()):
                task_groups[field][value] = {
                    "candidate_count": len(group),
                    "train_probe_ge95_count": sum(r["entry"]["train_probe_in_sample"]["accuracy"] >= .95 for r in group),
                    "validation_ge95_count": sum(r["entry"]["validation"]["accuracy"] >= .95 for r in group),
                    "test_id_ge95_count": sum(r["test"]["id"]["accuracy"] >= .95 for r in group),
                    "test_id_accuracy_median": statistics.median(r["test"]["id"]["accuracy"] for r in group),
                    "role": "descriptive overlapping subgroup; no multiplicity-adjusted inference",
                }
        output[task] = {"candidate_count": len(candidates),
                        "test_id_ge95_count": sum(r["test"]["id"]["accuracy"] >= .95 for r in candidates),
                        "classifications": task_groups}
    return output


def selected_table(lock, records):
    rows = []
    for task in TASK_NAMES:
        ids = dict(role_ids(lock, task))
        serial_acc = records[ids["serial"]]["test"]["id"]["accuracy"]
        residual_acc = records[ids["residual"]]["test"]["id"]["accuracy"]
        for role, job_id in role_ids(lock, task):
            record = records[job_id]
            entry, test, job = record["entry"], record["test"], record["job"]
            rows.append({
                "task": task, "role": role, "job_id": job_id, "route_id": job["id"],
                "stages": job["stages"], "notation": route_notation(job["stages"]),
                "has_path_revisit": job["has_path_revisit"], "duplicate_branch": job["duplicate_branch"],
                "min_serial_depth": job["min_serial_depth"], "max_serial_depth": job["max_serial_depth"],
                "residual_control": job["residual_control"], "parameters": entry["parameters"],
                "train_probe": entry["train_probe_in_sample"], "validation": entry["validation"],
                "test_id": test["id"], "test_ood": test.get("ood"),
                "test_difference_vs_serial_percentage_points": 100 * (test["id"]["accuracy"] - serial_acc),
                "test_difference_vs_residual_percentage_points": 100 * (test["id"]["accuracy"] - residual_acc),
                "descriptive_test_accuracy_ge95": test["id"]["accuracy"] >= .95,
                "status": "EXPLORATORY_SINGLE_SEED_NOT_CONFIRMATORY_PASS",
            })
    return rows


def make_heatmap(records, output):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by_route = defaultdict(dict)
    for record in records.values():
        by_route[record["job"]["id"]][record["job"]["task"]] = record
    ordered = sorted(by_route, key=lambda ident: (
        by_route[ident]["memory"]["job"]["max_serial_depth"],
        by_route[ident]["memory"]["job"]["min_serial_depth"], ident))
    values, labels = [], []
    for ident in ordered:
        job = by_route[ident]["memory"]["job"]
        flags = ("V" if job["has_path_revisit"] else "-") + ("D" if job["duplicate_branch"] else "-")
        control = " CONTROL" if job["residual_control"] else ""
        labels.append(f"{route_notation(job['stages'])}  [{flags}]  d={job['min_serial_depth']}-{job['max_serial_depth']}{control}")
        row = []
        for task in TASK_NAMES:
            record = by_route[ident][task]
            row.extend((100 * record["entry"]["train_probe_in_sample"]["accuracy"],
                        100 * record["entry"]["validation"]["accuracy"],
                        100 * record["test"]["id"]["accuracy"]))
        values.append(row)
    array = np.asarray(values)
    fig, axis = plt.subplots(figsize=(12.8, 14.5))
    picture = axis.imshow(array, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    axis.set_yticks(range(len(labels)), labels, fontsize=9)
    axis.set_xticks(range(6), ["Memory\nTrain probe", "Memory\nValidation", "Memory\nTest ID",
                              "Mod4\nTrain probe", "Mod4\nValidation", "Mod4\nTest ID"], fontsize=10)
    axis.xaxis.tick_top()
    axis.tick_params(length=0)
    for y in range(len(labels)):
        for x in range(6):
            axis.text(x, y, f"{array[y, x]:.1f}", ha="center", va="center", fontsize=9,
                      color="white" if array[y, x] < 55 else "black")
        if by_route[ordered[y]]["memory"]["job"]["residual_control"]:
            axis.get_yticklabels()[y].set_color("#ac260f")
            axis.get_yticklabels()[y].set_fontweight("bold")
    axis.axvline(2.5, color="white", linewidth=2.5)
    axis.set_title("Residual-free route search: all 28 candidates + 1 residual control\n"
                   "One discovery seed (6100); 3,000 updates; order: max depth, min depth, route ID",
                   fontsize=13, pad=48)
    colorbar = fig.colorbar(picture, ax=axis, fraction=.035, pad=.025)
    colorbar.set_label("Accuracy (%)", fontsize=10)
    fig.text(.02, .022, "V = a root-to-output path revisits a physical block; D = duplicate branch within a stage.\n"
             "d = minimum-maximum serial block depth. Parentheses are stages; | is mean fusion; -> is stage succession.\n"
             "All candidates use 2 physical blocks and 4 total calls. Rows are never sorted or selected by Test scores.", fontsize=9)
    fig.subplots_adjust(left=.43, right=.93, top=.88, bottom=.085)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)
    return {"path": str(output.resolve()), "row_order_route_ids": ordered,
            "ordering": ["max_serial_depth", "min_serial_depth", "route_id"], "rows": len(ordered),
            "columns": ["memory_train_probe", "memory_validation", "memory_test_id",
                        "addition_train_probe", "addition_validation", "addition_test_id"]}


def make_curves(lock, records, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    used = []
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    for row_index, task in enumerate(TASK_NAMES):
        groups = defaultdict(list)
        for role, job_id in role_ids(lock, task):
            groups[job_id].append(role)
        for color, (job_id, roles) in zip(colors, groups.items()):
            path = Path(records[job_id]["run_dir"]) / "training.jsonl"
            if not path.exists():
                continue
            logs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if not logs:
                continue
            label = "/".join(ROLE_ENGLISH[role] for role in roles)
            steps = [item["step"] for item in logs]
            axes[row_index, 0].plot(steps, [item["online_preupdate_batch_loss"] for item in logs],
                                    marker="o", markersize=3, color=color, label=label)
            axes[row_index, 1].plot(steps, [100 * item["validation_postupdate"]["accuracy"] for item in logs],
                                    marker="o", markersize=3, color=color, label=label + " val")
            axes[row_index, 1].plot(steps, [100 * item["train_probe_postupdate"]["accuracy"] for item in logs],
                                    linestyle="--", color=color, alpha=.75, label=label + " train probe")
            used.append(job_id)
        for column in range(2):
            axes[row_index, column].set_xlabel("Optimizer update")
            axes[row_index, column].grid(alpha=.2)
            axes[row_index, column].legend(fontsize=7, loc="best")
        axes[row_index, 0].set_title(TASK_NAMES[task] + ": online batch loss (batch=32)")
        axes[row_index, 0].set_ylabel("Cross-entropy (natural logarithm)")
        axes[row_index, 0].set_ylim(bottom=0)
        axes[row_index, 1].set_title(TASK_NAMES[task] + ": fixed probe / validation subsets")
        axes[row_index, 1].set_ylabel("Accuracy (%)")
        axes[row_index, 1].set_ylim(-2, 102)
    fig.suptitle("Validation-locked candidates and controls; seed 6100; no Test curves\n"
                 "Curve subsets: Memory 64 examples; Mod4 up to 64 per count. Tables use full evaluation sets.", fontsize=11)
    if used:
        fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)
    return {"generated": bool(used), "path": str(output.resolve()) if used else None,
            "job_ids": used, "selection": "roles from the Validation lock only",
            "warning": "Online loss is one fresh pre-update batch; accuracy curves use fixed evaluation subsets, not the full Train/Validation table."}


def runtime_summary(records):
    values = [record["training"]["training_seconds"] for record in records.values()]
    devices, clocks, versions, batches, parameter_counts = set(), [], set(), set(), set()
    for record in records.values():
        hw = record["training"]["hardware"]
        devices.add(hw["cpu_model"])
        if hw.get("reported_clock_mhz_range"):
            clocks.extend(hw["reported_clock_mhz_range"])
        versions.add((hw["python"], hw["torch"], hw["numpy"]))
        batches.add(hw["batch"])
        parameter_counts.add(record["entry"]["parameters"])
    return {"runs": len(values), "training_seconds_median": statistics.median(values),
            "training_seconds_range": [min(values), max(values)],
            "cpu_models": sorted(devices), "reported_clock_mhz_range": [min(clocks), max(clocks)] if clocks else None,
            "batch_sizes": sorted(batches), "parameter_counts": sorted(parameter_counts),
            "runtime_versions_python_torch_numpy": sorted(versions),
            "torch_threads_per_worker": 1, "device": "cpu", "dtype": "float32",
            "time_scope": "Per-run recorded training segments, including periodic logging/evaluation; not total queue wall time or a GPU-speed benchmark.",
            "parallel_speedup_measured": False}


def percent(value):
    return f"{100 * value:.2f}%"


def metric_ci(metric):
    interval = metric["accuracy_ci95_wilson"]
    return f"{percent(metric['accuracy'])} [{100 * interval[0]:.2f}, {100 * interval[1]:.2f}]"


def diagnostic_digest(diagnostic):
    if diagnostic is None:
        return {"available": False, "reason": "diagnostics_n2.json がないため、機構診断はこの報告から明示的に省略。"}
    rows = []
    for item in diagnostic["jobs"]:
        initial, trained = item["measurements"]["initial"], item["measurements"]["trained"]
        ig, tg = initial["actual_loss_gradients"], trained["actual_loss_gradients"]
        interventions = trained["branch_ablations"]["interventions"]
        drops = [record["accuracy_change_percentage_points"] for record in interventions
                 if record["intervention"] == "drop_one_branch_and_remean"]
        swap = trained["query_swap"]
        rows.append({"job_id": item["job_id"], "task": item["job"]["task"],
                     "stages": item["job"]["stages"], "roles": item["roles"],
                     "initial_query_CE_gradient_l2": ig["dmean_CE_dencoded_query_l2"],
                     "trained_query_CE_gradient_l2": tg["dmean_CE_dencoded_query_l2"],
                     "initial_all_encoded_CE_gradient_l2": ig["dmean_CE_dencoded_all_l2"],
                     "trained_all_encoded_CE_gradient_l2": tg["dmean_CE_dencoded_all_l2"],
                     "trained_diagnostic_accuracy": trained["prediction_metrics"]["accuracy"],
                     "query_swap_prediction_changed_fraction": swap.get("prediction_changed_fraction"),
                     "drop_branch_accuracy_change_pp_range": [min(drops), max(drops)] if drops else None,
                     "trained_final_stage_effective_rank_median": tg["states"][-1]["graph_centered_effective_rank_per_example"]["median"]})
    return {"available": True, "diagnostic_seed": diagnostic["diagnostic_seed"],
            "examples_per_task": diagnostic["examples_per_task"],
            "example_microbatch_size": diagnostic.get("example_microbatch_size"),
            "numerical_equivalence_caveat": diagnostic.get("numerical_equivalence_caveat"),
            "rows": rows,
            "interpretation": "Actual batch-mean CE gradients, not unit-seed VJPs. Magnitude depends on loss/confidence. Branch interventions also change mixture weights and computation."}


def make_markdown(analysis, path):
    rows, runtime, groups = analysis["selected_results"], analysis["runtime"], analysis["descriptive_groups"]
    lines = ["# 残差なし経路探索：2ブロック全28経路の実測報告", "",
             "## 1. 〈本論〉— 完了範囲と読み方", "",
             "物理ブロック2個を各2回使う28経路について、MemoryとMod4の2課題を各3,000更新学習した。"
             "残差なし候補56実行と残差あり対照2実行を掲載する。すべて探索seed 6100の結果である。",
             "候補選抜にはValidationだけを使用し、選抜lockの作成後にTestを評価した。"
             "この報告はTestによる再選択を行わず、表の役割と図の並び順も変更しない。", ""]
    progress = analysis["progress_snapshot"]
    if progress is None:
        lines += ["**全探索の進捗は不明：progress.jsonがない。** この報告から19,714経路の総当たり完了を主張できない。", ""]
    else:
        lines += [f"列挙済みは{progress['all_enumerated_topologies']:,}経路。全{progress['all_discovery_jobs']:,}候補ジョブのうち、"
                  f"完了{progress['completed_discovery_jobs']:,}、未完了{progress['pending_discovery_jobs']:,}。"
                  f"対照は{progress['completed_control_jobs']:,}/{progress['all_control_jobs']:,}完了。", "",
                  "| 物理ブロック数 | 候補ジョブ予定 | 完了 | 数値失敗 | 保留 |", "|---:|---:|---:|---:|---:|"]
        for n, info in progress["by_blocks"].items():
            detail = info["discovery"]
            lines.append(f"| {n} | {detail['planned']:,} | {detail['completed']:,} | {detail['numerical_failure']:,} | {detail['pending']:,} |")
        lines += ["", "プロセスの中断・基盤障害は、完了した性能実験や数値的学習失敗とは別に扱う。", ""]
    lines += ["## 2. 測定条件と評価集合", "",
              f"CPU：{'; '.join(runtime['cpu_models'])}。報告されたクロック範囲：{runtime['reported_clock_mhz_range']} MHz。"
              f"学習batch：{runtime['batch_sizes']}、FP32、worker当たりTorch 1 thread。"
              f"パラメータ数：{runtime['parameter_counts']}。",
              "dim 64、4 heads、MLP 256、AdamW、学習率0.001、warmup 100、勾配clip 1.0、dropoutなし。"
              "候補にはAttention・MLP・stage間の残差と入力再注入がない。分岐は全変換済み出力だけを平均する。"
              "残差あり対照はjob.residual_control=Trueがconfig.variantや共通protocolの残差なし表記より優先する。",
              f"実行単位で記録された学習時間は中央値{runtime['training_seconds_median']:.2f}秒、"
              f"範囲{runtime['training_seconds_range'][0]:.2f}–{runtime['training_seconds_range'][1]:.2f}秒。"
              "これは評価ログを含む各実行の記録時間で、全キューの経過時間や並列化の速度向上ではない。", "",
              "| 集合 | 内容 | 主な用途 |", "|---|---|---|",
              "| Train probe | 実際に学習した最初の32 batch＝1,024例を再評価 | in-sample性能。全学習データの平均ではない |",
              "| Validation | 独立2,048例。Mod4は加数1～4を均等化 | 候補選抜・固定順位 |",
              "| Test ID | 独立4,096例。Mod4は加数ごとに1,024例 | 選抜後の評価 |",
              "| Test OOD | Mod4の未学習加数5・6・7を各1,024例 | 分布変化の探索的評価 |", "",
              "Memoryは16ノードの置換グラフから1-hop先を読む課題。Mod4は値の合計の剰余を答える課題で、"
              "繰り上がり計算や長い逐次推論の検証ではない。Mod4は16出力を維持するが正解ラベルは4種類。", "",
              "## 3. 全28経路と対照の一覧図", "",
              "![All route accuracies](routes_n2_accuracy.png)", "",
              "行は最大直列深さ、最小直列深さ、route IDの順。Vは経路内での物理ブロック再訪、"
              "Dはstage内の同一branch重複を表す。dは最短・最長の直列ブロック数。"
              "4回のブロック呼び出しがあっても、各信号が4回直列に変換されるとは限らない。", "",
              "## 4. Validationで固定した候補と比較対照", "",
              "Testの角括弧は、学習済みの1モデルを固定したときの標本による95% Wilson区間（%）。"
              "seed間の不確かさではない。Mod4の均等割付を一括した区間は近似である。"
              "同じjobが複数の役割に入る場合、同じ実測値を再掲しており独立反復ではない。", ""]
    for task in TASK_NAMES:
        lines += [f"### {TASK_NAMES[task]}", "",
                  "| 役割 | 経路 | Train probe | Validation | Test ID [95%区間] | CE損失 Train / Val / Test |",
                  "|---|---|---:|---:|---|---|"]
        for row in [item for item in rows if item["task"] == task]:
            lines.append(f"| {ROLE_NAMES[row['role']]} | {markdown_route(row['stages'])} | {percent(row['train_probe']['accuracy'])} | "
                         f"{percent(row['validation']['accuracy'])} | {metric_ci(row['test_id'])} | "
                         f"{row['train_probe']['loss']:.5g} / {row['validation']['loss']:.5g} / {row['test_id']['loss']:.5g} |")
        primary = next(item for item in rows if item["task"] == task and item["role"] == "primary")
        lines += ["", f"主候補のTest差は固定直列基準に対して{primary['test_difference_vs_serial_percentage_points']:+.2f}ポイント、"
                  f"残差あり対照に対して{primary['test_difference_vs_residual_percentage_points']:+.2f}ポイント。"
                  "差の信頼区間やseed間の有意差検定はここでは算出していない。"]
        if not primary["has_path_revisit"]:
            lines.append("この主候補には経路内再訪がない。その成績だけから、ループが必要だったという結論は出せない。")
        if primary["duplicate_branch"]:
            lines.append("この主候補には同一branch重複がある。反復呼び出し回数と実効的な処理の深さを分けて解釈する必要がある。")
        lines.append("")
        if task == "addition":
            lines += ["| 役割 | OOD加数5～7の正解率 [95%区間] | OOD CE損失 |",
                      "|---|---|---:|"]
            for row in [item for item in rows if item["task"] == task]:
                if row["test_ood"]:
                    lines.append(f"| {ROLE_NAMES[row['role']]} | {metric_ci(row['test_ood'])} | {row['test_ood']['loss']:.5g} |")
            lines.append("")
    lines += ["## 5. 構造分類ごとの記述的集計", "",
              "95%は正解率の点推定に置いた記述的閾値で、確証的なPASS判定ではない。"
              "各分類は重なり、候補は同じseed・評価例を共有する。群間差から構造の因果効果は識別できない。", "",
              "| 課題 | 分類 | 値 | 候補数 | Train≥95% | Val≥95% | Test ID≥95% |",
              "|---|---|---|---:|---:|---:|---:|"]
    field_labels = {"has_path_revisit": "経路内再訪", "duplicate_branch": "同一branch重複", "min_serial_depth": "最小直列深さ"}
    for task, group_info in groups.items():
        for field, field_groups in group_info["classifications"].items():
            for value, group in field_groups.items():
                lines.append(f"| {TASK_NAMES[task]} | {field_labels[field]} | {value} | {group['candidate_count']} | "
                             f"{group['train_probe_ge95_count']} | {group['validation_ge95_count']} | {group['test_id_ge95_count']} |")
    lines += ["", "## 6. 機構診断", ""]
    diag = analysis["diagnostic_digest"]
    if not diag["available"]:
        lines += [diag["reason"], ""]
    else:
        lines += [f"診断専用seed {diag['diagnostic_seed']}、各課題{diag['examples_per_task']}例。Testは使用せず、学習更新も行っていない。",
                  f"診断の実行batchは{diag.get('example_microbatch_size') or diag['examples_per_task']}例。"
                  "例方向だけを分割し、各chunkのCE合計を全64例で割って逆伝播し、パラメータ勾配を蓄積した。"
                  "入力状態・各stageの勾配とdetachした状態を64例へ連結してから指標を求めた。"
                  "実数上は同じ64例平均損失の勾配だが、FP32の加算順序とkernelにより単一batch実行との微小差が生じうる。",
                  "以下は64例の平均交差エントロピーから埋め込みquery状態への実際の勾配ノルムである。"
                  "任意の単位VJPではなく、損失・確信度にも依存する。小さい値だけでは伝播失敗を意味しない。", "",
                  "| 課題 | 役割 | 経路 | query CE勾配 初期 | query CE勾配 学習後 | query差替え予測変化率 | 枝除去による正解率変化範囲(pp) |",
                  "|---|---|---|---:|---:|---:|---|"]
        diagnostic_role_names = {
            "primary_validation_winner": "主候補",
            "fixed_serial_baseline": "残差なし直列基準",
            "residual_positive_control": "残差あり対照",
            "exploratory_revisit_without_duplicate_branch": "再訪副候補",
        }
        for row in diag["rows"]:
            swap = "対象外" if row["query_swap_prediction_changed_fraction"] is None else percent(row["query_swap_prediction_changed_fraction"])
            drops = row["drop_branch_accuracy_change_pp_range"]
            change = "分岐なし" if drops is None else f"{drops[0]:+.2f} ～ {drops[1]:+.2f}"
            role_label = "・".join(diagnostic_role_names[item["role"]] for item in row["roles"])
            lines.append(f"| {TASK_NAMES[row['task']]} | {role_label} | {markdown_route(row['stages'])} | {row['initial_query_CE_gradient_l2']:.4g} | "
                         f"{row['trained_query_CE_gradient_l2']:.4g} | {swap} | {change} |")
        lines += ["", "枝除去は再平均、計算量、状態分布も変える。損傷が見られても、誤り検出・自己修正や逐次アルゴリズムの獲得を単独で証明しない。", ""]
    if analysis["curves"]["generated"]:
        lines += ["## 7. 学習曲線", "", "![Locked learning curves](routes_n2_learning_curves.png)", "",
                  "オンライン損失は更新直前の新しい32例の値。正解率曲線は固定subsetを使い、Memoryは64例、"
                  "Mod4は加数ごと最大64例である。最終表のTrain 1,024例・Val 2,048例とは集合サイズが異なる。", ""]
    lines += ["## 8. ERROR CHECKと解釈の限界", "",
              "CSVのjob・経路・標本数・正解率・損失・Test区間を、選抜lockと各Test JSONに照合した。"
              "選抜lockのSHA、学習source、Test予測アーカイブのSHAも検証した。",
              "一方、独立seedでの再現は未確認である。初期化の対応は揃えても、1 seedでの経路順位は偶然に左右されうる。"
              "全候補のTest表は探索の記述であり、Test最大値を新しい主候補にしていない。"
              "合流の位置、直列深さ、最短経路、同一branch重複などが同時に変わるため、成功の理由を単一因子に帰属できない。",
              "物理ブロック数・総呼び出し数は揃っているが、平均合流などの追加演算・実時間・活性メモリまで完全一致するとは限らない。"
              "この小規模課題の成功から言語モデルの圧縮率や汎用推論能力は推定できない。", "",
              "## 9. 〈応用・転用例〉", "",
              "- 数値解析：勾配の大きさと実際の課題性能を同時に測り、単なるスケール増幅と情報保持を区別する。",
              "- 制御・動的システム：再訪回数だけでなく、各stageの状態変化と入力への感度を追跡する。",
              "- 統計的実験計画：今回固定した候補を新しいseedで再学習し、構造効果と初期値依存を分離する。", "",
              "## 10. 〈次に考える問い〉", "",
              "成功した経路から最短の枝を除いても性能が保たれるなら、次にどの介入を行えば、"
              "長い経路が有用な情報を運んでいることを、単なる再平均の効果と区別できるだろうか。", "",
              "## 参考データ", "",
              "- summary_n2.csv：全候補のTrain probe、Validation、TestとTest区間。",
              "- selection_lock_n2.json：Test前に固定した主候補・副候補・対照とSHA。",
              "- 各runs/<job_id>/result.json、test_result.json、training.jsonl：学習条件・実測値・経過。",
              "- analysis_n2.json：本報告の構造化集計と入力ファイルSHA。",
              "- diagnostics_n2.json：存在する場合、学習前後の勾配・状態・介入結果。", "",
              "## 〈50字超要約〉", "",
              "2ブロックの全28経路を同じ学習条件で比較し、Validationで固定した候補のTest成績を報告した。"
              "全19,714経路の進捗とは分け、1 seedの成功をループによる増幅・自己修正の確証とは解釈しない。", ""]
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, choices=(2,), default=2)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--summary", type=Path, default=ROOT / "summary_n2.csv")
    parser.add_argument("--diagnostics", type=Path, default=ROOT / "diagnostics_n2.json")
    parser.add_argument("--progress", type=Path, default=ROOT / "progress.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--no-curves", action="store_true")
    args = parser.parse_args()
    lock, records, diagnostic, progress, hashes = load_inputs(
        args.blocks, args.runs, args.summary, args.diagnostics, args.progress)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    heatmap = make_heatmap(records, args.output_dir / "routes_n2_accuracy.png")
    curves = ({"generated": False, "reason": "disabled by --no-curves"} if args.no_curves else
              make_curves(lock, records, args.output_dir / "routes_n2_learning_curves.png"))
    analysis = {
        "status": "completed", "client_date": lock["client_date"], "blocks": args.blocks,
        "seed": lock["seed"], "completed_candidate_runs": 56, "completed_control_runs": 2,
        "candidate_selection_changed": False, "test_generated_or_models_evaluated_by_this_script": False,
        "interpretation": "Descriptive single-seed discovery; no confirmatory PASS or seed-robustness claim.",
        "selection_lock_sha256": sha_file(ROOT / "selection_lock_n2.json"),
        "selected_results": selected_table(lock, records),
        "descriptive_groups": descriptive_groups(records),
        "runtime": runtime_summary(records), "progress_snapshot": progress,
        "diagnostic_digest": diagnostic_digest(diagnostic),
        "heatmap": heatmap, "curves": curves, "input_sha256": hashes,
        "analysis_source_sha256": sha_file(__file__),
    }
    write_json(args.output_dir / "analysis_n2.json", analysis)
    make_markdown(analysis, args.output_dir / "routes_n2_summary.md")
    print(json.dumps({"status": "completed", "rows": heatmap["rows"],
                      "outputs": [str(args.output_dir / name) for name in
                                  ("analysis_n2.json", "routes_n2_accuracy.png", "routes_n2_summary.md")],
                      "curves_generated": curves["generated"], "diagnostics_available": diagnostic is not None}, ensure_ascii=False))


if __name__ == "__main__":
    main()
