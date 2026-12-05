#!/usr/bin/env python3
"""CPU-only streaming-manifest fork queue; frozen train_routes.train is unchanged.

Linux/CPython/PyTorch CPU only. Start this as a fresh, single-threaded Python
process. Do not call it from a notebook, threaded service, or CUDA process.
The parent imports Torch/AdamW and their lazy Python optimizer dependencies
before forking, but does not instantiate a model/optimizer or run a tensor
kernel. Fork shares initially unmodified memory pages; training/optimizer
allocations and modified Python pages remain private. Memory savings and
deadlock freedom are NOT guaranteed and require a small runtime check.

Only --workers jobs are submitted at a time. SIGINT/SIGTERM stops new
submissions, cancels queued futures, and repeatedly requests SIGTERM from
owned workers so the existing trainer can save its next-step checkpoint.
After --grace-seconds, an unresponsive worker is killed; its last durable
checkpoint is retained. A second parent signal requests immediate killing.
No performance-based filtering, step reduction, or optimizer changes occur.
BrokenProcessPool is different: a damaged pool cannot be trusted to deliver
cooperative stops. Its remaining owned children are killed before shutdown,
and the next invocation resumes from existing durable checkpoints.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
from concurrent.futures.process import BrokenProcessPool
import contextlib
import datetime
import fcntl
import hashlib
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import uuid


ROOT = Path(__file__).resolve().parent
TRAINER = None
WORKER_STOP = None
WORKER_EVENTS = None
WORKER_LOCK = None
WORKER_SIGNAL = [False]
TERMINAL_STATUSES = {"completed", "numerical_failure"}


def digest(path):
    # Hash bytes incrementally; never materialize the complete jobs JSONL.
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def kill_owned_children(preexisting_pids, initialized_pids, emit, reason):
    """Kill this dedicated runner's children without private executor APIs.

    A child may die before publishing its worker_ready event. Therefore the
    parent records its existing children before constructing this pool, and
    also owns newly created children of this otherwise dedicated process.
    Do not touch shared Events/queues here: abrupt worker death can leave
    synchronization primitives in an unusable state.
    """
    for process in multiprocessing.active_children():
        if process.pid not in initialized_pids and process.pid in preexisting_pids:
            continue
        try:
            process.kill()
        except ProcessLookupError:
            continue
        emit({"event": "worker_force_kill", "pid": process.pid, "reason": reason,
              "checkpoint_policy": "resume only from last existing durable checkpoint"})


def force_single_thread_environment():
    # Must precede NumPy/Torch imports in this fresh Python process.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ["MKL_DYNAMIC"] = "FALSE"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def verify_lock(lock, jobs_path):
    if digest(jobs_path) != lock["jobs_sha256"]:
        raise RuntimeError("Jobs bytes differ from the frozen protocol lock.")
    if digest(ROOT / "residual_free_routes_19714.jsonl") != lock["manifest_sha256"]:
        raise RuntimeError("Topology manifest differs from the frozen protocol lock.")
    actual = {name: digest(ROOT / name) for name in lock["source_sha256"]}
    if actual != lock["source_sha256"]:
        raise RuntimeError("Training/model source differs from the frozen protocol lock.")
    return actual


def preload_trainer(lock):
    global TRAINER
    force_single_thread_environment()
    import torch
    from torch.optim import AdamW
    # Optimizer construction lazily imports Dynamo in current Torch. Import
    # Python definitions now for copy-on-write sharing, without compiling or
    # executing a tensor operation. This is an import, not a backend change.
    importlib.import_module("torch._dynamo")
    if not isinstance(AdamW, type):
        raise RuntimeError("Unexpected torch.optim.AdamW import.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("Parent Torch thread settings are not both one.")
    TRAINER = importlib.import_module("train_routes")
    if TRAINER.PROTOCOL != lock["protocol"]:
        raise RuntimeError("Imported trainer protocol differs from protocol_lock.json.")
    if TRAINER.source_hashes() != lock["source_sha256"]:
        raise RuntimeError("Imported training source differs from protocol_lock.json.")
    # /proc catches native background threads that threading.enumerate misses.
    tasks = Path("/proc/self/task")
    if tasks.exists() and len(list(tasks.iterdir())) != 1:
        raise RuntimeError("Parent has native threads before fork; use subprocess queue instead.")


def worker_init(stop_event, event_queue, lock):
    global WORKER_STOP, WORKER_EVENTS, WORKER_LOCK
    WORKER_STOP, WORKER_EVENTS, WORKER_LOCK = stop_event, event_queue, lock
    # Before/after train installs its own cooperative checkpoint handlers,
    # signals only set a local Python flag. Never acquire an Event's lock
    # inside a signal handler. The parent retries SIGTERM so a
    # signal during the trainer's setup cannot be lost before its handler.
    def request_stop(*_):
        WORKER_SIGNAL[0] = True
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    if TRAINER is None:
        raise RuntimeError("Trainer was not preloaded in the fork parent.")
    if TRAINER.torch.get_num_threads() != 1 or TRAINER.torch.get_num_interop_threads() != 1:
        raise RuntimeError("Fork worker thread settings differ from the frozen protocol.")
    WORKER_EVENTS.put({"event": "worker_ready", "pid": os.getpid()})


def worker_run(job, output_root):
    pid = os.getpid()
    if WORKER_SIGNAL[0]:
        WORKER_STOP.set()
    if WORKER_STOP.is_set():
        return {"job_id": job["job_id"], "status": "cancelled_before_train", "pid": pid}
    run = Path(output_root) / job["job_id"]
    run.mkdir(parents=True, exist_ok=True)
    WORKER_EVENTS.put({"event": "job_started", "job_id": job["job_id"], "pid": pid})
    # This lock protects two instances of this new queue. The legacy queue
    # does not honor it, so operators must stop the legacy queue first.
    with (run / ".fork_job.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"job_id": job["job_id"], "status": "process_error", "pid": pid,
                    "error": "Another fork worker owns this job."}
        with (run / "process.log").open("a", buffering=1) as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                try:
                    if TRAINER.PROTOCOL != WORKER_LOCK["protocol"]:
                        raise RuntimeError("Worker protocol changed after preloading.")
                    if TRAINER.source_hashes() != WORKER_LOCK["source_sha256"]:
                        raise RuntimeError("Training source changed during queue execution.")
                    if WORKER_SIGNAL[0]:
                        WORKER_STOP.set()
                    if WORKER_STOP.is_set():
                        return {"job_id": job["job_id"], "status": "cancelled_before_train", "pid": pid}
                    result = TRAINER.train(job, output_root)
                    return {"job_id": job["job_id"], "status": result["status"], "pid": pid,
                            "seconds": result.get("training_seconds"),
                            "updates": result.get("completed_updates", result.get("step")),
                            "validation_accuracy": result.get("validation", {}).get("accuracy")}
                except Exception as exc:
                    traceback.print_exc()
                    return {"job_id": job["job_id"], "status": "process_error", "pid": pid,
                            "error": f"{type(exc).__name__}: {exc}"}
                finally:
                    # A reused worker must not retain the prior call's closure
                    # as its idle signal handler. The next train call installs
                    # its own handlers again, without changing training code.
                    signal.signal(signal.SIGINT, lambda *_: WORKER_SIGNAL.__setitem__(0, True))
                    signal.signal(signal.SIGTERM, lambda *_: WORKER_SIGNAL.__setitem__(0, True))


def load_pending(args, lock):
    # Keep only requested block sizes. The complete manifest is still
    # visited for exact global count and ID uniqueness checks. This avoids
    # allocating all 39,434 job dictionaries before filtering a small scope.
    jobs, seen_ids, total_count = [], set(), 0
    with args.jobs.open("r") as handle:
        for line in handle:
            if not line.strip():
                continue
            job = json.loads(line)
            total_count += 1
            job_id = job["job_id"]
            if job_id in seen_ids:
                raise RuntimeError("Frozen job count or job ID uniqueness check failed.")
            seen_ids.add(job_id)
            if job["physical_blocks"] in args.blocks:
                jobs.append(job)
    if total_count != lock["job_count"]:
        raise RuntimeError("Frozen job count or job ID uniqueness check failed.")
    del seen_ids
    jobs.sort(key=lambda j: (j["physical_blocks"], j["scope"] != "control",
                             j["max_serial_depth"], j["id"], j["task"]))
    pending, already = [], collections.Counter()
    for job in jobs:
        result_path = args.output / job["job_id"] / "result.json"
        if not result_path.exists():
            pending.append(job)
            continue
        result = json.loads(result_path.read_text())
        if result.get("job") != job or result.get("source_sha256") != lock["source_sha256"]:
            raise RuntimeError("Existing result has different job/source: " + job["job_id"])
        if result.get("status") not in TERMINAL_STATUSES:
            raise RuntimeError("Unexpected terminal result status: " + job["job_id"])
        if result["status"] == "completed":
            if result.get("protocol") != lock["protocol"]:
                raise RuntimeError("Existing completed result protocol differs: " + job["job_id"])
            if result.get("completed_updates") != lock["protocol"]["steps"]:
                raise RuntimeError("Completed result has wrong update count: " + job["job_id"])
        already[result["status"]] += 1
    unfinished = len(pending)
    if args.limit is not None:
        pending = pending[:args.limit]
    return jobs, pending, unfinished, already


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, nargs="+", default=[2])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--jobs", type=Path, default=ROOT / "jobs.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--protocol-lock", type=Path, default=ROOT / "protocol_lock.json")
    parser.add_argument("--grace-seconds", type=float, default=60.0)
    args = parser.parse_args()
    if args.workers < 1 or args.limit is not None and args.limit < 0 or args.grace_seconds <= 0:
        parser.error("workers >= 1, limit >= 0, and grace-seconds > 0 are required.")
    if not set(args.blocks) <= {2, 3, 4}:
        parser.error("blocks must be selected from 2, 3, 4.")
    if sys.platform != "linux" or "fork" not in multiprocessing.get_all_start_methods():
        raise RuntimeError("This runner requires Linux and multiprocessing start_method='fork'.")
    args.jobs, args.output, args.protocol_lock = (p.resolve() for p in (args.jobs, args.output, args.protocol_lock))
    args.blocks = sorted(set(args.blocks))
    lock = json.loads(args.protocol_lock.read_text())
    verify_lock(lock, args.jobs)
    jobs, pending, unfinished, already = load_pending(args, lock)
    args.output.mkdir(parents=True, exist_ok=True)
    queue_guard = (args.output / ".fork_queue.lock").open("a")
    try:
        fcntl.flock(queue_guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("Another fork queue owns this output directory.") from exc
    history_path = args.output / "queuehistory.jsonl"
    queue_id = uuid.uuid4().hex
    start = time.perf_counter()
    def emit(event):
        record = {"queue_id": queue_id, "utc": utc_now(), **event}
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        print(line, flush=True)
        with history_path.open("a") as history:
            history.write(line + "\n")
            history.flush()
            os.fsync(history.fileno())
    emit({"event": "queue_plan", "queued": len(pending), "total_scope": len(jobs),
          "already_finished": len(jobs) - unfinished, "already_by_status": dict(already),
          "deferred_by_limit": unfinished - len(pending), "workers": args.workers,
          "block_sizes": args.blocks, "start_method": "fork", "device": "cpu",
          "protocol_lock_sha256": digest(args.protocol_lock), "jobs_sha256": lock["jobs_sha256"],
          "source_sha256": lock["source_sha256"], "runner_sha256": digest(__file__),
          "manifest_loading": "stream_filtered", "hash_read_chunk_bytes": 1024 * 1024,
          "broken_pool_cleanup": "kill_owned_children_before_shutdown"})
    if not pending:
        emit({"event": "queue_summary", "queue_finished": True, "selected": 0,
              "submitted": 0, "outcomes": {}, "not_submitted": 0, "wall_seconds": time.perf_counter() - start})
        queue_guard.close()
        return 0

    stop_signals = []
    def parent_signal(signum, _frame):
        stop_signals.append(signum)
    previous_handlers = {s: signal.signal(s, parent_signal) for s in (signal.SIGINT, signal.SIGTERM)}
    pool = None
    pool_broken = False
    preexisting_child_pids = set()
    owned_pids = set()
    try:
        preload_trainer(lock)
        verify_lock(lock, args.jobs)
        ctx = multiprocessing.get_context("fork")
        stop = ctx.Event()
        events = ctx.SimpleQueue()
        outcomes = collections.Counter()
        submitted, done_count, next_index = 0, 0, 0
        stopping_since, stop_reason, last_signal_request = None, None, -float("inf")
        futures = {}

        def drain_events():
            while not events.empty():
                event = events.get()
                if "pid" in event:
                    owned_pids.add(event["pid"])
                emit(event)

        def begin_stop(reason):
            nonlocal stopping_since, stop_reason
            if pool_broken:
                return
            if stopping_since is None:
                stopping_since = time.monotonic()
                stop_reason = reason
                emit({"event": "stop_requested", "reason": reason,
                      "checkpoint_policy": "SIGTERM to existing trainer; next completed update is checkpointed",
                      "grace_seconds": args.grace_seconds})
            stop.set()
            for future in futures:
                future.cancel()

        def mark_pool_broken(exc):
            nonlocal pool_broken, stopping_since, stop_reason
            first_report = not pool_broken
            pool_broken = True
            if stopping_since is None:
                stopping_since = time.monotonic()
            stop_reason = "broken_process_pool"
            # CPython marks futures failed before terminating/joining peers.
            # Those peers catch SIGTERM cooperatively, so kill them BEFORE
            # shutdown can wait on the manager thread or its shutdown lock.
            # Do not call stop.set() or drain_events() on this broken path.
            kill_owned_children(preexisting_child_pids, owned_pids, emit, "broken_process_pool")
            for future in futures:
                future.cancel()
            if first_report:
                emit({"event": "broken_pool_cleanup", "error": f"{type(exc).__name__}: {exc}",
                      "cleanup": "owned remaining children killed before executor shutdown",
                      "checkpoint_policy": "no new checkpoint guarantee; resume last durable checkpoint"})

        if stop_signals:
            begin_stop("parent_signal_before_fork")
        preexisting_child_pids = {process.pid for process in multiprocessing.active_children()}
        pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=ctx,
            initializer=worker_init, initargs=(stop, events, lock))

        def fill():
            nonlocal next_index, submitted
            while not pool_broken and not stop.is_set() and not stop_signals and len(futures) < args.workers and next_index < len(pending):
                job = pending[next_index]
                try:
                    future = pool.submit(worker_run, job, str(args.output))
                except BrokenProcessPool as exc:
                    mark_pool_broken(exc)
                    break
                futures[future] = job
                next_index += 1
                submitted += 1

        fill()
        while futures:
            # Detect broken futures before touching worker-shared IPC. A dead
            # worker may have left one of those synchronization locks held.
            if not pool_broken:
                for future in futures:
                    if future.done() and not future.cancelled():
                        error = future.exception()
                        if isinstance(error, BrokenProcessPool):
                            mark_pool_broken(error)
                            break
            if not pool_broken:
                drain_events()
            if stop_signals:
                begin_stop("parent_signal_" + signal.Signals(stop_signals[0]).name)
            elif not pool_broken and stop.is_set():
                begin_stop("worker_or_infrastructure_stop")
            if stopping_since is not None and not pool_broken:
                elapsed_stop = time.monotonic() - stopping_since
                force = len(stop_signals) >= 2 or elapsed_stop >= args.grace_seconds
                if force or time.monotonic() - last_signal_request >= 1.0:
                    # active_children() is public and filters out reaped PIDs;
                    # only initialized workers belonging to this queue qualify.
                    for process in multiprocessing.active_children():
                        if process.pid not in owned_pids:
                            continue
                        if force:
                            emit({"event": "worker_force_kill", "pid": process.pid,
                                  "reason": "second_signal" if len(stop_signals) >= 2 else "checkpoint_grace_timeout"})
                            process.kill()
                        else:
                            try:
                                os.kill(process.pid, signal.SIGTERM)
                            except ProcessLookupError:
                                pass
                    last_signal_request = time.monotonic()
            completed, _ = concurrent.futures.wait(tuple(futures), timeout=0.25,
                                                   return_when=concurrent.futures.FIRST_COMPLETED)
            for future in completed:
                job = futures.pop(future)
                if future.cancelled():
                    result = {"job_id": job["job_id"], "status": "cancelled_before_train"}
                else:
                    try:
                        result = future.result()
                    except BrokenProcessPool as exc:
                        mark_pool_broken(exc)
                        result = {"job_id": job["job_id"], "status": "process_error",
                                  "error": f"{type(exc).__name__}: {exc}",
                                  "resumable_from": "last_durable_checkpoint_if_present"}
                    except Exception as exc:
                        result = {"job_id": job["job_id"], "status": "process_error",
                                  "error": f"{type(exc).__name__}: {exc}"}
                done_count += 1
                outcomes[result["status"]] += 1
                emit({"event": "job_result", **result, "done": done_count,
                      "remaining_selected": len(pending) - done_count,
                      "queue_seconds": time.perf_counter() - start})
                if result["status"] in {"process_error", "interrupted"}:
                    begin_stop(result["status"])
            if stopping_since is None:
                fill()
        if pool_broken:
            kill_owned_children(preexisting_child_pids, owned_pids, emit, "broken_pool_before_shutdown")
        else:
            drain_events()
        pool.shutdown(wait=True, cancel_futures=True)
        pool = None
        not_submitted = len(pending) - submitted
        queue_finished = not_submitted == 0 and sum(outcomes[s] for s in TERMINAL_STATUSES) == len(pending)
        emit({"event": "queue_summary", "queue_finished": queue_finished, "selected": len(pending),
              "submitted": submitted, "outcomes": dict(outcomes), "not_submitted": not_submitted,
              "stop_reason": stop_reason, "pool_broken": pool_broken, "wall_seconds": time.perf_counter() - start,
              "scope_finished_before_run": len(jobs) - unfinished,
              "deferred_by_limit": unfinished - len(pending)})
        events.close()
        if stop_signals:
            return 128 + stop_signals[0]
        return 0 if queue_finished and not outcomes["numerical_failure"] else 1
    finally:
        if pool is not None:
            if pool_broken:
                # shutdown(wait=True), and even shutdown(wait=False), can
                # acquire the lock held by the broken-pool manager while it
                # joins SIGTERM-catching workers. Kill first, then shutdown.
                kill_owned_children(preexisting_child_pids, owned_pids, emit, "broken_pool_exception_cleanup")
            else:
                # Healthy-pool exceptional exit retains cooperative stopping.
                try:
                    stop.set()
                    for process in multiprocessing.active_children():
                        if process.pid in owned_pids:
                            os.kill(process.pid, signal.SIGTERM)
                except (NameError, ProcessLookupError):
                    pass
            pool.shutdown(wait=True, cancel_futures=True)
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        queue_guard.close()


if __name__ == "__main__":
    sys.exit(main())
