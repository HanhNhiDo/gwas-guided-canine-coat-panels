#!/usr/bin/env python3
"""
04_parallel_orchestrator.py
Orchestrates the repeated nested cross-validation across 60 scans:
- 2 parallel workers (each using 6 CPU threads and 14GB RAM)
- Total 12 threads fully utilizing the 12 CPU cores without oversubscription
- Automatic checkpoint/resume
- Live progress updates to reports/ORCHESTRATION_PROGRESS.json
"""
import os
import sys
import time
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

STUDY_DIR = "/media/data3/users/nhidh/dog_coat_nested_cv_study"
LOGS_DIR = os.path.join(STUDY_DIR, "logs")
REPORTS_DIR = os.path.join(STUDY_DIR, "reports")
PYTHON = "/media/data3/users/nhidh/miniconda3/bin/python3"
WORKER_SCRIPT = os.path.join(STUDY_DIR, "scripts/03_scan_worker.py")

PROGRESS_FILE = os.path.join(REPORTS_DIR, "ORCHESTRATION_PROGRESS.json")

def build_scan_queue():
    queue = []
    # 3 repeats
    for rep in [1, 2, 3]:
        for out_fold in [1, 2, 3, 4, 5]:
            # Inner folds first
            for in_fold in [1, 2, 3]:
                queue.append({
                    "repeat": rep,
                    "outer_fold": out_fold,
                    "inner_fold": in_fold,
                    "tag": f"rep_{rep:02d}_outer_{out_fold:02d}_inner_{in_fold:02d}"
                })
            # Then outer fold
            queue.append({
                "repeat": rep,
                "outer_fold": out_fold,
                "inner_fold": None,
                "tag": f"rep_{rep:02d}_outer_{out_fold:02d}"
            })
    return queue

def run_worker_task(task):
    tag = task["tag"]
    rep = task["repeat"]
    out_f = task["outer_fold"]
    in_f = task["inner_fold"]

    is_inner = (in_f is not None)
    res_dir = os.path.join(STUDY_DIR, "results/inner_folds" if is_inner else "results/outer_folds", tag)
    marker = os.path.join(res_dir, "SCAN_COMPLETED.json")

    if os.path.exists(marker):
        try:
            with open(marker) as f:
                data = json.load(f)
            if data.get("status") == "SUCCESS":
                return {"tag": tag, "status": "ALREADY_COMPLETED", "elapsed_sec": data.get("total_time_sec", 0)}
        except Exception:
            pass

    cmd = [
        PYTHON, "-u", WORKER_SCRIPT,
        "--repeat", str(rep),
        "--outer_fold", str(out_f),
        "--threads", "6",
        "--memory", "14000"
    ]
    if is_inner:
        cmd.extend(["--inner_fold", str(in_f)])

    log_path = os.path.join(LOGS_DIR, f"{tag}.log")
    t0 = time.perf_counter()
    with open(log_path, "w") as f_out:
        p = subprocess.run(cmd, stdout=f_out, stderr=subprocess.STDOUT, text=True)
    t1 = time.perf_counter()
    elapsed = t1 - t0

    if p.returncode != 0:
        return {"tag": tag, "status": "FAILED", "returncode": p.returncode, "elapsed_sec": elapsed}
    return {"tag": tag, "status": "SUCCESS", "elapsed_sec": elapsed}

def main():
    print("="*80)
    print("STARTING 2-WORKER PARALLEL ORCHESTRATOR FOR NESTED CV STUDY")
    print("Each worker: 6 CPU threads, 14GB RAM (Total: 12 threads = 100% CPU capacity)")
    print("="*80)

    queue = build_scan_queue()
    total_tasks = len(queue)
    print(f"Total scans in study: {total_tasks} (45 inner + 15 outer)")

    completed = 0
    failed = 0
    start_time = time.perf_counter()

    # Track progress
    progress_state = {
        "total_scans": total_tasks,
        "completed_scans": 0,
        "failed_scans": 0,
        "active_workers": 2,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scan_records": {}
    }

    with ProcessPoolExecutor(max_workers=2) as executor:
        future_to_task = {executor.submit(run_worker_task, task): task for task in queue}

        for future in as_completed(future_to_task):
            task = future_to_task[future]
            tag = task["tag"]
            try:
                res = future.result()
                status = res["status"]
                elapsed_min = res.get("elapsed_sec", 0) / 60.0
                if status in ("SUCCESS", "ALREADY_COMPLETED"):
                    completed += 1
                    print(f"[{completed}/{total_tasks}] COMPLETED: {tag} ({status}) in {elapsed_min:.2f} min")
                else:
                    failed += 1
                    print(f"[ERROR] FAILED: {tag} with returncode {res.get('returncode')}")
                progress_state["scan_records"][tag] = res
            except Exception as e:
                failed += 1
                print(f"[FATAL EXCEPTION] on task {tag}: {e}")
                progress_state["scan_records"][tag] = {"status": "EXCEPTION", "error": str(e)}

            progress_state["completed_scans"] = completed
            progress_state["failed_scans"] = failed
            progress_state["percent_complete"] = round((completed / total_tasks) * 100.0, 1)
            progress_state["elapsed_hours"] = round((time.perf_counter() - start_time) / 3600.0, 2)

            with open(PROGRESS_FILE, "w") as f:
                json.dump(progress_state, f, indent=2)

    total_elapsed = time.perf_counter() - start_time
    print(f"\n{'='*80}\nORCHESTRATION FINISHED: {completed}/{total_tasks} completed, {failed} failed in {total_elapsed/3600.0:.2f} hours.\n{'='*80}")

if __name__ == "__main__":
    main()
