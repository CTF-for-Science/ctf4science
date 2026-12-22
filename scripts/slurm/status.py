r"""List the jobs of submit.py with their state and best score.

    status.py            the last 10 submissions
    status.py --all      all of them
    status.py NAME ...   these folders of logs/
"""

import argparse
import collections
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import yaml

LOGS = Path(__file__).resolve().parent / "logs"


def slurm_states(job_ids: list[str]) -> dict[str, list[tuple[str, str]]]:
    """Return (state, elapsed) of every job, or of every task of an array job."""
    states = collections.defaultdict(list)
    if job_ids:
        command = ["sacct", "-X", "-n", "-P", "--array", "-j", ",".join(job_ids), "-o", "JobID,State,Elapsed"]
        output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
        for line in output.splitlines():
            job_id, state, elapsed = line.split("|")
            states[job_id.split("_")[0]].append((state.split()[0], elapsed))
    return states


def tune_score(job: dict[str, Any], finished: bool) -> str:
    best = Path(job["best"])
    if best.exists():
        tuning = yaml.safe_load(best.read_text())["tuning"]
        return f"best {tuning['score']:.4f} ({tuning['trials_succeeded']} trials, {tuning['trials_failed']} failed)"
    # Ray writes one result file per trial while the run is going on
    scores, failed = [], 0
    for path in Path(job["tune_dir"]).glob("ray/*/result.json"):
        for line in path.read_text().splitlines():
            result = json.loads(line)
            if result.get("trial_failed"):
                failed += 1
            elif math.isfinite(result.get("score", math.nan)):
                scores.append(result["score"])
    if not scores and not failed:
        return "no result" if finished else ""
    best_so_far = f"best so far {min(scores):.4f}" if scores else "no success yet"
    return f"{best_so_far} ({len(scores)} trials, {failed} failed)"


def score(job: dict[str, Any], finished: bool) -> str:
    if "best" in job:
        return tune_score(job, finished)
    if "profile" in job and Path(job["profile"]).exists():
        report = json.loads(Path(job["profile"]).read_text())
        stride = report.get("test_stride", 1)  # older reports do not name it
        hours = report["estimated_test_predict_seconds"][f"stride_{stride}"] / 3600
        return f"fit {report['fit_seconds']:.1f} s, full prediction {hours:.2f} h at stride {stride}"
    if "run_dir" in job and finished:
        scores = []
        for pair in job["pairs"]:
            path = Path(job["run_dir"]) / f"pair{pair}" / "evaluation_results.yaml"
            if path.exists():
                scores.append(f"pair {pair}: {yaml.safe_load(path.read_text())['mae']:.4f}")
        return "MAE " + ", ".join(scores) if scores else "no result"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="List submitted CTF4Buildings jobs")
    parser.add_argument("names", nargs="*", help="submissions, i.e. folders in logs/ (default: the last 10)")
    parser.add_argument("--all", action="store_true", help="all submissions")
    args = parser.parse_args()
    folders = [LOGS / Path(n).name for n in args.names] or sorted(p.parent for p in LOGS.glob("*/jobs.json"))
    if not args.names and not args.all:
        folders = folders[-10:]
    submissions = [(f.name, json.loads((f / "jobs.json").read_text())["jobs"]) for f in folders]
    states = slurm_states([job["id"] for _, jobs in submissions for job in jobs])
    for name, jobs in submissions:
        print(f"\n{name}")
        for job in jobs:
            tasks = states.get(job["id"], [])
            counts = collections.Counter(state for state, _ in tasks)
            if job["array"] is None:
                state = tasks[0][0] if tasks else "UNKNOWN"
            else:
                state = " ".join(f"{n} {s}" for s, n in counts.items()) or "UNKNOWN"
            elapsed = max((e for _, e in tasks), default="")
            finished = bool(tasks) and not counts.keys() & {"PENDING", "RUNNING", "REQUEUED", "SUSPENDED"}
            print(f"  {job['id']:<10} {job['name']:<42} {state:<24} {elapsed:<10} {score(job, finished)}".rstrip())


if __name__ == "__main__":
    main()
