r"""Submit CTF4Buildings jobs to Slurm: tuning, profiling or the full evaluation.

    submit.py {tune,profile,full} MODEL[:GROUP,...] [MODEL[:GROUP,...] ...] [options]

MODEL is a name in resources.yaml or ``all``; without groups, every fit group with a config file is taken.
See README.md for examples. Runs on the login node: it only writes small files and calls sbatch.
"""

import argparse
import copy
import datetime
import json
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
LOGS = HERE / "logs"
DATASET = "buildings"
GROUPS = ("zs_h1", "zs_h96", "fs_PI_h1", "fs_RW_h1", "fs_PI_h96", "fs_RW_h96")
MAX_TUNE_MINUTES = 240
# Buildings that the shards divide: all targets, or the tuning subset in a rehearsal
N_BUILDINGS = {"full": 144, "rehearse": 64}
OVERRIDES = ("partition", "account", "exclude", "gpus", "cpus", "mem", "time", "shards", "max_parallel")
OVERRIDES += ("cpus_per_trial", "gpus_per_trial", "data_cache")


class UserError(Exception):
    """A problem that the user has to fix; printed without a traceback."""


@dataclass
class Job:
    """One sbatch call. `after` holds job IDs, or other jobs of this submission."""

    name: str
    stage: str
    model: str
    group: str
    resources: dict[str, Any]
    command: list[str]  # arguments of job.sh
    after: list["Job | str"] = field(default_factory=list)
    array: int | None = None
    record: dict[str, Any] = field(default_factory=dict)  # for status.py
    job_id: str | None = None


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def minutes(text: Any) -> float:
    """Convert a Slurm time (M, M:S, H:M:S, D-H, D-H:M, D-H:M:S) to minutes."""
    match = re.fullmatch(r"(?:(\d+)-)?(\d+)(?::(\d+))?(?::(\d+))?", text) if isinstance(text, str) else None
    if match is None:
        raise UserError(f"cannot read the time {text!r}; write it as a quoted H:MM:SS")
    days, a, b, c = (int(x) if x else 0 for x in match.groups())
    if match[1] or match[4]:
        return days * 1440 + a * 60 + b + c / 60
    return a + b / 60


def load_resources() -> dict[str, Any]:
    return yaml.safe_load((HERE / "resources.yaml").read_text())


def resources_for(settings: dict[str, Any], model: str, mode: str, args: argparse.Namespace) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for section in (settings["defaults"], settings["models"][model]):
        result |= {k: v for k, v in section.items() if not isinstance(v, dict)}
        result |= section.get(mode, {})
    result |= {k: getattr(args, k) for k in OVERRIDES if getattr(args, k) is not None}
    for key in ("partition", "cpus", "mem", "time"):
        if key not in result:
            raise UserError(f"resources.yaml: {model} has no {key} for {mode}")
    return result


def model_config_path(settings: dict[str, Any], model: str, kind: str, group: str) -> Path:
    """Find a config, including presets for variants kept in a shared model folder."""
    options = settings["models"][model]
    folder = REPO / options["folder"] / kind / options.get("config_subdir", "")
    base = group.partition("_pair")[0]
    return folder / f"config_buildings_{base}.yaml"


def select(settings: dict[str, Any], targets: list[str], mode: str) -> list[tuple[str, str]]:
    """Expand the MODEL[:GROUP,...] arguments, zero-shot groups first."""
    folder_name = "tuning_config" if mode == "tune" else "config"
    chosen: list[tuple[str, str]] = []
    for target in targets:
        model, _, groups = target.partition(":")
        if model != "all" and model not in settings["models"]:
            raise UserError(f"unknown model {model!r}; resources.yaml has {', '.join(settings['models'])}")
        for name in settings["models"] if model == "all" else [model]:
            available = [g for g in GROUPS if model_config_path(settings, name, folder_name, g).exists()]
            if not available:
                path = model_config_path(settings, name, folder_name, "<group>")
                raise UserError(f"{name}: no {path}")
            groups_by_preset = {group: [group] for group in available}
            if settings["models"][name].get("fit_each_pair"):
                for group in available:
                    path = model_config_path(settings, name, "config", group)
                    pairs = yaml.safe_load(path.read_text())["dataset"]["pair_id"]
                    groups_by_preset[group] = [f"{group}_pair{pair}" for pair in pairs]
            individual = {group for expanded in groups_by_preset.values() for group in expanded}
            wanted = groups.split(",") if groups else available
            for group in wanted:
                if group not in groups_by_preset and group not in individual:
                    raise UserError(f"{name}: unknown group {group!r} (presets: {', '.join(available)})")
                for fit in groups_by_preset.get(group, [group]):
                    if (name, fit) not in chosen:
                        chosen.append((name, fit))
    return sorted(chosen, key=lambda item: not item[1].startswith("zs_"))


# How a run is split up, not what the model is. Full runs keep the values of config/, which suit long jobs.
RUN_SETTINGS = ("predict_windows", "predict_buildings", "batch_windows", "workers")


def apply_tuned(settings: dict, tuned: dict, command_line_keys: list[str]) -> dict:
    """Return the model settings of a full run: tuned values, except run settings and values given with --set."""
    kept = {key: settings[key] for key in (*RUN_SETTINGS, *command_line_keys) if key in settings}
    return settings | tuned | kept


def tuned_path(model_name: str, group: str) -> Path:
    """Same place as ctf4science.windowed_runner.tuned_config_path (not imported: numpy is slow to load here)."""
    return REPO / "results" / DATASET / model_name / "tuned" / f"{group}.yaml"


def zero_shot_twin(group: str) -> str:
    preset, _, pair_id = group.partition("_pair")
    zero_shot = "zs_" + preset.rsplit("_", 1)[1]
    # Buildings pairs 7–12 use the same forecasting inputs as pairs 1–6.
    return f"{zero_shot}_pair{int(pair_id) - 6}" if pair_id else zero_shot


class Submission:
    """Builds the jobs of one call of submit.py."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.settings = load_resources()
        self.mode = args.mode
        label = "rehearse" if args.rehearse else args.mode
        while True:
            self.stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.dir = LOGS / f"{self.stamp}_{label}"
            if not self.dir.exists():
                break
            time.sleep(1)  # an earlier call in the same second has this name
        self.run_id = args.run_id or f"{label}_{self.stamp}"
        if not re.fullmatch(r"[A-Za-z0-9][\w.-]*", self.run_id) or self.run_id in ("validation", "tuned", "profile"):
            raise UserError(f"--run-id {self.run_id!r} is not usable as a directory name of its own")
        self.jobs: list[Job] = []
        self.files: dict[Path, dict[str, Any]] = {}
        self.notes: list[str] = []
        self.tune_jobs = {}
        for manifest in args.tune_from or []:
            for job in json.loads(manifest.read_text())["jobs"]:
                if job["stage"] == "tune":
                    self.tune_jobs[job["model"], job["group"]] = job
        self.selected = select(self.settings, args.targets, args.mode)
        self.providers: dict[tuple[str, str], Job] = {}  # job that makes the zero-shot model of (model, group)
        for model, group in self.selected:
            getattr(self, f"_add_{args.mode}")(model, group)

    # -- pieces shared by the modes --
    def _folder(self, model: str, script: str) -> Path:
        folder = REPO / self.settings["models"][model]["folder"]
        for path in (folder / script, folder / ".venv/bin/python"):
            if not path.exists():
                raise UserError(f"{model}: {path} is missing")
        return folder

    def _config(self, model: str, group: str, kind: str) -> dict[str, Any]:
        path = model_config_path(self.settings, model, kind, group)
        config = yaml.safe_load(path.read_text())
        _, _, pair_id = group.partition("_pair")
        if pair_id:
            config["dataset"]["pair_id"] = [int(pair_id)]
        for item in self.args.set or []:
            key, sep, value = item.partition("=")
            if not sep:
                raise UserError(f"--set {item!r}: expected KEY=VALUE")
            if key in (config.get("hyperparameters") or {}):
                raise UserError(f"--set {key}: {path} tunes this setting")
            config["model"][key] = yaml.safe_load(value)
        return config

    def _save_config(self, model: str, group: str, config: dict[str, Any]) -> Path:
        """Jobs read a copy, so that later edits do not change a waiting job."""
        path = self.dir / f"{model}-{group}.yaml"
        self.files[path] = config
        return path

    def _zero_shot(self, model: str, group: str, config: dict[str, Any], ready: Path | None) -> list[Job | str]:
        """Return what a few-shot job must wait for; raise if the zero-shot result is not there and not coming."""
        if group.startswith("zs_") or not self.settings["models"][model].get("needs_zero_shot"):
            return []
        explicit = config["model"].get("zero_shot_checkpoint_dir")
        if explicit:
            if not (REPO / explicit).is_dir():
                raise UserError(f"{model}: zero_shot_checkpoint_dir {explicit} does not exist")
            return []
        twin = zero_shot_twin(group)
        if (model, twin) in self.providers:
            return [self.providers[model, twin]]
        if self.args.after:
            return []  # the user names the job to wait for
        name = config["model"]["name"]
        if ready is None:  # tuning and profiling start from the best zero-shot tuning trial
            tuned = tuned_path(name, twin)
            if tuned.exists():
                batch_id = str(yaml.safe_load(tuned.read_text())["tuning"]["batch_id"])
                ready = REPO / "results" / DATASET / name / "validation" / batch_id / twin / "fit.json"
            else:
                ready = tuned
        if not ready.exists():
            raise UserError(
                f"{model}:{group} starts from the {twin} result, but {ready} does not exist. "
                f"Add {model}:{twin} to this submission, or give --after JOBID if that job is already waiting"
            )
        return []

    def _add(self, job: Job) -> Job:
        if not job.after or all(isinstance(a, str) for a in job.after):
            job.after += self.args.after or []
        self.jobs.append(job)
        return job

    # -- modes --
    def _add_tune(self, model: str, group: str) -> None:
        resources = resources_for(self.settings, model, "tune", self.args)
        folder = self._folder(model, "optimize_parameters.py")
        config = self._config(model, group, "tuning_config")
        name = config["model"]["name"]
        after = self._zero_shot(model, group, config, None)
        walltime = minutes(resources["time"])
        if walltime > MAX_TUNE_MINUTES:
            raise UserError(f"{model}: a tuning job may take at most 4 h, not {resources['time']}")
        budget = self.args.budget_minutes or walltime - resources["reserve_minutes"]
        if not 0 < budget <= walltime - 5:
            raise UserError(f"{model}: a time budget of {budget:g} min needs a walltime at least 5 min longer")
        config_path = self._save_config(model, group, config)
        best = self.dir / f"{model}-{group}.best.yaml"
        target = tuned_path(name, group)
        cpus_per_trial = min(resources.get("cpus_per_trial", resources["cpus"]), resources["cpus"])
        command = ["--threads", str(cpus_per_trial)] + (["--data-cache"] if resources["data_cache"] else [])
        if self.args.test_run:
            self.notes.append(f"{model}:{group}: test run, the best config stays in {best}")
        else:
            if target.exists() and not self.args.retune:
                raise UserError(f"{model}:{group} is already tuned ({target}); give --retune to replace it")
            command += ["--publish", str(best), str(target)]
        command += [str(folder), "optimize_parameters.py", "--config-path", str(config_path)]
        command += ["--run-id", self.run_id, "--time-budget-hours", f"{budget / 60:.4f}", "--drain"]
        command += ["--stop-weak-trials", "--keep-best-weights-only"]
        command += ["--best-config-path", str(best), "--cpus-per-trial", str(cpus_per_trial)]
        if str(resources["gpus"]) != "0":
            command += ["--gpus-per-trial", str(resources["gpus_per_trial"])]
        pairs = "_".join(map(str, config["dataset"]["pair_id"]))
        output = REPO / "results/tune_results" / name / DATASET / f"pair_id_{pairs}" / self.run_id
        record = {"best": str(best), "tune_dir": str(output)}
        stage = "tunetest" if self.args.test_run else "tune"
        job = self._add(Job(f"ctfb-{model}-{stage}-{group}", stage, model, group, resources, command, after))
        job.record = record
        if not self.args.test_run:
            self.providers[model, group] = job

    def _add_profile(self, model: str, group: str) -> None:
        resources = resources_for(self.settings, model, "profile", self.args)
        folder = self._folder(model, "run_profile.py")
        config = self._config(model, group, "config")
        after = self._zero_shot(model, group, config, None)
        output = self.dir / f"{model}-{group}.profile.json"
        target = REPO / "results" / DATASET / config["model"]["name"] / "profile" / f"{group}.json"
        command = ["--publish", str(output), str(target), str(folder), "run_profile.py"]
        command += [str(self._save_config(model, group, config)), "--output", str(output)]
        for option in ("sources", "buildings", "windows"):
            if getattr(self.args, option) is not None:
                command += [f"--{option}", str(getattr(self.args, option))]
        record = {"profile": str(output)}
        self._add(Job(f"ctfb-{model}-profile-{group}", "profile", model, group, resources, command, after, None, record))

    def _add_full(self, model: str, group: str) -> None:
        label = "rehearse" if self.args.rehearse else "full"
        resources = resources_for(self.settings, model, label, self.args)
        folder = self._folder(model, "run.py")
        config = self._config(model, group, "config")
        name = config["model"]["name"]
        tuned = tuned_path(name, group)
        command_line_keys = [item.partition("=")[0] for item in self.args.set or []]
        queued_tune = self.tune_jobs.get((model, group))
        job_options = []
        if queued_tune:
            job_options = ["--tuned-config", queued_tune["best"], ",".join(command_line_keys), str(HERE / "resolve_config.py")]
            self.notes.append(f"{model}:{group}: tuned settings from job {queued_tune['id']}")
        elif self.args.tune_from:
            raise UserError(f"{model}:{group}: no production tuning job in the supplied manifests")
        elif tuned.exists():
            tuned_settings = yaml.safe_load(tuned.read_text())["model"]
            config["model"] = apply_tuned(config["model"], tuned_settings, command_line_keys)
            self.notes.append(f"{model}:{group}: tuned settings from {tuned}")
        elif self.args.rehearse or self.args.allow_untuned:
            path = model_config_path(self.settings, model, "config", group)
            self.notes.append(f"{model}:{group}: uses preset settings from {path.relative_to(REPO)}")
        else:
            raise UserError(f"{model}:{group} is not tuned ({tuned} is missing); --allow-untuned uses config/ as is")
        shards = int(resources["shards"])
        if not 1 <= shards <= N_BUILDINGS[label]:
            raise UserError(f"{model}: {shards} shards for {N_BUILDINGS[label]} buildings")

        root = REPO / "results" / DATASET / name / self.run_id
        few_shot = group.startswith("fs_")
        after: list[Job | str] = []
        if few_shot:
            after = self._zero_shot(model, group, config, root / zero_shot_twin(group) / "fit.json")
        if queued_tune and not Path(queued_tune["best"]).is_file():
            after.append(queued_tune["id"])
        base = [*job_options, str(folder), "run.py", str(self._save_config(model, group, config)), "--run-id", self.run_id]
        base += ["--split", "validation", "--subset"] if self.args.rehearse else ["--split", "test", "--allow-test"]
        prefix = f"ctfb-{model}-{label}"
        if not few_shot:
            fit = self._add(Job(f"{prefix}-fit-{group}", "fit", model, group, resources, [*base, "--stage", "fit"], after))
            self.providers[model, group] = fit
            after = [fit]
        # A few-shot model is fitted to the buildings of its shard, so its array tasks do both steps
        stage = "all" if few_shot else "predict"
        command = [*base, "--stage", stage, "--shard", f"SHARD/{shards}"]
        name_of_stage = "fit+predict" if few_shot else "predict"
        array = Job(f"{prefix}-{stage}-{group}", name_of_stage, model, group, resources, command, after, shards)
        self._add(array)
        merge_resources = resources | {"gpus": 0} | self.settings["defaults"]["merge"]
        merge = Job(f"{prefix}-merge-{group}", "merge", model, group, merge_resources, [*base, "--merge", str(shards)])
        merge.after = [array]
        merge.record = {"run_dir": str(root), "pairs": config["dataset"]["pair_id"]}
        self._add(merge)

    # -- output --
    def sbatch(self, job: Job) -> list[str]:
        r = job.resources
        command = ["sbatch", "--parsable", f"--job-name={job.name}", f"--account={r['account']}"]
        command += [f"--partition={r['partition']}", "--nodes=1", "--ntasks=1", f"--cpus-per-task={r['cpus']}"]
        command += [f"--mem={r['mem']}", f"--time={r['time']}"]
        if str(r["gpus"]) != "0":
            command.append(f"--gpus={r['gpus']}")
        if r.get("exclude"):
            command.append(f"--exclude={r['exclude']}")
        if job.array is not None:
            command.append(f"--array=0-{job.array - 1}%{r['max_parallel']}")
        command += ["--requeue", "--open-mode=append"]
        command.append(f"--output={self.dir / job.name}-{'%A_%a' if job.array is not None else '%j'}.out")
        if job.after:
            ids = [a if isinstance(a, str) else a.job_id or f"<{a.name}>" for a in job.after]
            command += [f"--dependency=afterok:{':'.join(ids)}", "--kill-on-invalid-dep=yes"]
        return [*command, str(HERE / "job.sh"), *job.command]

    def show(self) -> None:
        for note in self.notes:
            print(f"# {note}")
        for job in self.jobs:
            size = f"{job.array} x " if job.array is not None else ""
            r = job.resources
            gpus = "" if str(r["gpus"]) == "0" else f", GPU {r['gpus']}"
            print(f"\n# {job.name}: {size}{r['cpus']} CPUs{gpus}, {r['mem']}, {r['time']} on {r['partition']}")
            print(shlex.join(self.sbatch(job)))

    def submit(self) -> None:
        active = subprocess.run(["squeue", "--me", "-h", "-o", "%j"], capture_output=True, text=True, check=True)
        running = set(active.stdout.split())
        clash = [j.name for j in self.jobs if j.stage == "tune" and j.name in running]
        if clash:
            raise UserError(f"already in the queue: {', '.join(clash)}")
        self.dir.mkdir(parents=True)
        for path, config in self.files.items():
            path.write_text(yaml.safe_dump(config, sort_keys=False))
        for note in self.notes:
            print(note)
        for job in self.jobs:
            result = subprocess.run(self.sbatch(job), capture_output=True, text=True)
            if result.returncode:
                done = " ".join(j.job_id for j in self.jobs if j.job_id)
                hint = f" Jobs submitted before it: {done}" if done else ""
                raise UserError(f"sbatch refused {job.name}: {result.stderr.strip()}.{hint}")
            job.job_id = result.stdout.strip().split(";")[0]
            print(f"{job.job_id}  {job.name}", flush=True)
            self._write_records()
        print(f"\nLogs: {self.dir}\nRun ID: {self.run_id}\nStatus: {HERE / 'status.py'} {self.dir.name}")

    def _write_records(self) -> None:
        records = [
            {"id": j.job_id, "name": j.name, "stage": j.stage, "model": j.model, "group": j.group, "array": j.array}
            | j.record
            for j in self.jobs
            if j.job_id
        ]
        content = {"command": shlex.join(sys.argv), "run_id": self.run_id, "jobs": records}
        (self.dir / "jobs.json").write_text(json.dumps(content, indent=1))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Submit CTF4Buildings jobs to Slurm (see README.md)")
    parser.add_argument("mode", choices=["tune", "profile", "full"])
    parser.add_argument("targets", nargs="+", metavar="MODEL[:GROUP,...]", help="models in resources.yaml, or 'all'")
    parser.add_argument("--dry-run", action="store_true", help="print the sbatch commands, submit nothing")
    parser.add_argument("--run-id", help="name of the run; an existing name resumes that run (default: a timestamp)")
    parser.add_argument("--after", action="append", metavar="JOBID", help="start after this job has succeeded")
    parser.add_argument("--set", action="append", metavar="KEY=VALUE", help="change a model setting of the configs")

    group = parser.add_argument_group("resources (for all jobs of this call; defaults in resources.yaml)")
    group.add_argument("--partition")
    group.add_argument("--account")
    group.add_argument("--exclude", help="nodes to avoid; '' for none")
    group.add_argument("--gpus", help="as for sbatch: a count or type:count")
    group.add_argument("--cpus", type=int)
    group.add_argument("--mem")
    group.add_argument("--time", help="walltime, H:MM:SS")
    group.add_argument("--shards", type=int, help="full: number of building shards")
    group.add_argument("--max-parallel", type=int, help="full: shards running at once")

    group = parser.add_argument_group("tune")
    group.add_argument("--budget-minutes", type=float, help="time budget of the tuner (default: walltime - 10)")
    group.add_argument("--cpus-per-trial", type=int)
    group.add_argument("--gpus-per-trial", type=float)
    group.add_argument(
        "--data-cache",
        action=argparse.BooleanOptionalAction,
        help="share one copy of the source data between trials, in $TMPDIR",
    )
    group.add_argument("--retune", action="store_true", help="replace an existing tuned config")
    group.add_argument("--test-run", action="store_true", help="keep the best config in the log folder only")

    group = parser.add_argument_group("profile")
    group.add_argument("--sources", type=int, help="source columns to train on (0: all; default 12)")
    group.add_argument("--buildings", type=int, help="buildings to forecast (0: all; default 4)")
    group.add_argument("--windows", type=int, help="windows per building (0: all; default 64)")

    group = parser.add_argument_group("full")
    group.add_argument("--submit-full", action="store_true", help="really submit: READS THE PRIVATE YEAR-2 DATA")
    group.add_argument("--rehearse", action="store_true", help="same chain on Oct-Dec data of the tuning buildings")
    group.add_argument("--allow-untuned", action="store_true", help="use config/ for groups without a tuned config")
    group.add_argument(
        "--tune-from", action="append", type=Path, metavar="JOBS_JSON",
        help="wait for matching jobs in a tuning submission and use their exact saved settings",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.mode != "full" and (args.submit_full or args.rehearse or args.allow_untuned or args.tune_from):
        parser.error("--submit-full, --rehearse, --allow-untuned and --tune-from belong to full mode")
    if args.submit_full and args.rehearse:
        parser.error("--submit-full and --rehearse exclude each other")
    if args.mode != "tune" and (args.budget_minutes or args.retune or args.test_run):
        parser.error("--budget-minutes, --retune and --test-run belong to tune mode")
    try:
        submission = Submission(copy.deepcopy(args))
        reads_test = any("--allow-test" in job.command for job in submission.jobs)
        assert not reads_test or (args.mode == "full" and not args.rehearse)
        if args.dry_run or (reads_test and not args.submit_full):
            submission.show()
            reason = "dry run" if args.dry_run else "full mode reads the private year-2 data and needs --submit-full"
            print(f"\nNothing submitted: {reason}")
        else:
            submission.submit()
    except UserError as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
