r"""Early stopping and time limits of tuning trials, decided inside the trial that trains.

`ctf4science.tune_module` activates a `TrialControl` for each trial. A model that trains in steps asks for it
with `current` and reports its progress; it needs no other knowledge of the tuner. Outside of a tuning run,
`current` returns a control that never stops anything.

The trials of a search run in separate processes and share what they know through small files in the search's
output directory. Each file has a single writer, so the trials need no locks, and an interrupted search finds
everything again when it resumes.
"""

import contextlib
import json
import math
import os
import threading
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any, Self

# Outcomes of a trial
COMPLETED = "completed"
STOPPED_EARLY = "stopped_early"
OUT_OF_TIME = "out_of_time"
FAILED = "failed"
OUTCOMES = (COMPLETED, STOPPED_EARLY, OUT_OF_TIME, FAILED)

# Successive halving: a trial is compared with the others at these shares of its training steps, ...
COMPARISON_POINTS = (0.2, 0.6)
# ... goes on if it is among the best 1/3 of the trials that got there, ...
REDUCTION_FACTOR = 3
# ... and is never stopped by a comparison of fewer trials than this, itself included.
MIN_TRIALS = 4

# The remaining training time is projected with this safety factor
TRAINING_SAFETY = 1.05
# Time kept for the validation after training: this many times its projected time, plus fixed seconds
VALIDATION_SAFETY = 1.5
VALIDATION_FIXED_S = 60


class TrialStopped(Exception):
    r"""Ends a trial that should not go on.

    Parameters
    ----------
    outcome : str
        `STOPPED_EARLY` or `OUT_OF_TIME`.
    reason : str
        Explanation for the log.
    """

    def __init__(self, outcome: str, reason: str) -> None:
        super().__init__(reason)
        self.outcome = outcome


def write_json(path: Path, content: Any) -> None:
    r"""Write a JSON file under a temporary name and rename it, so that readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    # Ray may choose settings as NumPy numbers
    temporary.write_text(json.dumps(content, indent=1, default=lambda number: number.item()))
    temporary.replace(path)


def is_weak(error: float, all_errors: list[float]) -> bool:
    r"""Return whether a trial's error is outside of the best third of `all_errors` (which include its own)."""
    if len(all_errors) < MIN_TRIALS:
        return False
    n_better = sum(other < error for other in all_errors)
    return n_better >= math.ceil(len(all_errors) / REDUCTION_FACTOR)


class TrialControl:
    r"""Decides whether a training trial goes on.

    Without arguments it never stops anything.

    Parameters
    ----------
    search_dir : Path, optional
        Output directory of the search, shared by its trials.
    trial_id : str, optional
        Name of this trial's files.
    deadline : float, optional
        Time (as in ``time.time()``) by which the trial must have finished.
    stop_weak : bool, optional
        Whether to compare the trial with the others and stop it if it is weak.
    """

    def __init__(
        self,
        search_dir: Path | None = None,
        trial_id: str = "",
        deadline: float | None = None,
        stop_weak: bool = False,
    ) -> None:
        self.search_dir = search_dir
        self.trial_id = trial_id
        self.deadline = math.inf if deadline is None else deadline
        self.stop_weak = stop_weak
        self.n_forecasts = 0  # forecasts due after training, set by the runner
        self.max_steps = 0
        self._first_report: tuple[int, float] | None = None  # step and time
        self._validation_seconds = float(VALIDATION_FIXED_S)

    def begin(self, max_steps: int) -> None:
        r"""Announce that training starts or resumes, with `max_steps` steps in total."""
        self.max_steps = max_steps
        self._first_report = None
        if self.search_dir is not None:
            reports_progress_path(self.search_dir).touch()

    def check_time(self) -> None:
        r"""Stop the trial if the time left is only enough for the validation. Cheap: call it at every step."""
        if time.time() + self._validation_seconds > self.deadline:
            raise TrialStopped(OUT_OF_TIME, "the search's time is over")

    def report(self, step: int, error: float, seconds_per_forecast: float) -> None:
        r"""Report the held-out error after `step` steps, if training is to go on; stop the trial if it should not.

        From the second report on, the speed since the first one tells when the trial would finish. The steps before
        the first report are slower, because the GPU libraries warm up.

        Parameters
        ----------
        step : int
            Steps done.
        error : float
            Best held-out error so far, lower is better. It must come from training data only.
        seconds_per_forecast : float
            Measured time to forecast one window, from which the time of the validation is projected.
        """
        self._validation_seconds = VALIDATION_FIXED_S + VALIDATION_SAFETY * self.n_forecasts * seconds_per_forecast
        for share in COMPARISON_POINTS:
            if step >= share * self.max_steps:
                self._compare(share, error)
        now = time.time()
        if self._first_report is None:
            self._first_report = step, now
            return
        first_step, first_time = self._first_report
        seconds_per_step = (now - first_time) / (step - first_step)
        training = TRAINING_SAFETY * seconds_per_step * (self.max_steps - step)
        late = now + training + self._validation_seconds - self.deadline
        if late > 0:
            raise TrialStopped(OUT_OF_TIME, f"it would finish {late / 60:.1f} min after the search's time is over")

    def finish(self, error: float) -> None:
        r"""Report the final held-out error.

        Training may end before the later comparison points. The error would not have changed any more, so it also counts
        there, and the other trials are compared with it.
        """
        for share in COMPARISON_POINTS:
            self._record(share, error)

    def _record(self, share: float, error: float) -> bool:
        r"""Save the error at a comparison point; return False if it is there already, or if nothing is compared."""
        if not self.stop_weak or self.search_dir is None:
            return False
        path = self.search_dir / "comparisons" / f"{share:g}" / f"{self.trial_id}.json"
        if path.exists():
            return False
        write_json(path, error)
        return True

    def _compare(self, share: float, error: float) -> None:
        r"""Compare the trial with the others at a comparison point, the first time that it gets there."""
        if not self._record(share, error):
            return
        assert self.search_dir is not None
        folder = self.search_dir / "comparisons" / f"{share:g}"
        errors = [json.loads(path.read_text()) for path in folder.glob("*.json")]
        if is_weak(error, errors):
            n_better = sum(other < error for other in errors)
            raise TrialStopped(
                STOPPED_EARLY,
                f"held-out error {error:.6g} at {share:.0%} of the steps, {n_better} of {len(errors)} trials are better",
            )


def reports_progress_path(search_dir: Path) -> Path:
    r"""Return the file whose existence tells that the search's model reports its progress."""
    return search_dir / "reports_progress"


_current = TrialControl()


def current() -> TrialControl:
    r"""Return the control of the trial that runs in this process."""
    return _current


@contextlib.contextmanager
def activate(control: TrialControl) -> Generator[None]:
    r"""Make `control` the current one within a ``with`` block."""
    global _current
    previous, _current = _current, control
    try:
        yield
    finally:
        _current = previous


# ---------------------------------------------------------------------------
# Records of a search
# ---------------------------------------------------------------------------
def save_record(search_dir: Path, trial_id: str, record: dict[str, Any]) -> None:
    r"""Save the outcome, settings and duration of a trial that has ended."""
    write_json(search_dir / "trials" / f"{trial_id}.json", record)


def load_records(search_dir: Path) -> list[dict[str, Any]]:
    r"""Return the records of all trials that have ended."""
    return [json.loads(path.read_text()) for path in sorted((search_dir / "trials").glob("*.json"))]


class SearchClock:
    r"""Measures how long a search has been running, over all its jobs if it was interrupted.

    Within a ``with`` block, a thread writes the time to a file every `INTERVAL_S` seconds.

    Parameters
    ----------
    path : Path
        File with the elapsed seconds.
    """

    INTERVAL_S = 30

    def __init__(self, path: Path) -> None:
        self.path = path
        self.earlier = float(json.loads(path.read_text())) if path.exists() else 0.0
        self._start = time.time()
        self._ended = threading.Event()
        self._thread = threading.Thread(target=self._keep_writing, daemon=True)

    def seconds(self) -> float:
        r"""Return the time that the search has taken so far."""
        return self.earlier + time.time() - self._start

    def _keep_writing(self) -> None:
        while not self._ended.wait(self.INTERVAL_S):
            write_json(self.path, round(self.seconds(), 1))

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exception: object) -> None:
        self._ended.set()
        self._thread.join()
        write_json(self.path, round(self.seconds(), 1))
