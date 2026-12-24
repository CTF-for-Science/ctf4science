"""Tests of the rules that stop tuning trials."""

import json
import math
import time
from types import SimpleNamespace

import pytest

from ctf4science import trial_control as tc


@pytest.fixture
def clock(monkeypatch):
    """Replace the module's clock by a number that the test sets."""
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(tc, "time", SimpleNamespace(time=lambda: clock.now))
    return clock


def start(folder, name, max_steps=1000, **options):
    control = tc.TrialControl(folder, name, stop_weak=True, **options)
    control.begin(max_steps)
    return control


def test_nothing_is_stopped_outside_of_a_search():
    control = tc.current()
    control.begin(100)
    for step in range(10, 100, 10):
        control.check_time()
        control.report(step, 1e9, 0.0)
    control.finish(1e9)


def test_activate_ends_with_its_block(tmp_path):
    control = tc.TrialControl(tmp_path, "a")
    with tc.activate(control):
        assert tc.current() is control
    assert tc.current() is not control


@pytest.mark.parametrize(
    ("n_better", "n_trials", "weak"),
    [
        (2, 3, False),
        (1, 4, False),
        (2, 4, True),
        (1, 6, False),
        (2, 6, True),
        (2, 7, False),
        (3, 9, True),
        (33, 100, False),
    ],
)
def test_the_best_third_goes_on(n_better, n_trials, weak):
    errors = [0.0] * n_better + [1.0] + [2.0] * (n_trials - n_better - 1)
    assert tc.is_weak(1.0, errors) == weak


def test_equal_trials_go_on():
    assert not tc.is_weak(1.0, [1.0] * 10)


def test_weak_trials_stop_at_the_comparison_points(tmp_path):
    for i in range(3):  # the first trials have too few others to be compared with
        control = start(tmp_path, f"t{i}")
        control.report(100, 9.0, 0.0)
        control.report(200, float(i), 0.0)
        control.report(600, float(i), 0.0)
    weak = start(tmp_path, "weak")
    weak.report(199, 5.0, 0.0)  # before the first point
    with pytest.raises(tc.TrialStopped, match=r"3 of 4 trials are better") as stopped:
        weak.report(200, 5.0, 0.0)
    assert stopped.value.outcome == tc.STOPPED_EARLY
    # Good at the first point, weak at the second. In between, nothing is compared.
    fades = start(tmp_path, "fades")
    fades.report(200, 0.5, 0.0)
    fades.report(400, 5.0, 0.0)
    with pytest.raises(tc.TrialStopped, match="at 60%"):
        fades.report(600, 5.0, 0.0)


def test_trials_are_compared_at_the_same_share_of_their_steps(tmp_path):
    for i, max_steps in enumerate((100, 1000, 5000)):
        control = start(tmp_path, f"t{i}", max_steps)
        control.report(max_steps // 10, 0.0, 0.0)
        control.report(max_steps // 5, 2.0, 0.0)
    start(tmp_path, "t3", 400).report(80, 1.0, 0.0)
    assert {json.loads(p.read_text()) for p in (tmp_path / "comparisons" / "0.2").iterdir()} == {1.0, 2.0}


def test_a_trial_that_converged_counts_at_later_points(tmp_path):
    for i in range(3):
        start(tmp_path, f"t{i}").finish(1.0)
    with pytest.raises(tc.TrialStopped):
        start(tmp_path, "weak").report(700, 2.0, 0.0)


def test_a_resumed_trial_is_not_compared_again(tmp_path):
    start(tmp_path, "resumed").report(200, 5.0, 0.0)
    for i in range(5):
        start(tmp_path, f"t{i}").report(200, 1.0, 0.0)
    start(tmp_path, "resumed").report(200, 5.0, 0.0)
    assert len(list((tmp_path / "comparisons" / "0.2").iterdir())) == 6


def test_slow_trials_stop_themselves(tmp_path, clock):
    # After 20 steps, 980 steps of 10 s with the safety margin and the validation (60 s) need 10,350 s
    for time_left, stops in ((10_300, True), (10_400, False)):
        control = start(tmp_path, f"t{time_left}")
        clock.now += 5000  # a slow start does not count
        control.report(10, 1.0, 0.0)
        clock.now += 100
        control.deadline = clock.now + time_left
        if stops:
            with pytest.raises(tc.TrialStopped) as stopped:
                control.report(20, 1.0, 0.0)
            assert stopped.value.outcome == tc.OUT_OF_TIME
        else:
            control.report(20, 1.0, 0.0)


def test_projection_of_a_resumed_trial_uses_its_own_speed(tmp_path, clock):
    control = tc.TrialControl(tmp_path, "resumed", deadline=clock.now + 700)
    control.begin(1000)
    control.report(900, 1.0, 0.0)
    clock.now += 50  # 10 steps in 50 s, so the other 90 need 450 s
    control.report(910, 1.0, 0.0)


def test_time_is_kept_for_the_validation(tmp_path, clock):
    control = tc.TrialControl(tmp_path, "t", deadline=clock.now + 1000)
    control.n_forecasts = 2000
    control.begin(100)
    control.report(1, 1.0, 0.1)  # the validation needs 200 s, times 1.5, plus 60 s
    clock.now += 639
    control.check_time()
    clock.now += 2
    with pytest.raises(tc.TrialStopped) as stopped:
        control.check_time()
    assert stopped.value.outcome == tc.OUT_OF_TIME


def test_records(tmp_path):
    assert tc.load_records(tmp_path) == []
    tc.save_record(tmp_path, "b", {"seconds": 1.5})
    assert tc.load_records(tmp_path) == [{"seconds": 1.5}]


def test_search_clock_continues_after_an_interruption(tmp_path, monkeypatch):
    monkeypatch.setattr(tc.SearchClock, "INTERVAL_S", 0.01)
    path = tmp_path / "seconds.json"
    path.write_text("100")
    clock = tc.SearchClock(path)
    with clock:
        time.sleep(0.2)
        assert json.loads(path.read_text()) >= 100.0  # written while the search is running
    assert 100.2 <= clock.seconds() < 110
    assert math.isclose(json.loads(path.read_text()), clock.seconds(), abs_tol=1)
