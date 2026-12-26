"""Forecasting contract tests and parity with the cached native checkpoint."""

from types import SimpleNamespace

import numpy as np
import pytest
import timesfm3_buildings as model


def make_windows(horizon):
    rng = np.random.default_rng(8)
    steps = 96 + horizon
    inputs = rng.uniform(0, 1, (3, steps, 2, 5)).astype(np.float32)
    inputs[..., :2] *= 500
    inputs[..., 2] += 275
    inputs[..., 3] += 293
    lookback = inputs[:, :96]
    future = inputs[:, 96:, :, model.COVARIATES] if horizon > 1 else None
    lookback.setflags(write=False)
    if future is not None:
        future.setflags(write=False)
    return lookback, future


class RecordingForecaster:
    def __init__(self):
        self.calls = []

    def predict_batch(self, contexts, horizon, past_only_covariates, past_future_covariates):
        self.calls.append((contexts, past_only_covariates, past_future_covariates))
        for context in contexts:
            yield SimpleNamespace(forecast=context[-1] + np.arange(horizon, dtype=np.float32) / 8)


@pytest.mark.parametrize("horizon", [1, 96])
def test_uses_native_forecaster_with_correct_window_alignment(monkeypatch, horizon):
    forecaster = RecordingForecaster()
    loaded = []

    def load(batch_size):
        loaded.append(batch_size)
        return forecaster

    monkeypatch.setattr(model, "load_forecaster", load)
    wrapper = model.TimesFMModel({"model": {"batch_size": 7}}, SimpleNamespace(horizon=horizon))
    lookback, future = make_windows(horizon)
    wrapper.fit([])
    result = wrapper.predict(lookback, future, np.arange(2))

    assert loaded == [7]
    assert wrapper.setting_independent
    assert result.shape == (3, horizon, 2)
    assert result.dtype == np.float32
    expected = lookback[:, -1:, :, model.TARGET] + np.arange(horizon, dtype=np.float32)[None, :, None] / 8
    np.testing.assert_array_equal(result, expected)

    (targets, past_only, past_future), = forecaster.calls
    for window, building in np.ndindex(3, 2):
        i = window * 2 + building
        native_past = lookback[window, :, building, :][:, model.COVARIATES].T
        np.testing.assert_array_equal(targets[i], lookback[window, :, building, model.TARGET])
        if future is None:
            assert past_future is None
            np.testing.assert_array_equal(past_only[i], native_past)
        else:
            assert past_only is None
            native_future = future[window, :, building, :].T
            np.testing.assert_array_equal(past_future[i], np.concatenate((native_past, native_future), axis=1))


@pytest.mark.parametrize("horizon", [1, 96])
def test_rejects_unavailable_or_missing_future_covariates(monkeypatch, horizon):
    monkeypatch.setattr(model, "load_forecaster", lambda _: RecordingForecaster())
    wrapper = model.TimesFMModel({"model": {}}, SimpleNamespace(horizon=horizon))
    lookback, _ = make_windows(horizon)
    future = np.zeros((3, 1, 2, len(model.COVARIATES))) if horizon == 1 else None
    with pytest.raises(ValueError, match="Future covariates"):
        wrapper.predict(lookback, future, np.arange(2))


@pytest.mark.parametrize("horizon", [1, 96])
def test_cached_checkpoint_matches_individual_native_forecasts(horizon):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("timesfm3")
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(try_to_load_from_cache(model.REPO, "model.safetensors", revision=model.REVISION), str):
        pytest.skip("requires the pinned TimesFM-3 checkpoint from setup_env.sh")

    wrapper = model.TimesFMModel({"model": {"batch_size": 4}}, SimpleNamespace(horizon=horizon))
    lookback, future = make_windows(horizon)
    batched = wrapper.predict(lookback, future, np.arange(2))
    individual = []
    for window, building in np.ndindex(3, 2):
        past = lookback[window, :, building, :]
        observed = past[:, model.COVARIATES].T
        past_only, past_future = observed, None
        if future is not None:
            supplied = future[window, :, building, :].T
            past_only, past_future = None, np.concatenate((observed, supplied), axis=1)
        output = wrapper.forecaster.predict(
            past[:, model.TARGET],
            horizon,
            past_only_covariates=past_only,
            past_future_covariates=past_future,
        )
        individual.append(output.forecast)
    expected = np.stack(individual).reshape(3, 2, horizon).transpose(0, 2, 1)
    np.testing.assert_allclose(batched, expected, rtol=0, atol=5e-3)
