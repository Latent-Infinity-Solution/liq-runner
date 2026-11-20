import polars as pl
import pytest

from liq.runner.calibration_adapter import calibrate_signal_output, select_threshold
from liq.signals.output import SignalOutput


def test_calibrate_signal_output_returns_params() -> None:
    sig = SignalOutput(scores=pl.Series([0.1, 0.9]), labels=pl.Series([0, 1]))
    res = calibrate_signal_output(sig)
    assert "temperature" in res.params


def test_select_threshold_runs() -> None:
    sig = SignalOutput(scores=pl.Series([0.1, 0.9]), labels=pl.Series([0, 1]))
    diag = select_threshold(sig, min_precision=0.1)
    assert 0 < diag.threshold < 1


@pytest.mark.parametrize("adapter", [calibrate_signal_output, select_threshold])
def test_adapters_refuse_missing_labels_instead_of_zero_filling(adapter) -> None:
    with pytest.raises(ValueError, match="requires outcome labels"):
        adapter(SignalOutput(scores=pl.Series([0.1, 0.9])))


@pytest.mark.parametrize("adapter", [calibrate_signal_output, select_threshold])
def test_adapters_refuse_null_outcomes_instead_of_dropping_them(adapter) -> None:
    with pytest.raises(ValueError, match="null outcome labels"):
        adapter(SignalOutput(scores=pl.Series([0.9, 0.8]), labels=pl.Series([1, None])))
