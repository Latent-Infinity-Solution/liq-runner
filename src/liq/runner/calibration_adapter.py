"""Adapters to bridge SignalOutput to liq-sim calibration utilities."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import polars as pl

from liq.signals.output import SignalOutput
from liq.sim.calibration import (
    CalibrationResult,
    ThresholdDiagnostics,
    ev_threshold_search,
    temperature_scale,
)


@dataclass(frozen=True)
class CalibratedScores:
    scores: object
    params: dict
    threshold: float | None = None
    diagnostics: ThresholdDiagnostics | None = None


def _outcome_labels(signal_output: SignalOutput) -> pl.Series:
    labels = signal_output.labels
    if labels is None:
        raise ValueError("supervised calibration/threshold selection requires outcome labels")
    if labels.null_count():
        raise ValueError("supervised calibration/threshold selection refuses null outcome labels")
    return labels


def calibrate_signal_output(signal_output: SignalOutput) -> CalibrationResult:
    """Calibrate SignalOutput scores using temperature scaling against its labels."""
    return temperature_scale(signal_output.scores, _outcome_labels(signal_output))


def select_threshold(
    signal_output: SignalOutput,
    *,
    min_precision: float | None = None,
    min_recall: float | None = None,
    min_trades: int | None = None,
    target_ev: float | None = None,
    grid: Iterable[float] | None = None,
) -> ThresholdDiagnostics:
    """Run EV-based threshold search on SignalOutput against its labels."""
    return ev_threshold_search(
        signal_output.scores,
        _outcome_labels(signal_output),
        min_precision=min_precision,
        min_recall=min_recall,
        min_trades=min_trades,
        target_ev=target_ev,
        grid=grid,
    )
