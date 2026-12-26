# liq-runner
As part of the Latent Infinity Quant (LIQ) ecosystem, `liq-runner` orchestrates high-level experiments like parameter sweeps, walk-forward validation, and results logging.

## Rolling strategy runner (work in progress)

The rolling runner coordinates strategy training, calibration/EV thresholding, risk sizing, simulation, and metrics:

- **Inputs**: features/labels, strategy (`liq-signals`), risk config (`liq-risk`), bars (`liq-data`/`liq-store`), sim config (`liq-sim`).
- **Processing**:
  1) Validate every explicit `WalkForwardSplit` train → validate → test fold before any fold runs.
  2) Fit strategy on train only and predict validation, then test, as `SignalOutput`.
  3) Fit temperature on the validation prefix (optional) and select the EV threshold on the full validation window (`liq-sim.calibration`), using the supplied validation labels; freeze both before test prediction.
  4) Filter actionable signals with `threshold_cfg.max_signals_per_symbol` (default: `1` to preserve strongest-signal-per-symbol behavior; `null` keeps all above-threshold signals).
  5) Size orders via `liq-risk` policy.
  6) Simulate via `liq-sim` (with funding/slippage/risk caps).
  7) Summarize metrics via `liq-metrics`.
- **Outputs**: fold thresholds/params, sim diagnostics (funding/slippage/rejections), metrics, and `split_metadata` recording actual bounds, gaps, embargo/label horizon, calibration window and selection provenance.

Split and selection contract (rejected with `ValueError` before any fit, prediction, provider access or simulation):

- `splits` is required; there is no implicit split generation. `rolling_splits` remains a two-way helper and is never expanded into train/validate/test.
- Windows must be nonempty, in-bounds, contiguous (`step` 1) integer slices with explicit start/stop, in chronological train → validate → test order without overlap. Boundaries are validated, never clamped or shifted.
- `label_horizon_bars` (required) declares that the label at row `t` matures at row `t + label_horizon_bars` (`0` for labels known at their own row). Both train → validate and validate → test gaps must be at least `max(split.embargo_bars, label_horizon_bars)` rows, so no training or validation label matures at or after the next window starts. Gaps count rows of `features`; for `(timestamp, symbol)` panels convert bars to rows.
- `calibration_split` (explicit `0` is preserved; range `[0, 1]`): `0` fits no temperature and selects the threshold on raw validation scores; `> 0` fits temperature on that validation prefix and applies it unchanged to validation and test scores. `labels` must align row-for-row with `features` and have no nulls in validation windows; they take precedence over prediction-attached labels and are encoded as `label > 0` for binary calibration and threshold selection.
- Test labels feed reporting (`oos_auc`) only; only the test window is simulated.

Usage sketch:
```python
import polars as pl
from liq.datasets import WalkForwardSplit
from liq.runner.runner import run_rolling
from liq.risk.config import RiskConfig

# strategy implements fit/predict -> SignalOutput
# bars_provider / portfolio_provider supply bars and initial PortfolioState per fold

results = run_rolling(
    features=pl.DataFrame({"f": [1, 2, 3]}),
    labels=pl.Series([0, 1, 0]),
    strategy=my_strategy,
    risk_engine=my_risk_engine,
    simulator_factory=my_sim_factory,
    bars_provider=my_bars_provider,
    portfolio_provider=my_portfolio_provider,
    risk_config=RiskConfig(),
    splits=[WalkForwardSplit(train=slice(0, 1), validate=slice(1, 2), test=slice(2, 3))],
    label_horizon_bars=0,  # labels known at their own row; forward labels need wider gaps
)
for fold in results:
    print(fold.threshold, fold.metrics)
```

## Pipeline CLI (spec validation + dry-run)

Use the CLI to validate pipeline specs and preview stage order without running any model code.

```bash
uv run python -m liq.runner.cli --spec examples/pipeline.json --dry-run --print-hash
```

See `examples/rolling_runner_example.py` for a runnable end-to-end dummy wiring.

## FX-Fix fixed LIQ-data checks

Run the fixed FX-Fix LIQ-data checks through the runner's owned-runtime helper:

```bash
liq-runner --fx-fix-liq-data-fixed-checks --runtime-root /path/to/owned-runtime
```

This mode runs only the three fixed LIQ-data selectors and validates their diagnostic receipt. It is not a full project test suite; run the configured project suites separately to enforce their coverage thresholds.

## Cost book and run provenance

Execution costs are resolved from the central cost book by scenario name —
never inlined in pilot code:

```python
from liq.runner import INTRADAY_CAMPAIGN_COST_BOOK_V1, build_run_provenance

scenario = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("spy_qqq_base_v1")
provenance = build_run_provenance(
    run_id="run_0001",
    code_hash=code_hash,
    config_hash=config_hash,
    cost_scenario_id="spy_qqq_base_v1",
    periods_touched=[("2015-01-01", "2022-12-31")],
    seeds={"global": 42},
)
provenance.write_json(artifact_dir / "provenance.json")
```

An unknown or unnamed scenario raises `UnknownCostScenarioError` before any
data is touched — both in `build_run_provenance` and in
`PipelineSpec.validate()` when a stage config carries a `cost_scenario` key.
The resolved scenario id and cost-book version are recorded in provenance.

Before writing a signal-bearing run, reconcile every provenance period to a
citable guarded read for the same dataset:

```python
from liq.runner import reconcile_periods_touched

reconcile_periods_touched(
    provenance,
    periods_by_dataset={"oanda_fx": [("2015-01-01", "2022-12-31")]},
    guarded_windows_by_dataset={"oanda_fx": guarded_oanda_windows},
)
```

The reconciliation gate rejects invalid dates, unattributed provenance periods,
and reads from a different dataset. Supply guarded windows filtered to the same
arm and research-purpose ledger entries; `dev_smoke` cannot provide citable
coverage. This final check complements guarded access at read time—it does not
replace it.

## Immutable run artifacts

`liq.runner.artifact_bundle.write_run_bundle` accepts a run root, `RunProvenance`,
and a mapping of single-component filenames to bytes. Supply `periods_by_dataset`
and eligible `guarded_windows_by_dataset` from the same arm's usage ledger.
It reconciles periods before creating the run directory and refuses existing runs,
reserved names, and case-colliding filenames. Each completed bundle includes
`provenance.json` and `artifact-manifest.json` with SHA-256 hashes of every payload.
The completion manifest is published last; a failed write leaves an incomplete
directory for diagnosis. Callers must still enforce the registered artifact contract
and data-access authorization.

## Pipeline/Drift utilities

- `PipelineManager` + `Orchestrator`: apply persisted feature pipelines (from liq-features) without refitting.
- `DriftManager`: interpret drift statistics (from liq-features) to reduce sizing or trigger retrain.

Usage sketch:
```python
from liq.runner import Orchestrator, PipelineState
from liq.features.pipeline import FeaturePipeline

orch = Orchestrator(FeaturePipeline.from_dict)
ctx = PipelineState(
    data=FeaturePipeline(model_type="nn").fit_transform([1, 2, 3]) or {}
)  # placeholder state
drift_action = orch.evaluate_drift([0.3])
```

## Operational Notes (Stage 6 hardening)

- `run_rolling` validates explicit fold geometry, embargo and label maturity before any
  side effect and enforces deterministic `FoldResult.slice_id` propagation to
  downstream fitness caches.
- `fold.slice_id` is used directly by the evolution cache key; mismatched split
  generation between runner and evaluator is treated as an integration bug and should
  surface as cache misses or explicit contract violations.
- Strategy pipeline errors are normalized into runner-level exceptions:
  - missing bars/features for a fold
  - invalid risk/sizing output
  - failed strategy fitting/prediction
- For drift events, pipeline state should be regenerated before continuing with stale
  strategy snapshots.
