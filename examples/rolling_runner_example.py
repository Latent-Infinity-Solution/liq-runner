"""Example showing rolling runner wiring with dummy components."""

from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal

import polars as pl

from liq.core import Bar, OrderRequest, OrderSide, OrderType, PortfolioState
from liq.datasets import WalkForwardSplit
from liq.risk.config import MarketState, RiskConfig
from liq.runner.runner import run_rolling
from liq.signals import Signal
from liq.signals.output import SignalOutput
from liq.sim.config import ProviderConfig, SimulatorConfig
from liq.sim.simulator import Simulator


class ExampleStrategy:
    def fit(self, features: pl.DataFrame, labels: pl.Series | None = None) -> None:
        _ = (features, labels)

    def predict(self, features: pl.DataFrame) -> SignalOutput:
        # The runner supplies validation outcomes; predictions need no labels.
        return SignalOutput(scores=pl.Series([0.9] * len(features)))


class ExampleRiskEngine:
    def process_signals(
        self,
        signals: Sequence[Signal],
        portfolio: PortfolioState,
        market: MarketState,
        config: RiskConfig,
    ):
        _ = (portfolio, market, config)
        signal = signals[0]
        return type(
            "Res",
            (),
            {
                "orders": [
                    OrderRequest(
                        symbol=signal.symbol,
                        quantity=Decimal("1"),
                        side=OrderSide.BUY,
                        order_type=OrderType.MARKET,
                        timestamp=signal.timestamp,
                    )
                ]
            },
        )


class ExampleBars:
    def __init__(self, bars):
        self._bars = bars

    def get_bars(self, split: slice):
        return self._bars[split]


class ExamplePortfolioProvider:
    def __init__(self, ts: datetime):
        self.ts = ts

    def get_portfolio(self, split: slice) -> PortfolioState:
        _ = split
        return PortfolioState(cash=Decimal("10000"), positions={}, timestamp=self.ts)


def example_sim_factory() -> Simulator:
    cfg = SimulatorConfig()
    provider = ProviderConfig(
        name="example",
        asset_classes=["crypto"],
        fee_model="ZeroCommission",
        slippage_model="VolumeWeighted",
    )
    return Simulator(provider_config=provider, config=cfg)


def build_bars() -> list[Bar]:
    ts = datetime(2024, 1, 1, tzinfo=UTC)
    return [
        Bar(
            symbol="BTC_USDT",
            timestamp=ts,
            open=Decimal("10"),
            high=Decimal("10"),
            low=Decimal("10"),
            close=Decimal("10"),
            volume=Decimal("1"),
        )
        for _ in range(9)
    ]


def main() -> None:
    features = pl.DataFrame({"f": [1, 2, 3, 4, 5, 6, 7, 8, 9]})
    labels = pl.Series([0, 1, 0, 1, 0, 1, 0, 1, 0])
    # Labels mature one row later, so each window is separated by a one-row gap.
    splits = [
        WalkForwardSplit(train=slice(0, 3), validate=slice(4, 6), test=slice(7, 9), embargo_bars=1)
    ]
    results = run_rolling(
        features=features,
        labels=labels,
        strategy=ExampleStrategy(),
        risk_engine=ExampleRiskEngine(),
        simulator_factory=example_sim_factory,
        bars_provider=ExampleBars(build_bars()),
        portfolio_provider=ExamplePortfolioProvider(datetime(2024, 1, 1, tzinfo=UTC)),
        risk_config=RiskConfig(),
        splits=splits,
        label_horizon_bars=1,
    )
    for fold in results:
        print("Threshold", fold.threshold, "Metrics", fold.metrics)


if __name__ == "__main__":
    main()
