"""Tests for the central cost book."""

import pytest

from liq.runner.cost_book import (
    INTRADAY_CAMPAIGN_COST_BOOK_V1,
    CostBook,
    CostScenario,
    UnknownCostScenarioError,
)


class TestCostBookResolution:
    def test_resolve_known_scenario(self) -> None:
        scenario = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("spy_qqq_base_v1")
        assert isinstance(scenario, CostScenario)
        assert scenario.scenario_id == "spy_qqq_base_v1"
        assert scenario.surface == "spy_qqq"
        assert scenario.params["per_side_bps"] == 0.5

    def test_unknown_scenario_raises(self) -> None:
        with pytest.raises(UnknownCostScenarioError, match="no_such_scenario"):
            INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("no_such_scenario")

    def test_unnamed_scenario_raises(self) -> None:
        with pytest.raises(UnknownCostScenarioError, match="empty"):
            INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("")

    def test_error_lists_known_scenarios(self) -> None:
        with pytest.raises(UnknownCostScenarioError, match="spy_qqq_base_v1"):
            INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("typo")

    def test_book_has_version(self) -> None:
        assert INTRADAY_CAMPAIGN_COST_BOOK_V1.version == "intraday_campaign_v1"


class TestCampaignScenarios:
    """The default book encodes the campaign cost table."""

    @pytest.mark.parametrize(
        "scenario_id",
        [
            "spy_qqq_base_v1",
            "spy_qqq_stress_3x_v1",
            "spy_qqq_auction_slip_1bp_v1",
            "spy_qqq_auction_slip_2bp_v1",
            "spy_qqq_auction_slip_5bp_v1",
            "agg_etf_base_v1",
            "agg_etf_stress_2x_v1",
            "single_name_us_base_v1",
            "single_name_us_long_only_v1",
            "single_name_us_long_only_stress_30_v1",
            "single_name_us_stress_30_v1",
            "single_name_us_stress_40_v1",
            "single_name_us_ts_optimistic_v1",
            "single_name_us_ts_base_v1",
            "single_name_us_ts_stress_v1",
            "participation_ts_base_v1",
            "oanda_fixed_spread_table_v1",
            "oanda_london_open_1p5x_v1",
            "oanda_fix_window_1p5x_v1",
            "oanda_stress_2x_v1",
            "binance_spot_base_v1",
            "binance_perp_optimistic_v1",
            "binance_perp_middle_v1",
            "binance_perp_stress_v1",
            "coinbase_spot_maker_maker_v1",
            "coinbase_spot_base_v1",
            "coinbase_spot_taker_taker_v1",
            "cme_micro_crypto_tradestation_tiered_base_v1",
            "cme_micro_crypto_tradestation_tiered_stress_v1",
        ],
    )
    def test_scenario_present(self, scenario_id: str) -> None:
        scenario = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve(scenario_id)
        assert scenario.scenario_id == scenario_id
        assert scenario.description

    def test_spy_stress_is_three_times_base(self) -> None:
        base = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("spy_qqq_base_v1")
        stress = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("spy_qqq_stress_3x_v1")
        assert stress.params["per_side_bps"] == 3 * base.params["per_side_bps"]

    def test_agg_etf_costs_base_pinned_and_stress_2x(self) -> None:
        base = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("agg_etf_base_v1")
        stress = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("agg_etf_stress_2x_v1")
        assert base.params["per_side_bps"] == 1.0  # pinned all-in proxy
        assert stress.params["per_side_bps"] == 2 * base.params["per_side_bps"]
        assert base.params["source_as_of"] == "2026-08-12"
        assert str(base.params["product_page_url"]).startswith("https://www.ishares.com/")

    def test_single_name_includes_hedge_leg(self) -> None:
        base = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("single_name_us_base_v1")
        assert base.params["round_trip_bps"] == 20.0
        assert base.params["hedge_per_side_bps"] == 0.5

    def test_single_name_long_only_has_no_hedge_leg(self) -> None:
        base = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("single_name_us_long_only_v1")
        stress = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("single_name_us_long_only_stress_30_v1")
        assert base.params["round_trip_bps"] == 20.0
        assert stress.params["round_trip_bps"] == 30.0
        assert "hedge_per_side_bps" not in base.params
        assert "hedge_per_side_bps" not in stress.params

    def test_cost20bps_rt_is_the_preregistered_calibration_bucket(self) -> None:
        """The scenario name frozen into the Gate-1 pre-registration and the
        locked gate numerics, made resolvable.

        It deliberately carries no hedge leg: the Gate-1 and CRV books
        residualize statistically (subtracting a beta-weighted SPY return)
        rather than trading a hedge, so no hedge cost is charged.
        """
        scenario = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("cost20bps_rt")
        assert scenario.surface == "single_name_us"
        assert scenario.params["round_trip_bps"] == 20.0
        assert "hedge_per_side_bps" not in scenario.params

    def test_cost20bps_rt_charges_what_the_pilot_literals_charged(self) -> None:
        """Pins the equivalence the sourcing remediation rests on.

        The pilots hardcoded ``COST_BPS_RT = 20.0``; resolving this alias must
        yield the identical magnitude, so replacing the literals moves only
        where the number is read from, never what it is.
        """
        alias = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("cost20bps_rt")
        long_only = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("single_name_us_long_only_v1")
        assert alias.params["round_trip_bps"] == 20.0
        assert alias.params["round_trip_bps"] == long_only.params["round_trip_bps"]

    def test_single_name_ts_realistic_costs(self) -> None:
        """TradeStation single-name equity: observed ~2-6 bps RT, base = 6 (conservative)."""
        opt = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("single_name_us_ts_optimistic_v1")
        base = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("single_name_us_ts_base_v1")
        stress = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("single_name_us_ts_stress_v1")
        assert opt.params["round_trip_bps"] == 2.0
        assert base.params["round_trip_bps"] == 6.0
        assert stress.params["round_trip_bps"] == 12.0
        # all on the single_name_us surface, stress = 2x the conservative base
        assert base.surface == "single_name_us"
        assert stress.params["round_trip_bps"] == 2 * base.params["round_trip_bps"]

    def test_participation_scenario_reuses_ts_base_economics(self) -> None:
        base = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("single_name_us_ts_base_v1")
        part = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("participation_ts_base_v1")
        assert part.surface == "single_name_us"
        assert part.params["round_trip_bps"] == base.params["round_trip_bps"]
        assert part.params["hedge_per_side_bps"] == base.params["hedge_per_side_bps"]
        assert part.params["participation_rate"] == 0.10
        assert part.params["participation_lot"] == 1.0

    def test_perp_gate_scenario_is_the_middle_one(self) -> None:
        middle = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("binance_perp_middle_v1")
        assert middle.params["maker_bps"] == 2.0
        assert middle.params["taker_bps"] == 7.5
        assert "gate" in middle.description.lower()

    def test_coinbase_spot_tier_and_gate(self) -> None:
        """Coinbase Advanced spot, >$10K 30-day tier: maker 25 / taker 40 bps."""
        opt = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("coinbase_spot_maker_maker_v1")
        base = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("coinbase_spot_base_v1")
        stress = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve("coinbase_spot_taker_taker_v1")
        assert base.surface == "coinbase_spot"
        # base is the gate scenario: maker entry + taker exit
        assert base.params["maker_bps"] == 25.0
        assert base.params["taker_bps"] == 40.0
        assert "gate" in base.description.lower()
        # optimistic = both legs maker; stress = both legs taker (PF >= 1.0 floor)
        assert opt.params["taker_bps"] == 25.0
        assert stress.params["maker_bps"] == 40.0
        assert stress.params["taker_bps"] == 40.0

    def test_cme_micro_crypto_per_contract_schema(self) -> None:
        """Futures fees are per-contract dollars (sourced), not bps; exchange is per-instrument."""
        base = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve(
            "cme_micro_crypto_tradestation_tiered_base_v1"
        )
        stress = INTRADAY_CAMPAIGN_COST_BOOK_V1.resolve(
            "cme_micro_crypto_tradestation_tiered_stress_v1"
        )
        assert base.surface == "cme_micro_crypto"
        keys = (
            "commission_per_contract_per_side",
            "clearing_per_contract_per_side",
            "nfa_per_contract_per_side",
            "exchange_fee_btc_per_contract_per_side",
            "exchange_fee_eth_per_contract_per_side",
            "overnight_fee_per_open_contract_per_settlement",
            "slippage_bps",
        )
        for scenario in (base, stress):
            for key in keys:
                assert isinstance(scenario.params[key], float)
                assert float(scenario.params[key]) >= 0.0
            assert "per_side_bps" not in scenario.params
            assert "round_trip_bps" not in scenario.params
        # micro-BTC carries a materially higher CME exchange fee than micro-ETH
        assert float(base.params["exchange_fee_btc_per_contract_per_side"]) > float(
            base.params["exchange_fee_eth_per_contract_per_side"]
        )
        # stress widens execution slippage; the sourced schedule fees are unchanged
        assert float(stress.params["slippage_bps"]) > float(base.params["slippage_bps"])
        assert (
            base.params["commission_per_contract_per_side"]
            == stress.params["commission_per_contract_per_side"]
        )
        assert base.params["overnight_fee_per_open_contract_per_settlement"] == 0.10
        assert base.params["pricing_plan"] == "tradestation_tiered"
        assert base.params["source_as_of"] == "2026-08-11"
        assert str(base.params["pricing_disclosure_url"]).startswith("https://")
        assert str(base.params["fee_schedule_url"]).startswith("https://")


class TestCustomBook:
    def test_from_scenarios(self) -> None:
        scenario = CostScenario(
            scenario_id="test_v1",
            surface="test",
            description="test scenario",
            params={"round_trip_bps": 5.0},
        )
        book = CostBook.from_scenarios("custom_v1", [scenario])
        assert book.resolve("test_v1") is scenario

    def test_duplicate_scenario_ids_raise(self) -> None:
        scenario = CostScenario(scenario_id="dup_v1", surface="s", description="d", params={})
        with pytest.raises(ValueError, match="duplicate"):
            CostBook.from_scenarios("custom_v1", [scenario, scenario])
