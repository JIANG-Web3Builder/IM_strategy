import math
import unittest

import pandas as pd

from im_strategy.research import (
    add_forward_returns,
    build_cost_aware_equity_curve,
    compute_factor_performance_metrics,
    compute_daily_factor_ic,
    compute_factor_correlation,
    compute_ic_table,
    compute_single_factor_signal_returns,
    compute_trend_factors,
    compute_wide_factor_library,
    neutralize_factors,
    normalize_factors,
    load_im_5m_data,
    plot_bar_svg,
    quantile_return_table,
    run_cost_aware_intraday_backtest,
    run_trailing_backtest,
)


def sample_bars():
    rows = []
    closes = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]
    for i, close in enumerate(closes):
        rows.append(
            {
                "datetime": pd.Timestamp("2024-01-02 09:35") + pd.Timedelta(minutes=5 * i),
                "symbol": "IM",
                "contract": "IM9999",
                "open": close - 0.5,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 100 + i * 10,
                "amount": close * (100 + i * 10),
                "open_interest": 1000 + i,
                "source": "joinquant",
                "freq": "5m",
            }
        )

    for i, close in enumerate([110, 109, 108, 107, 106]):
        rows.append(
            {
                "datetime": pd.Timestamp("2024-01-03 09:35") + pd.Timedelta(minutes=5 * i),
                "symbol": "IM",
                "contract": "IM9999",
                "open": close + 0.5,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 200 + i * 10,
                "amount": close * (200 + i * 10),
                "open_interest": 1100 + i,
                "source": "joinquant",
                "freq": "5m",
            }
        )
    return pd.DataFrame(rows)


class ResearchTest(unittest.TestCase):
    def test_load_im_5m_data_sorts_and_adds_session_date(self):
        import tempfile
        from pathlib import Path

        data = sample_bars().iloc[::-1]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bars.csv"
            data.to_csv(path, index=False)

            loaded = load_im_5m_data(path)

        self.assertTrue(loaded["datetime"].is_monotonic_increasing)
        self.assertIn("session_date", loaded.columns)
        self.assertEqual(loaded["session_date"].nunique(), 2)
        self.assertEqual(loaded.iloc[0]["close"], 100)

    def test_forward_returns_do_not_cross_session_boundary(self):
        df = add_forward_returns(sample_bars(), horizons=(1, 3))

        last_first_day = df[df["session_date"] == pd.Timestamp("2024-01-02").date()].tail(1)

        self.assertTrue(math.isnan(last_first_day.iloc[0]["future_ret_1"]))
        self.assertTrue(math.isnan(last_first_day.iloc[0]["future_ret_3"]))

    def test_compute_trend_factors_creates_expected_columns(self):
        factors = compute_trend_factors(sample_bars())

        expected = {
            "factor_breakout",
            "factor_mom_voladj",
            "factor_ma_slope",
            "factor_vwap_deviation",
            "factor_volume_confirm",
        }

        self.assertTrue(expected.issubset(factors.columns))
        self.assertTrue(factors["factor_breakout"].notna().any())

    def test_ic_and_quantile_tables_rank_positive_factor(self):
        df = compute_trend_factors(sample_bars())
        df["factor_test"] = range(len(df))
        df = add_forward_returns(df, horizons=(1,))

        ic = compute_ic_table(df, ["factor_test"], horizons=(1,))
        qret = quantile_return_table(df, "factor_test", "future_ret_1", quantiles=3)

        self.assertEqual(ic.loc[0, "factor"], "factor_test")
        self.assertEqual(ic.loc[0, "horizon"], 1)
        self.assertGreater(ic.loc[0, "n_obs"], 0)
        self.assertTrue(set(qret["quantile"].dropna()) <= {1, 2, 3})

    def test_factor_correlation_returns_square_matrix(self):
        df = compute_trend_factors(sample_bars())
        factors = ["factor_breakout", "factor_ma_slope", "factor_volume_confirm"]

        corr = compute_factor_correlation(df, factors)

        self.assertEqual(list(corr.index), factors)
        self.assertEqual(list(corr.columns), factors)

    def test_trailing_backtest_limits_losses_and_records_trades(self):
        bars = sample_bars()
        bars["signal"] = 0
        bars.loc[2, "signal"] = 1

        result = run_trailing_backtest(
            bars,
            signal_col="signal",
            direction="long",
            stop_loss_pct=0.01,
            trailing_stop_pct=0.015,
            force_exit_time="10:15",
        )

        self.assertFalse(result.trades.empty)
        self.assertTrue({"entry_time", "exit_time", "pnl", "exit_reason"}.issubset(result.trades.columns))

    def test_cost_aware_intraday_backtest_uses_one_lot_and_costs(self):
        bars = sample_bars()
        bars["long_signal"] = 0
        bars.loc[2, "long_signal"] = 1

        result = run_cost_aware_intraday_backtest(
            bars,
            signal_col="long_signal",
            direction="long",
            stop_loss_pct=0.01,
            trailing_stop_pct=0.02,
            force_exit_time="10:15",
            multiplier=200,
            commission_rate=0.000023,
            slippage_points=0.4,
            quantity=1,
        )

        self.assertFalse(result.trades.empty)
        self.assertTrue((result.trades["quantity"] == 1).all())
        self.assertTrue((result.trades["total_cost"] > 0).all())
        self.assertTrue((result.trades["exit_time"].dt.time <= pd.Timestamp("10:15").time()).all())
        self.assertIn("total_net_pnl", result.metrics.index)
        self.assertIn("avg_trades_per_day", result.metrics.index)

    def test_cost_aware_intraday_backtest_can_force_last_entry_once(self):
        bars = pd.DataFrame(
            [
                {
                    "datetime": pd.Timestamp("2024-01-02 14:45"),
                    "open": 100.0,
                    "high": 100.5,
                    "low": 99.5,
                    "close": 100.0,
                    "volume": 100,
                    "signal": 0,
                },
                {
                    "datetime": pd.Timestamp("2024-01-02 14:50"),
                    "open": 101.0,
                    "high": 101.5,
                    "low": 100.5,
                    "close": 101.0,
                    "volume": 120,
                    "signal": 0,
                },
                {
                    "datetime": pd.Timestamp("2024-01-02 14:55"),
                    "open": 102.0,
                    "high": 102.5,
                    "low": 101.5,
                    "close": 102.0,
                    "volume": 140,
                    "signal": 0,
                },
            ]
        )

        result = run_cost_aware_intraday_backtest(
            bars,
            signal_col="signal",
            direction="long",
            force_exit_time="14:55",
            no_entry_after="14:45",
            force_entry_if_no_trade=True,
            force_entry_time="14:50",
            quantity=1,
        )

        self.assertEqual(len(result.trades), 1)
        self.assertEqual(result.trades.iloc[0]["entry_time"], pd.Timestamp("2024-01-02 14:50"))
        self.assertEqual(result.trades.iloc[0]["exit_time"], pd.Timestamp("2024-01-02 14:55"))
        self.assertEqual(result.trades.iloc[0]["exit_reason"], "force_exit")

    def test_cost_aware_equity_curve_has_daily_net_pnl(self):
        trades = pd.DataFrame(
            {
                "exit_time": [pd.Timestamp("2024-01-02 10:15"), pd.Timestamp("2024-01-03 10:15")],
                "net_pnl": [100.0, -50.0],
            }
        )

        curve = build_cost_aware_equity_curve(trades, initial_capital=1_000_000)

        self.assertEqual(list(curve["cum_net_pnl"]), [0.0, 100.0, 50.0])
        self.assertEqual(list(curve["account_equity"]), [1_000_000.0, 1_000_100.0, 1_000_050.0])
        self.assertIn("drawdown", curve.columns)
        self.assertIn("drawdown_pct", curve.columns)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(pd.to_datetime(curve["date"])))

    def test_wide_factor_library_has_many_im_technical_factors(self):
        df = compute_wide_factor_library(sample_bars())
        factors = [c for c in df.columns if c.startswith("factor_")]

        self.assertGreaterEqual(len(factors), 70)
        self.assertIn("factor_rsi_6", factors)
        self.assertIn("factor_oi_change_3", factors)
        self.assertIn("factor_amihud_12", factors)
        self.assertIn("factor_ret_36", factors)
        self.assertIn("factor_vol_compress_break_24", factors)
        self.assertIn("factor_qrs_beta_24", factors)
        self.assertIn("factor_up_down_vol_ratio_24", factors)
        self.assertIn("factor_corr_ret_volume_24", factors)
        self.assertIn("factor_shape_skew_24", factors)
        self.assertIn("factor_tail_volume_share", factors)

    def test_normalize_and_neutralize_factors(self):
        df = compute_wide_factor_library(sample_bars())
        factors = [c for c in df.columns if c.startswith("factor_")][:5]
        normalized = normalize_factors(df, factors)
        neutralized = neutralize_factors(normalized, factors)

        self.assertTrue(all(f"z_{f}" in normalized.columns for f in factors))
        self.assertTrue(all(f"neu_{f}" in neutralized.columns for f in factors))
        self.assertIn("time_bucket", neutralized.columns)

    def test_daily_rankic_and_single_factor_signal_returns(self):
        df = compute_wide_factor_library(sample_bars())
        factor = "factor_close_pos_12"
        df = add_forward_returns(df, horizons=(1,))

        daily = compute_daily_factor_ic(df, factor, "future_ret_1")
        single = compute_single_factor_signal_returns(df, factor, "future_ret_1", quantiles=3)

        self.assertIn("rank_ic", daily.columns)
        self.assertIn("long_short_return", single.columns)
        self.assertGreater(len(single), 0)

    def test_factor_performance_metrics_has_roadshow_columns(self):
        df = compute_wide_factor_library(sample_bars())
        factor = "factor_close_pos_12"
        df = add_forward_returns(df, horizons=(1,))

        metrics = compute_factor_performance_metrics(df, [factor], "future_ret_1", periods_per_year=252)

        expected = {
            "pooled_ic",
            "pooled_rank_ic",
            "ic_mean",
            "icir",
            "long_short_annual_return",
            "long_short_sharpe",
            "long_excess_annual_return",
            "long_excess_sharpe",
            "long_excess_max_drawdown",
            "long_excess_win_rate",
            "turnover_rate",
        }
        self.assertTrue(expected.issubset(metrics.columns))
        self.assertEqual(metrics.loc[0, "factor"], factor)

    def test_factor_performance_metrics_distinguishes_pooled_and_daily_rankic(self):
        rows = []
        for day, factor_offset, returns in [
            ("2024-01-02", 0, [0.00, 0.01, 0.02, 0.03, 0.04]),
            ("2024-01-03", 1, [0.05, 0.04, 0.03, 0.02, 0.01]),
        ]:
            for i, future_ret in enumerate(returns):
                rows.append(
                    {
                        "datetime": pd.Timestamp(f"{day} 09:35") + pd.Timedelta(minutes=5 * i),
                        "session_date": pd.Timestamp(day).date(),
                        "factor_test": i + factor_offset,
                        "future_ret_1": future_ret,
                    }
                )
        df = pd.DataFrame(rows)

        metrics = compute_factor_performance_metrics(df, ["factor_test"], "future_ret_1", quantiles=5)

        self.assertAlmostEqual(metrics.loc[0, "ic_mean"], 0.0, places=8)
        self.assertGreater(metrics.loc[0, "pooled_rank_ic"], 0.0)

    def test_plot_bar_svg_writes_svg_file(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bar.svg"
            plot_bar_svg({"a": 1.0, "b": -0.5}, path, title="Example")

            text = path.read_text(encoding="utf-8")

        self.assertIn("<svg", text)
        self.assertIn("Example", text)


if __name__ == "__main__":
    unittest.main()
