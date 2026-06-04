import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from strategy_discovery.pipeline import (
    align_minute_features_to_5m,
    build_minute_features,
    evaluate_candidate_strategy,
    fit_ridge_ranker,
    make_walk_forward_splits,
    run_discovery,
    score_with_ranker,
)


def minute_sample():
    rows = []
    closes = [100, 101, 102, 103, 104, 1000, 106, 107, 108, 109]
    for i, close in enumerate(closes):
        rows.append(
            {
                "datetime": pd.Timestamp("2024-01-02 09:31") + pd.Timedelta(minutes=i),
                "open": close - 0.2,
                "high": close + 0.5,
                "low": close - 0.5,
                "close": close,
                "volume": 100 + i,
                "amount": close * (100 + i),
                "open_interest": 1000 + i,
                "symbol": "IM",
                "contract": "IM9999",
            }
        )
    return pd.DataFrame(rows)


def five_min_sample(days=8, start="2024-01-02"):
    rows = []
    for day in pd.bdate_range(start, periods=days):
        for i, minute in enumerate(["09:35", "09:40", "09:45", "09:50", "09:55", "10:00", "14:55"]):
            close = 100 + len(rows) * 0.5
            rows.append(
                {
                    "datetime": pd.Timestamp(f"{day.date()} {minute}"),
                    "open": close - 0.2,
                    "high": close + 0.8,
                    "low": close - 0.8,
                    "close": close,
                    "volume": 200 + i,
                    "amount": close * (200 + i),
                    "open_interest": 1000 + i,
                    "symbol": "IM",
                    "contract": "IM9999",
                }
            )
    return pd.DataFrame(rows)


class StrategyDiscoveryTest(unittest.TestCase):
    def test_minute_features_align_to_5m_without_future_minutes(self):
        one_min = minute_sample()
        five_min = pd.DataFrame(
            {
                "datetime": [pd.Timestamp("2024-01-02 09:35"), pd.Timestamp("2024-01-02 09:40")],
                "open": [100.0, 104.0],
                "high": [105.0, 110.0],
                "low": [99.0, 100.0],
                "close": [104.0, 109.0],
                "volume": [510, 535],
            }
        )

        minute_features = build_minute_features(one_min)
        aligned = align_minute_features_to_5m(five_min, minute_features)

        first_ret = aligned.loc[0, "m1_ret_5"]
        second_ret = aligned.loc[1, "m1_ret_5"]
        self.assertAlmostEqual(first_ret, 104 / 100 - 1, places=8)
        self.assertAlmostEqual(second_ret, 109 / 1000 - 1, places=8)

    def test_walk_forward_splits_do_not_include_holdout_period(self):
        df = five_min_sample(days=10)
        extra = five_min_sample(days=2, start="2026-01-02")
        df = pd.concat([df, extra], ignore_index=True)
        df["session_date"] = df["datetime"].dt.date

        splits = make_walk_forward_splits(df, train_days=4, validation_days=2, holdout_start="2026-01-01")

        self.assertGreater(len(splits), 0)
        for split in splits:
            train_dates = df.loc[split.train_index, "session_date"]
            validation_dates = df.loc[split.validation_index, "session_date"]
            self.assertTrue((pd.to_datetime(train_dates) < pd.Timestamp("2026-01-01")).all())
            self.assertTrue((pd.to_datetime(validation_dates) < pd.Timestamp("2026-01-01")).all())
            self.assertLess(train_dates.max(), validation_dates.min())

    def test_ridge_ranker_scores_are_reproducible_and_complete(self):
        x = pd.DataFrame(
            {
                "feature_a": np.linspace(-1, 1, 20),
                "feature_b": np.sin(np.linspace(0, 3, 20)),
            }
        )
        y = x["feature_a"] * 0.2 - x["feature_b"] * 0.1

        model = fit_ridge_ranker(x, y, alpha=0.5)
        first = score_with_ranker(model, x)
        second = score_with_ranker(model, x)

        self.assertEqual(len(first), len(x))
        self.assertFalse(np.isnan(first).any())
        np.testing.assert_allclose(first, second)

    def test_candidate_strategy_enforces_task_constraints_and_costs(self):
        df = five_min_sample(days=3)
        df["ml_score_long"] = 1.0
        df["ml_score_short"] = -1.0

        result = evaluate_candidate_strategy(
            df,
            threshold=0.5,
            min_entry_bar=1,
            stop_loss_pct=0.01,
            trailing_stop_pct=0.02,
        )

        self.assertFalse(result.trades.empty)
        self.assertTrue((result.trades["quantity"] == 1).all())
        self.assertTrue((result.trades["exit_time"].dt.time <= pd.Timestamp("14:55").time()).all())
        self.assertTrue((result.trades["total_cost"] > 0).all())
        self.assertGreaterEqual(result.metrics["avg_trades_per_day"], 1.0)
        self.assertLessEqual(result.metrics["avg_trades_per_day"], 6.0)

    def test_run_discovery_writes_expected_outputs_when_no_strategy_passes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            one_min = minute_sample()
            five_min = five_min_sample(days=8)
            one_min.to_csv(root / "one_min.csv", index=False)
            five_min.to_csv(root / "five_min.csv", index=False)
            config = {
                "data": {
                    "one_min_path": str(root / "one_min.csv"),
                    "five_min_path": str(root / "five_min.csv"),
                    "holdout_start": "2026-01-01",
                },
                "output": {
                    "results_dir": str(root / "results"),
                    "reports_dir": str(root / "reports"),
                },
                "walk_forward": {"train_days": 4, "validation_days": 2},
                "model": {"alpha": 1.0, "horizon": 1},
                "search": {
                    "thresholds": [99.0],
                    "min_entry_bars": [1],
                    "stop_loss_pct": [0.01],
                    "trailing_stop_pct": [0.02],
                },
                "selection": {"min_avg_trades_per_day": 1.0, "max_avg_trades_per_day": 6.0},
            }
            config_path = root / "config.yml"
            config_path.write_text(json.dumps(config), encoding="utf-8")

            summary = run_discovery(config_path)

            self.assertEqual(summary["passed_strategy_count"], 0)
            self.assertTrue((root / "results" / "top_strategies.csv").exists())
            self.assertTrue((root / "results" / "best_strategy.json").exists())
            self.assertTrue((root / "results" / "walk_forward_predictions.csv").exists())
            report = (root / "reports" / "discovery_report.md").read_text(encoding="utf-8")
            self.assertIn("No strategy passed", report)


if __name__ == "__main__":
    unittest.main()
