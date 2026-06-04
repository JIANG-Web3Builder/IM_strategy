import tempfile
import unittest
from pathlib import Path

import pandas as pd

from im_strategy import plotting
from im_strategy.plotting import (
    RoadshowTheme,
    plot_factor_metric_matrix,
    plot_institutional_bar,
    plot_institutional_heatmap,
    plot_institutional_line,
)


class PlottingTest(unittest.TestCase):
    def test_factor_metric_matrix_labels_make_diagnostic_units_explicit(self):
        self.assertEqual(plotting._metric_display_label("pooled_rank_ic"), "Pooled RankIC")
        self.assertEqual(plotting._metric_display_label("ic_mean"), "Daily RankIC Mean")
        self.assertEqual(plotting._metric_display_label("long_short_sharpe"), "L/S Diagnostic IR")
        self.assertEqual(plotting._metric_display_label("long_excess_sharpe"), "Long Excess Diagnostic IR")

    def test_institutional_charts_write_png_only(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            theme = RoadshowTheme()

            plot_institutional_bar(
                pd.Series({"factor_a": 0.012, "factor_b": -0.008}),
                out / "bar",
                title="RankIC Snapshot",
                subtitle="Neutralized factors",
                theme=theme,
            )
            plot_institutional_line(
                {"factor_a": [0.0, 0.01, 0.015], "factor_b": [0.0, -0.002, 0.006]},
                out / "line",
                title="Cumulative Return",
                subtitle="Daily long-short",
                theme=theme,
            )
            plot_institutional_heatmap(
                pd.DataFrame([[1.0, 0.2], [0.2, 1.0]], index=["factor_a", "factor_b"], columns=["factor_a", "factor_b"]),
                out / "heatmap",
                title="Correlation",
                subtitle="Neutralized",
                theme=theme,
            )
            plot_factor_metric_matrix(
                pd.DataFrame(
                    {
                        "factor": ["factor_a", "factor_b"],
                        "ic_mean": [0.03, -0.02],
                        "icir": [0.5, -0.4],
                        "long_short_annual_return": [0.12, -0.08],
                        "long_short_sharpe": [1.2, -0.7],
                        "long_excess_annual_return": [0.06, -0.03],
                        "long_excess_sharpe": [0.8, -0.2],
                        "long_excess_max_drawdown": [-0.04, -0.08],
                        "long_excess_win_rate": [0.55, 0.48],
                        "turnover_rate": [0.4, 0.35],
                    }
                ),
                out / "factor_metrics",
                title="Factor Performance Matrix",
                subtitle="Roadshow metrics",
                theme=theme,
            )

            for stem in ["bar", "line", "heatmap", "factor_metrics"]:
                png = out / f"{stem}.png"
                svg = out / f"{stem}.svg"
                self.assertTrue(png.exists(), stem)
                self.assertFalse(svg.exists(), stem)
                self.assertGreater(png.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
