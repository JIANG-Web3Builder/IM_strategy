import tempfile
import unittest
from pathlib import Path

import pandas as pd

from im_strategy.plotting import (
    RoadshowTheme,
    plot_institutional_bar,
    plot_institutional_heatmap,
    plot_institutional_line,
)


class PlottingTest(unittest.TestCase):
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

            for stem in ["bar", "line", "heatmap"]:
                png = out / f"{stem}.png"
                svg = out / f"{stem}.svg"
                self.assertTrue(png.exists(), stem)
                self.assertFalse(svg.exists(), stem)
                self.assertGreater(png.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
