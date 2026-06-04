import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STRATEGY_DIR = ROOT / "strategies"


class StrategyStaticTest(unittest.TestCase):
    def read_strategy(self, name):
        path = STRATEGY_DIR / name
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        return text, tree

    def assert_required_entrypoints(self, tree):
        funcs = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        for name in ["initialize", "before_market_open", "market_open", "after_market_close"]:
            self.assertIn(name, funcs)

    def test_long_strategy_matches_task_constraints(self):
        text, tree = self.read_strategy("im_long_strategy.py")

        self.assert_required_entrypoints(tree)
        self.assertIn("time(14, 55)", text)
        self.assertIn("if has_long_position(context, g.trade_contract):", text)
        self.assertNotIn("context.portfolio.positions[contract]", text)
        self.assertIn("time(14, 54)", text)
        self.assertIn("g.force_entry_if_no_trade = False", text)
        self.assertIn("order(g.trade_contract, 1, side='long')", text)
        self.assertNotIn("side='short'", text)
        self.assertIn("'mmt_am_pm_diff': mmt_am_pm_diff", text)
        self.assertIn("'opening_range_break_down': opening_break_down", text)
        self.assertIn("'breakout_36': -breakout36", text)
        self.assertIn("'macd': -macd", text)
        self.assertIn("'ret_18': -ret18", text)
        self.assertIn("'intraday_vwap_slope': -vwap_slope", text)
        self.assertNotIn("'ret_24': ret24", text)
        self.assertIn("get_future_contracts('IM'", text)
        self.assertIn("get_security_info(front).end_date == today", text)

    def test_short_strategy_matches_task_constraints(self):
        text, tree = self.read_strategy("im_short_strategy.py")

        self.assert_required_entrypoints(tree)
        self.assertIn("time(14, 55)", text)
        self.assertIn("if has_short_position(context, g.trade_contract):", text)
        self.assertNotIn("context.portfolio.positions[contract]", text)
        self.assertIn("time(14, 54)", text)
        self.assertIn("g.force_entry_if_no_trade = False", text)
        self.assertIn("order(g.trade_contract, 1, side='short')", text)
        self.assertNotIn("side='long'", text)
        self.assertIn("'mmt_am_pm_diff': mmt_am_pm_diff", text)
        self.assertIn("'opening_range_break_down': opening_break_down", text)
        self.assertIn("'breakout_36': -breakout36", text)
        self.assertIn("'macd': -macd", text)
        self.assertIn("'ret_18': -ret18", text)
        self.assertIn("'intraday_vwap_slope': -vwap_slope", text)
        self.assertNotIn("'ret_24': ret24", text)
        self.assertIn("get_future_contracts('IM'", text)
        self.assertIn("get_security_info(front).end_date == today", text)

    def test_two_factor_long_strategy_uses_only_best_two_factors(self):
        text, tree = self.read_strategy("im_two_factor_long_strategy.py")

        self.assert_required_entrypoints(tree)
        self.assertIn("if has_long_position(context, g.trade_contract):", text)
        self.assertNotIn("context.portfolio.positions[contract]", text)
        self.assertIn("order(g.trade_contract, 1, side='long')", text)
        self.assertNotIn("side='short'", text)
        self.assertIn("'mmt_am_pm_diff': mmt_am_pm_diff", text)
        self.assertIn("'opening_range_break_down': opening_break_down", text)
        self.assertNotIn("'breakout_36'", text)
        self.assertNotIn("'macd'", text)
        self.assertNotIn("'ret_18'", text)
        self.assertNotIn("'intraday_vwap_slope'", text)

    def test_two_factor_short_strategy_uses_only_best_two_factors(self):
        text, tree = self.read_strategy("im_two_factor_short_strategy.py")

        self.assert_required_entrypoints(tree)
        self.assertIn("if has_short_position(context, g.trade_contract):", text)
        self.assertNotIn("context.portfolio.positions[contract]", text)
        self.assertIn("order(g.trade_contract, 1, side='short')", text)
        self.assertNotIn("side='long'", text)
        self.assertIn("'mmt_am_pm_diff': mmt_am_pm_diff", text)
        self.assertIn("'opening_range_break_down': opening_break_down", text)
        self.assertNotIn("'breakout_36'", text)
        self.assertNotIn("'macd'", text)
        self.assertNotIn("'ret_18'", text)
        self.assertNotIn("'intraday_vwap_slope'", text)


if __name__ == "__main__":
    unittest.main()
