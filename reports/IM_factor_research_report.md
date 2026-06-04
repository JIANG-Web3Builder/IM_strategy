# IM 5分钟日内趋势因子研究报告

## 数据与口径

- 数据文件：`D:\IM_strategy\data\jq_im_5m.csv`
- 样本区间：2024-01-02 09:35:00 至 2026-06-01 15:00:00
- 行数/交易日：27904/581
- 合约字段：{'IM9999': 27904}
- 每日 bar 数量中位数/最小/最大：48/48/49
- 候选因子数量：86
- 主预测周期：未来 6 根 5 分钟 bar
- 本地回测初始资金：1,000,000 元

本地数据为 `IM9999` 连续合约，仅用于研究和信号验证；聚宽实盘/回测脚本仍按任务要求交易 IM 当月合约，并在交割日切换至下月合约。

## 因子扩展

本轮参考 `factor_specs.csv`，新增了可由 5 分钟 K 线真实构造的分段动量、QRS 高低价回归、上下行波动、收益分布形状、价量相关、成交压力和头尾成交占比等因子。需要 tick、逐笔委托、盘口深度或集合竞价明细的因子没有硬造，只做了 K 线可观测近似。

## 入选因子

最终入选因子为：

factor_mmt_am_pm_diff, factor_opening_range_break_down, factor_breakout_36, factor_macd, factor_ret_18, factor_intraday_vwap_slope

其中 `factor_mmt_am_pm_diff` 是本轮新增因子，替换了上一版组合里的 `factor_ret_24`。参数搜索仍优先使用自然信号；由于训练样本自然信号已满足日均 1-6 组，最终没有启用 14:54 兜底开仓。

## 路演指标 Top

口径提示：`pooled_rank_ic` 是全样本 Spearman RankIC，更接近常见 IC 量级；`ic_mean` 是按交易日分组后的日内 RankIC 均值。`long_short_sharpe` 和 `long_excess_sharpe` 是单因子分位组合的诊断 IR，使用重叠的未来 6 根 5 分钟收益年化，不等同于带撮合、成本和仓位约束的最终策略 Sharpe。

| factor | pooled_rank_ic | ic_mean | icir | long_short_annual_return | long_short_sharpe | long_excess_annual_return | long_excess_sharpe | long_excess_max_drawdown | long_excess_win_rate | turnover_rate | n_days |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| factor_opening_range_position | 0.0330 | -0.3664 | -1.3023 | -0.8936 | -14.3831 | -0.4649 | -12.0421 | -1.0721 | 0.1274 | 0.4198 | 581 |
| factor_opening_range_break_up | 0.0330 | -0.3664 | -1.3023 | -0.8936 | -14.3831 | -0.4649 | -12.0421 | -1.0721 | 0.1274 | 0.4198 | 581 |
| factor_cum_ret | 0.0330 | -0.3664 | -1.3023 | -0.8936 | -14.3831 | -0.4649 | -12.0421 | -1.0721 | 0.1274 | 0.4198 | 581 |
| factor_opening_range_break_down | -0.0330 | 0.3664 | 1.3023 | 0.8999 | 14.3474 | 0.4708 | 12.4691 | -0.0172 | 0.8692 | 0.4198 | 581 |
| factor_mmt_am_pm_diff | -0.0554 | 0.5137 | 1.3249 | 0.7243 | 13.7986 | 0.3613 | 12.6066 | -0.0071 | 0.8606 | 0.5704 | 581 |
| factor_mmt_pm | 0.0554 | -0.5137 | -1.3249 | -0.7243 | -13.7986 | -0.3630 | -12.1813 | -0.8364 | 0.1480 | 0.5704 | 581 |
| factor_vwap_deviation | 0.0230 | -0.3268 | -1.1857 | -0.7715 | -13.6823 | -0.3955 | -11.3689 | -0.9132 | 0.1583 | 0.4198 | 581 |
| factor_mmt_am | 0.0179 | -0.2773 | -0.9093 | -0.7405 | -11.8069 | -0.3379 | -7.5108 | -0.7789 | 0.2203 | 0.4198 | 581 |
| factor_intraday_vwap_slope | -0.0302 | -0.2815 | -0.8783 | -0.7164 | -10.3079 | -0.3436 | -8.7191 | -0.7939 | 0.2048 | 0.4282 | 581 |
| factor_ret_18 | -0.0119 | -0.3278 | -0.8097 | -0.6585 | -10.1417 | -0.3347 | -9.1424 | -0.7717 | 0.2427 | 0.4607 | 581 |
| factor_macd | 0.0309 | -0.3438 | -0.8596 | -0.7919 | -9.9292 | -0.3739 | -8.3294 | -0.8733 | 0.2289 | 0.4205 | 581 |
| factor_breakout_36 | 0.0435 | -0.3703 | -0.9600 | -0.6526 | -9.8992 | -0.3191 | -8.7293 | -0.7358 | 0.2117 | 0.4607 | 581 |

## 入选因子指标

| factor | pooled_rank_ic | ic_mean | icir | long_short_annual_return | long_short_sharpe | long_excess_annual_return | long_excess_sharpe | long_excess_max_drawdown | long_excess_win_rate | turnover_rate | n_days |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| factor_opening_range_break_down | -0.0330 | 0.3664 | 1.3023 | 0.8999 | 14.3474 | 0.4708 | 12.4691 | -0.0172 | 0.8692 | 0.4198 | 581 |
| factor_mmt_am_pm_diff | -0.0554 | 0.5137 | 1.3249 | 0.7243 | 13.7986 | 0.3613 | 12.6066 | -0.0071 | 0.8606 | 0.5704 | 581 |
| factor_intraday_vwap_slope | -0.0302 | -0.2815 | -0.8783 | -0.7164 | -10.3079 | -0.3436 | -8.7191 | -0.7939 | 0.2048 | 0.4282 | 581 |
| factor_ret_18 | -0.0119 | -0.3278 | -0.8097 | -0.6585 | -10.1417 | -0.3347 | -9.1424 | -0.7717 | 0.2427 | 0.4607 | 581 |
| factor_macd | 0.0309 | -0.3438 | -0.8596 | -0.7919 | -9.9292 | -0.3739 | -8.3294 | -0.8733 | 0.2289 | 0.4205 | 581 |
| factor_breakout_36 | 0.0435 | -0.3703 | -0.9600 | -0.6526 | -9.8992 | -0.3191 | -8.7293 | -0.7358 | 0.2117 | 0.4607 | 581 |

## 最终参数

- threshold: 0.5
- stop_loss_pct: 0.006
- trailing_stop_pct: 0.016
- min_entry_bar: 13
- force_entry_if_no_trade: False
- force_entry_time: 14:50（本地 5 分钟 bar 代理；聚宽脚本预留 14:54 开关）
- commission_rate: 0.000023
- slippage_points: 0.4 per side
- multiplier: 200
- quantity: 1 lot per signal
- force_exit_time: 14:55

## 成本后回测结果

### 全样本

| sample | strategy | trade_count | trading_days | avg_trades_per_day | win_rate | avg_win | avg_loss | profit_loss_ratio | total_gross_pnl | total_cost | total_net_pnl | max_drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | long | 658.000000 | 581.000000 | 1.132530 | 0.411854 | 9640.875858 | -6036.890049 | 1.596994 | 419550.560000 | 143149.651583 | 276400.908417 | -164435.912077 |
| full | short | 619.000000 | 581.000000 | 1.065404 | 0.439418 | 8396.653535 | -5903.814754 | 1.422242 | 370031.680000 | 134765.637991 | 235266.042009 | -334311.336611 |

### 2026 测试样本

| sample | strategy | trade_count | trading_days | avg_trades_per_day | win_rate | avg_win | avg_loss | profit_loss_ratio | total_gross_pnl | total_cost | total_net_pnl | max_drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test_2026 | long | 97.000000 | 96.000000 | 1.010417 | 0.515464 | 11323.408983 | -7975.243302 | 1.419820 | 214169.120000 | 22835.106050 | 191334.013950 | -34637.352676 |
| test_2026 | short | 93.000000 | 96.000000 | 0.968750 | 0.483871 | 10567.783645 | -8453.059493 | 1.250173 | 91674.080000 | 21870.671656 | 69803.408344 | -50863.811910 |

## 图表

- [图表索引](chart_index.md)
- [研究仪表盘](charts/roadshow_research_dashboard.png)
- [最终账户权益曲线](charts/roadshow_final_cost_aware_equity.png)
- [因子路演指标矩阵](charts/roadshow_factor_performance_matrix.png)
- [Top RankIC](charts/roadshow_top_rankic_neutralized.png)
- [单因子多空收益 Top](charts/roadshow_top_single_factor_returns.png)
- [中性化因子相关性热力图](charts/roadshow_correlation_heatmap_neutralized.png)
- [单因子累计多空收益](charts/roadshow_single_factor_cumulative_returns.png)
- [20 日滚动 RankIC](charts/roadshow_rankic_rolling_20d.png)
- [分层收益曲线](charts/roadshow_quantile_return_curves.png)

## 生成 CSV

- `reports/factor_ic_raw.csv`
- `reports/factor_ic_neutralized.csv`
- `reports/factor_performance_metrics.csv`
- `reports/single_factor_returns.csv`
- `reports/factor_selection_score.csv`
- `reports/factor_correlation_raw.csv`
- `reports/factor_correlation_neutralized.csv`
- `reports/factor_quantile_returns.csv`
- `reports/backtest_metrics.csv`
- `reports/backtest_metrics_test_2026.csv`
- `reports/backtest_param_search_train.csv`
- `reports/long_equity_curve.csv`
- `reports/short_equity_curve.csv`
