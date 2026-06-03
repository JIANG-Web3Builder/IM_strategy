# IM 5分钟日内趋势因子研究报告

## 数据与口径

- 数据文件：`D:\IM_strategy\data\jq_im_5m.csv`
- 样本区间：2024-01-02 09:35:00 至 2026-06-01 15:00:00
- 行数/交易日：27904/581
- 合约字段：`{'IM9999': 27904}`
- 每日 bar 数量中位数/最小/最大：48/48/49
- 本地回测初始资金：1,000,000 元
- 主预测周期：未来 6 根 5 分钟 bar

本地数据为 `IM9999` 连续合约，仅用于研究和信号验证；聚宽脚本仍按任务要求交易 IM 当月合约，并在交割日切换至下月合约。

## 因子扩展

本轮参考 `factor_specs.csv`，新增了可由 5 分钟 K 线真实构造的分段动量、QRS 高低价回归、上下行波动、收益分布形状、价量相关、成交压力和头尾成交占比等因子。需要 tick、逐笔委托、盘口深度或集合竞价明细的因子没有硬造。

## 入选因子

最终入选因子：

- `factor_mmt_am_pm_diff`
- `factor_opening_range_break_down`
- `factor_breakout_36`
- `factor_macd`
- `factor_ret_18`
- `factor_intraday_vwap_slope`

`factor_mmt_am_pm_diff` 是本轮新增入选因子，替换了上一版组合里的 `factor_ret_24`。参数搜索仍优先使用自然信号；由于训练样本自然信号已满足日均 1-6 组，最终没有启用 14:54 兜底开仓。

## 最终参数

- `threshold`: 0.5
- `stop_loss_pct`: 0.006
- `trailing_stop_pct`: 0.016
- `min_entry_bar`: 13
- `force_entry_if_no_trade`: False
- `force_entry_time`: 14:50（本地 5 分钟 bar 代理；聚宽脚本预留 14:54 开关）
- `quantity`: 1 lot per signal
- `force_exit_time`: 14:55

## 成本后回测结果

| sample | strategy | trade_count | trading_days | avg_trades_per_day | win_rate | profit_loss_ratio | total_net_pnl | max_drawdown |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full | long | 658 | 581 | 1.1325 | 0.4119 | 1.5970 | 276400.91 | -164435.91 |
| full | short | 619 | 581 | 1.0654 | 0.4394 | 1.4222 | 235266.04 | -334311.34 |
| test_2026 | long | 97 | 96 | 1.0104 | 0.5155 | 1.4198 | 191334.01 | -34637.35 |
| test_2026 | short | 93 | 96 | 0.9688 | 0.4839 | 1.2502 | 69803.41 | -50863.81 |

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
