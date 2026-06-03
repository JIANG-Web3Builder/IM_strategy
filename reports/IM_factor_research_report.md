# IM 5分钟日内技术因子研究报告

## 数据与口径

- 数据文件：`D:\IM_strategy\data\jq_im_5m.csv`
- 样本区间：2024-01-02 09:35:00 至 2026-06-01 15:00:00
- 行数/交易日：27904/581
- 合约字段：{'IM9999': 27904}
- 每日bar数量中位数/最小/最大：48/48/49
- 候选因子数量：61
- 预测周期：未来1、2、3、6根5分钟bar，主筛选周期为未来6根bar。

`IM9999` 只用于本地研究。脚本的未来收益按交易日内计算，不跨日，因此隔夜跳空和大多数换月跳变不会进入IC目标。后续进入聚宽策略时仍必须交易真实IM月合约：平时当月合约，交割日切下月合约。

## 专业处理流程

- 原始技术因子：动量、反转、突破、均线、VWAP、波动率、ATR、成交量、成交额、持仓量、Amihud、RSI、MACD、布林、K线影线等。
- 归一化：每个交易日内滚动z-score，降低不同因子量纲差异。
- 中性化：按日内时间段去均值、去尺度，削弱开盘/午后等固定时段的季节性影响。
- 有效性检验：Pearson IC、RankIC、日度RankIC均值、RankICIR、RankIC胜率。
- 单因子收益：每个交易日按因子分位数做高分组-低分组收益。
- 因子相关性：输出原始相关性和中性化后相关性，用于剔除高度重复因子。

## 中性化后RankIC Top，未来6根bar

### 全样本

| factor | rank_ic | mean_daily_rank_ic | rank_icir | rank_ic_win_rate | n_obs | n_days |
| --- | --- | --- | --- | --- | --- | --- |
| factor_breakout_36 | 0.043520 | -0.370255 | -0.960026 | 0.191050 | 7568 | 581 |
| factor_close_pos_36 | 0.042926 | -0.342252 | -0.869820 | 0.211704 | 8149 | 581 |
| factor_volatility_24 | 0.034179 | -0.009666 | -0.023508 | 0.488812 | 11054 | 581 |
| factor_opening_range_position | 0.032978 | -0.366392 | -1.302300 | 0.104991 | 18026 | 581 |
| factor_opening_range_break_down | -0.032978 | 0.366392 | 1.302300 | 0.895009 | 18026 | 581 |
| factor_opening_range_break_up | 0.032978 | -0.366392 | -1.302300 | 0.104991 | 18026 | 581 |
| factor_cum_ret | 0.032978 | -0.366392 | -1.302300 | 0.104991 | 18026 | 581 |
| factor_macd | 0.030946 | -0.343821 | -0.859569 | 0.187608 | 11054 | 581 |
| factor_intraday_vwap_slope | -0.030151 | -0.281509 | -0.878265 | 0.179002 | 16283 | 581 |
| factor_oi_change_12 | 0.029564 | -0.022092 | -0.049930 | 0.478485 | 11054 | 581 |
| factor_price_oi_confirm_12 | 0.028118 | -0.142908 | -0.340489 | 0.356282 | 11054 | 581 |
| factor_oi_change_3 | 0.028034 | -0.003966 | -0.011445 | 0.485370 | 16283 | 581 |
| factor_oi_change_6 | 0.026214 | -0.014657 | -0.036781 | 0.504303 | 14540 | 581 |
| factor_vwap_deviation | 0.023010 | -0.326783 | -1.185663 | 0.118761 | 18026 | 581 |
| factor_breakout_24 | 0.021697 | -0.301275 | -0.832228 | 0.215146 | 11054 | 581 |

### 训练样本，2024-2025

| factor | rank_ic | mean_daily_rank_ic | rank_icir | rank_ic_win_rate | n_obs | n_days |
| --- | --- | --- | --- | --- | --- | --- |
| factor_breakout_36 | 0.043539 | -0.366345 | -0.951639 | 0.191753 | 6317 | 485 |
| factor_close_pos_36 | 0.041310 | -0.340949 | -0.876284 | 0.210309 | 6802 | 485 |
| factor_intraday_vwap_slope | -0.039555 | -0.271840 | -0.830768 | 0.189691 | 13592 | 485 |
| factor_oi_change_3 | 0.034815 | -0.000256 | -0.000730 | 0.484536 | 13592 | 485 |
| factor_oi_change_6 | 0.031708 | -0.011332 | -0.028466 | 0.505155 | 12137 | 485 |
| factor_oi_change_1 | 0.027542 | 0.005979 | 0.021822 | 0.503093 | 14562 | 485 |
| factor_price_oi_confirm_12 | 0.027172 | -0.134091 | -0.320254 | 0.362887 | 9227 | 485 |
| factor_opening_range_position | 0.026644 | -0.363432 | -1.259972 | 0.111340 | 15047 | 485 |
| factor_opening_range_break_down | -0.026644 | 0.363432 | 1.259972 | 0.888660 | 15047 | 485 |
| factor_opening_range_break_up | 0.026644 | -0.363432 | -1.259972 | 0.111340 | 15047 | 485 |
| factor_cum_ret | 0.026644 | -0.363432 | -1.259972 | 0.111340 | 15047 | 485 |
| factor_oi_change_12 | 0.025893 | -0.028529 | -0.065214 | 0.463918 | 9227 | 485 |
| factor_macd | 0.021646 | -0.326548 | -0.828191 | 0.195876 | 9227 | 485 |
| factor_volatility_24 | 0.021227 | -0.018953 | -0.046395 | 0.482474 | 9227 | 485 |
| factor_atr_12 | 0.021164 | 0.000536 | 0.001385 | 0.498969 | 12622 | 485 |

### 测试样本，2026

| factor | rank_ic | mean_daily_rank_ic | rank_icir | rank_ic_win_rate | n_obs | n_days |
| --- | --- | --- | --- | --- | --- | --- |
| factor_volatility_24 | 0.108063 | 0.037255 | 0.087985 | 0.520833 | 1827 | 96 |
| factor_macd_hist | -0.080837 | -0.360968 | -0.827666 | 0.229167 | 1539 | 96 |
| factor_macd | 0.072014 | -0.431088 | -1.028928 | 0.145833 | 1827 | 96 |
| factor_opening_range_break_up | 0.059698 | -0.381346 | -1.568664 | 0.072917 | 2979 | 96 |
| factor_opening_range_position | 0.059698 | -0.381346 | -1.568664 | 0.072917 | 2979 | 96 |
| factor_opening_range_break_down | -0.059698 | 0.381346 | 1.568664 | 0.927083 | 2979 | 96 |
| factor_cum_ret | 0.059698 | -0.381346 | -1.568664 | 0.072917 | 2979 | 96 |
| factor_late_trend_eff_24 | 0.055263 | -0.350074 | -0.912056 | 0.177083 | 675 | 96 |
| factor_trend_eff_24 | 0.055263 | -0.350074 | -0.912056 | 0.177083 | 675 | 96 |
| factor_oi_change_12 | 0.053950 | 0.010362 | 0.022149 | 0.552083 | 1827 | 96 |
| factor_trend_lowvol_24 | 0.051217 | -0.355531 | -0.930027 | 0.166667 | 675 | 96 |
| factor_close_pos_36 | 0.048600 | -0.348835 | -0.836506 | 0.218750 | 1347 | 96 |
| factor_vwap_deviation | 0.048248 | -0.355716 | -1.496846 | 0.052083 | 2979 | 96 |
| factor_ret_12 | -0.047620 | -0.374966 | -0.979166 | 0.197917 | 1827 | 96 |
| factor_ma_slope_12_24 | 0.045045 | -0.222141 | -0.495543 | 0.281250 | 1923 | 96 |

## 单因子收益Top

| factor | mean_long_short_return | return_ir | positive_day_rate | final_cum_long_short_return | n_days |
| --- | --- | --- | --- | --- | --- |
| factor_opening_range_break_down | 0.003571 | 0.903802 | 0.907057 | 2.074809 | 581 |
| factor_cum_ret | -0.003546 | -0.906048 | 0.103270 | -2.060264 | 581 |
| factor_opening_range_break_up | -0.003546 | -0.906048 | 0.103270 | -2.060264 | 581 |
| factor_opening_range_position | -0.003546 | -0.906048 | 0.103270 | -2.060264 | 581 |
| factor_macd | -0.003143 | -0.625484 | 0.189329 | -1.825835 | 581 |
| factor_vwap_deviation | -0.003061 | -0.861906 | 0.120482 | -1.778707 | 581 |
| factor_intraday_vwap_slope | -0.002843 | -0.649334 | 0.180723 | -1.651727 | 581 |
| factor_ret_18 | -0.002613 | -0.638869 | 0.216867 | -1.518097 | 581 |
| factor_breakout_36 | -0.002590 | -0.623589 | 0.192771 | -1.504666 | 581 |
| factor_close_pos_36 | -0.002436 | -0.579038 | 0.204819 | -1.415056 | 581 |
| factor_ret_12 | -0.002271 | -0.496368 | 0.227194 | -1.319313 | 581 |
| factor_breakout_24 | -0.002270 | -0.526789 | 0.211704 | -1.318834 | 581 |
| factor_ret_24 | -0.002209 | -0.611181 | 0.204819 | -1.283470 | 581 |
| factor_macd_hist | -0.002191 | -0.426702 | 0.247849 | -1.272713 | 581 |
| factor_ma_slope_6_18 | -0.002183 | -0.417365 | 0.265060 | -1.268394 | 581 |

## 入选候选因子

当前按训练样本RankIC、日度RankIC、单因子收益和相关性综合筛选：

factor_opening_range_break_down, factor_breakout_36, factor_macd, factor_ret_18, factor_intraday_vwap_slope, factor_ret_24

方向校正：`direction=1` 表示高因子值偏多，`direction=-1` 表示训练样本中高因子值偏空，进入综合得分前会翻转。

| factor | direction | rank_ic | mean_daily_rank_ic | mean_long_short_return | selection_score |
| --- | --- | --- | --- | --- | --- |
| factor_opening_range_break_down | 1.000000 | -0.026644 | 0.363432 | 0.003574 | 0.747450 |
| factor_breakout_36 | -1.000000 | 0.043539 | -0.366345 | -0.002578 | 0.667659 |
| factor_macd | -1.000000 | 0.021646 | -0.326548 | -0.003091 | 0.657334 |
| factor_ret_18 | -1.000000 | -0.015988 | -0.319549 | -0.002589 | 0.594402 |
| factor_intraday_vwap_slope | -1.000000 | -0.039555 | -0.271840 | -0.002761 | 0.587505 |
| factor_ret_24 | -1.000000 | -0.000507 | -0.354728 | -0.002297 | 0.584924 |

综合得分方向只用训练样本选择：`composite_direction=-1`。训练样本正向净收益为 -406666.86 元，整体翻转后净收益为 -55323.84 元。

这些因子还没有被宣称为最终实盘因子。建议只有当它们在测试样本、单因子收益曲线、相关性和聚宽正式回测中都表现合理后，再进入策略代码。

## 最终本地扣费回测

训练样本参数搜索只使用2024-2025数据。最终参数：

- threshold: 1.25
- stop_loss_pct: 0.006
- trailing_stop_pct: 0.016
- commission_rate: 0.000023
- slippage_points: 0.4 per side
- multiplier: 200
- quantity: 1 lot per signal
- force_exit_time: 14:55

本地回测规则遵守任务约束：每日14:55强制平仓，出现信号后每次只交易1手，多头和空头分开统计。该回测已经扣除手续费和双边滑点，但仍不替代聚宽真实月合约回测。

| sample | strategy | trade_count | win_rate | avg_win | avg_loss | profit_loss_ratio | total_gross_pnl | total_cost | total_net_pnl | max_drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | long | 339.000000 | 0.477876 | 7974.363144 | -5781.616319 | 1.379262 | 342306.800000 | 73806.059216 | 268500.740784 | -56674.045751 |
| full | short | 307.000000 | 0.400651 | 9188.656680 | -5983.319680 | 1.535712 | 95965.920000 | 66691.969504 | 29273.950496 | -204393.710641 |

### 2026测试样本扣费结果

| sample | strategy | trade_count | win_rate | avg_win | avg_loss | profit_loss_ratio | total_gross_pnl | total_cost | total_net_pnl | max_drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test_2026 | long | 50.000000 | 0.600000 | 7388.720816 | -7743.772965 | 0.954150 | 78557.120000 | 11770.954814 | 66786.165186 | -33500.502031 |
| test_2026 | short | 39.000000 | 0.333333 | 17144.448352 | -7835.883799 | 2.187941 | 28315.440000 | 9170.590185 | 19144.849815 | -66601.118895 |

## 图表

- [图表索引](chart_index.md)
- [研究仪表盘](charts/roadshow_research_dashboard.png)
- [最终扣费回测曲线](charts/roadshow_final_cost_aware_equity.png)
- [Top RankIC](charts/roadshow_top_rankic_neutralized.png)
- [单因子收益Top](charts/roadshow_top_single_factor_returns.png)
- [中性化因子相关性热力图](charts/roadshow_correlation_heatmap_neutralized.png)
- [单因子累计多空收益](charts/roadshow_single_factor_cumulative_returns.png)
- [20日滚动RankIC](charts/roadshow_rankic_rolling_20d.png)
- [分层收益曲线](charts/roadshow_quantile_return_curves.png)

## 生成CSV

- `reports/factor_ic_raw.csv`
- `reports/factor_ic_neutralized.csv`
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
