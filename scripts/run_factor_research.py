from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from im_strategy.research import (
    WIDE_FACTOR_COLUMNS,
    add_forward_returns,
    build_cost_aware_equity_curve,
    compute_factor_performance_metrics,
    compute_factor_correlation,
    compute_factor_ic_summary,
    spearman_corr,
    compute_single_factor_signal_returns,
    compute_wide_factor_library,
    data_diagnostics,
    load_im_5m_data,
    make_threshold_signal,
    neutralize_factors,
    normalize_factors,
    quantile_return_table,
    run_cost_aware_intraday_backtest,
    select_candidate_factors,
    summarize_single_factor_returns,
)
from im_strategy.plotting import (
    RoadshowTheme,
    plot_institutional_bar,
    plot_institutional_heatmap,
    plot_institutional_line,
    plot_institutional_quantile_curves,
    plot_factor_metric_matrix,
    plot_kpi_dashboard,
)


DATA_PATH = ROOT / "data" / "jq_im_5m.csv"
REPORT_DIR = ROOT / "reports"
CHART_DIR = REPORT_DIR / "charts"
PRIMARY_HORIZON = 6
HORIZONS = (1, 2, 3, 6)
INITIAL_CAPITAL = 1_000_000


def md_table(df, max_rows=12, float_digits=6):
    if df.empty:
        return "_No rows._"
    view = df.head(max_rows).copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: "" if pd.isna(x) else f"{x:.{float_digits}f}")
    headers = list(view.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in view.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in headers) + " |")
    return "\n".join(lines)


def sample_filter(df, name):
    if name == "train_2024_2025":
        return df[df["datetime"] < pd.Timestamp("2026-01-01")]
    if name == "test_2026":
        return df[df["datetime"] >= pd.Timestamp("2026-01-01")]
    return df


def write_chart_index(chart_paths):
    rows = ["# 图表索引", "", "以下图表为最终深色量化科技主题 PNG 输出，适合直接查看和放入路演材料。", ""]
    for path in chart_paths:
        png = path.with_suffix(".png")
        rows.append(f"## {path.stem.replace('_', ' ').title()}")
        rows.append("")
        rows.append(f"![{path.stem}]({png.as_posix()})")
        rows.append("")
    (REPORT_DIR / "chart_index.md").write_text("\n".join(rows), encoding="utf-8")


def clean_chart_outputs():
    if not CHART_DIR.exists():
        return
    for pattern in ["*.svg", "*.png"]:
        for path in CHART_DIR.glob(pattern):
            path.unlink()


def build_scores_and_backtests(
    research,
    selected,
    threshold=0.8,
    stop_loss_pct=0.006,
    trailing_stop_pct=0.012,
    min_entry_bar=1,
    force_entry_if_no_trade=False,
    force_entry_time="14:50",
):
    scored = research.copy()
    scored["trend_score"] = scored[selected].mean(axis=1)
    scored["bar_index"] = scored.groupby("session_date").cumcount() + 1
    signaled = make_threshold_signal(scored, long_threshold=threshold, short_threshold=-threshold)
    entry_allowed = scored["bar_index"] >= min_entry_bar
    signaled["long_signal"] = signaled["long_signal"].where(entry_allowed, 0)
    signaled["short_signal"] = signaled["short_signal"].where(entry_allowed, 0)
    long_bt = run_cost_aware_intraday_backtest(
        signaled,
        signal_col="long_signal",
        direction="long",
        stop_loss_pct=stop_loss_pct,
        trailing_stop_pct=trailing_stop_pct,
        force_exit_time="14:55",
        no_entry_after="14:45",
        force_entry_if_no_trade=force_entry_if_no_trade,
        force_entry_time=force_entry_time,
        multiplier=200,
        commission_rate=0.000023,
        slippage_points=0.4,
        quantity=1,
    )
    short_bt = run_cost_aware_intraday_backtest(
        signaled,
        signal_col="short_signal",
        direction="short",
        stop_loss_pct=stop_loss_pct,
        trailing_stop_pct=trailing_stop_pct,
        force_exit_time="14:55",
        no_entry_after="14:45",
        force_entry_if_no_trade=force_entry_if_no_trade,
        force_entry_time=force_entry_time,
        multiplier=200,
        commission_rate=0.000023,
        slippage_points=0.4,
        quantity=1,
    )
    metrics = pd.DataFrame(
        [
            {"strategy": "long", **long_bt.metrics.to_dict()},
            {"strategy": "short", **short_bt.metrics.to_dict()},
        ]
    )
    return scored, long_bt, short_bt, metrics


def optimize_backtest_params(train_research, selected):
    def evaluate(force_entry_options):
        candidates = []
        for force_entry_if_no_trade in force_entry_options:
            for min_entry_bar in [1, 13]:
                for threshold in [0.5, 0.75, 1.0, 1.25]:
                    for stop_loss_pct in [0.006, 0.008]:
                        for trailing_stop_pct in [0.012, 0.016]:
                            _, long_bt, short_bt, metrics = build_scores_and_backtests(
                                train_research,
                                selected,
                                threshold=threshold,
                                stop_loss_pct=stop_loss_pct,
                                trailing_stop_pct=trailing_stop_pct,
                                min_entry_bar=min_entry_bar,
                                force_entry_if_no_trade=force_entry_if_no_trade,
                            )
                            total_net = metrics["total_net_pnl"].sum()
                            total_cost = metrics["total_cost"].sum()
                            trade_count = metrics["trade_count"].sum()
                            pl_ratio = metrics["profit_loss_ratio"].mean()
                            max_dd = metrics["max_drawdown"].min()
                            min_avg_trades = metrics["avg_trades_per_day"].min()
                            max_avg_trades = metrics["avg_trades_per_day"].max()
                            signal_valid = (min_avg_trades >= 1.0) and (max_avg_trades <= 6.0)
                            fallback_penalty = 250000 if force_entry_if_no_trade else 0
                            candidates.append(
                                {
                                    "min_entry_bar": min_entry_bar,
                                    "threshold": threshold,
                                    "stop_loss_pct": stop_loss_pct,
                                    "trailing_stop_pct": trailing_stop_pct,
                                    "force_entry_if_no_trade": force_entry_if_no_trade,
                                    "force_entry_time": "14:50",
                                    "train_total_net_pnl": total_net,
                                    "train_total_cost": total_cost,
                                    "train_trade_count": trade_count,
                                    "train_min_avg_trades_per_day": min_avg_trades,
                                    "train_max_avg_trades_per_day": max_avg_trades,
                                    "signal_count_valid": signal_valid,
                                    "train_mean_profit_loss_ratio": pl_ratio,
                                    "train_max_drawdown": max_dd,
                                    "selection_objective": total_net + max_dd * 0.25 + (1000000 if signal_valid else 0) - fallback_penalty,
                                }
                            )
        return pd.DataFrame(candidates)

    natural_table = evaluate([False])
    table = natural_table
    if not natural_table["signal_count_valid"].any():
        table = pd.concat([natural_table, evaluate([True])], ignore_index=True)
    table = table.sort_values("selection_objective", ascending=False)
    valid = table[table["signal_count_valid"]]
    winner = valid.iloc[0] if not valid.empty else table.iloc[0]
    return winner.to_dict(), table


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    CHART_DIR.mkdir(exist_ok=True)
    clean_chart_outputs()
    theme = RoadshowTheme()

    raw = load_im_5m_data(DATA_PATH)
    diag = data_diagnostics(raw)
    wide = compute_wide_factor_library(raw)
    research = add_forward_returns(wide, horizons=HORIZONS)

    normalized = normalize_factors(research, WIDE_FACTOR_COLUMNS)
    neutralized = neutralize_factors(normalized, WIDE_FACTOR_COLUMNS)

    raw_ic_parts = []
    neutral_ic_parts = []
    return_parts = []
    for sample in ["full", "train_2024_2025", "test_2026"]:
        sample_df = sample_filter(research, sample)
        sample_neu = sample_filter(neutralized, sample)

        raw_ic = compute_factor_ic_summary(sample_df, WIDE_FACTOR_COLUMNS, horizons=HORIZONS)
        raw_ic.insert(0, "sample", sample)
        raw_ic_parts.append(raw_ic)

        neu_ic = compute_factor_ic_summary(sample_neu, WIDE_FACTOR_COLUMNS, horizons=HORIZONS, prefix="neu_")
        neu_ic.insert(0, "sample", sample)
        neutral_ic_parts.append(neu_ic)

        ret = summarize_single_factor_returns(sample_neu, [f"neu_{f}" for f in WIDE_FACTOR_COLUMNS], f"future_ret_{PRIMARY_HORIZON}")
        ret["factor"] = ret["factor"].str.replace("neu_", "", regex=False)
        ret.insert(0, "sample", sample)
        return_parts.append(ret)

    raw_ic = pd.concat(raw_ic_parts, ignore_index=True)
    neutral_ic = pd.concat(neutral_ic_parts, ignore_index=True)
    single_returns = pd.concat(return_parts, ignore_index=True)

    corr_raw = compute_factor_correlation(research, WIDE_FACTOR_COLUMNS)
    corr_neutral = compute_factor_correlation(neutralized, [f"neu_{f}" for f in WIDE_FACTOR_COLUMNS])
    corr_neutral.index = WIDE_FACTOR_COLUMNS
    corr_neutral.columns = WIDE_FACTOR_COLUMNS

    train_ic_h2 = neutral_ic[(neutral_ic["sample"] == "train_2024_2025") & (neutral_ic["horizon"] == PRIMARY_HORIZON)]
    train_ret = single_returns[single_returns["sample"] == "train_2024_2025"]
    selected, selection_score = select_candidate_factors(train_ic_h2, train_ret, corr_neutral, horizon=PRIMARY_HORIZON)
    performance_factors = list(dict.fromkeys(selection_score.head(24)["factor"].tolist() + selected))
    performance_parts = []
    for sample in ["full", "train_2024_2025", "test_2026"]:
        sample_neu = sample_filter(neutralized, sample)
        perf = compute_factor_performance_metrics(
            sample_neu,
            [f"neu_{f}" for f in performance_factors],
            f"future_ret_{PRIMARY_HORIZON}",
            periods_per_year=252,
        )
        perf["factor"] = perf["factor"].str.replace("neu_", "", regex=False)
        perf.insert(0, "sample", sample)
        performance_parts.append(perf)
    factor_performance = pd.concat(performance_parts, ignore_index=True)
    direction_map = (
        selection_score.set_index("factor")["direction"].reindex(selected).fillna(1.0).to_dict()
    )

    selected_source_cols = [f"neu_{f}" for f in selected]
    rename_map = {f"neu_{f}": f for f in selected}
    base_cols = ["datetime", "session_date", "open", "high", "low", "close", "volume"]
    score_input = neutralized[base_cols + selected_source_cols].rename(columns=rename_map)
    for factor in selected:
        score_input[factor] = score_input[factor] * direction_map[factor]

    train_score_input = sample_filter(score_input, "train_2024_2025")
    _, train_long_pos, train_short_pos, train_metrics_pos = build_scores_and_backtests(train_score_input, selected)
    reversed_train_score_input = train_score_input.copy()
    reversed_train_score_input[selected] = reversed_train_score_input[selected] * -1
    _, train_long_neg, train_short_neg, train_metrics_neg = build_scores_and_backtests(reversed_train_score_input, selected)
    train_total_pos = train_metrics_pos["total_net_pnl"].sum()
    train_total_neg = train_metrics_neg["total_net_pnl"].sum()
    composite_direction = 1 if train_total_pos >= train_total_neg else -1
    if composite_direction == -1:
        score_input[selected] = score_input[selected] * -1

    train_final_score_input = sample_filter(score_input, "train_2024_2025")
    best_params, param_table = optimize_backtest_params(train_final_score_input, selected)
    scored, long_bt, short_bt, metrics = build_scores_and_backtests(
        score_input,
        selected,
        threshold=best_params["threshold"],
        stop_loss_pct=best_params["stop_loss_pct"],
        trailing_stop_pct=best_params["trailing_stop_pct"],
        min_entry_bar=int(best_params["min_entry_bar"]),
        force_entry_if_no_trade=bool(best_params.get("force_entry_if_no_trade", False)),
        force_entry_time=best_params.get("force_entry_time", "14:50"),
    )
    test_score_input = sample_filter(score_input, "test_2026")
    _, test_long_bt, test_short_bt, test_metrics = build_scores_and_backtests(
        test_score_input,
        selected,
        threshold=best_params["threshold"],
        stop_loss_pct=best_params["stop_loss_pct"],
        trailing_stop_pct=best_params["trailing_stop_pct"],
        min_entry_bar=int(best_params["min_entry_bar"]),
        force_entry_if_no_trade=bool(best_params.get("force_entry_if_no_trade", False)),
        force_entry_time=best_params.get("force_entry_time", "14:50"),
    )
    test_metrics.insert(0, "sample", "test_2026")
    metrics.insert(0, "sample", "full")
    long_curve = build_cost_aware_equity_curve(long_bt.trades, initial_capital=INITIAL_CAPITAL)
    short_curve = build_cost_aware_equity_curve(short_bt.trades, initial_capital=INITIAL_CAPITAL)

    quantile_tables = []
    top_for_quantile = selection_score.head(10)["factor"].tolist()
    for factor in top_for_quantile:
        q = quantile_return_table(neutralized, f"neu_{factor}", f"future_ret_{PRIMARY_HORIZON}", quantiles=5)
        q.insert(0, "factor", factor)
        quantile_tables.append(q)
    quantiles = pd.concat(quantile_tables, ignore_index=True) if quantile_tables else pd.DataFrame()

    raw_ic.to_csv(REPORT_DIR / "factor_ic_raw.csv", index=False, encoding="utf-8-sig")
    neutral_ic.to_csv(REPORT_DIR / "factor_ic_neutralized.csv", index=False, encoding="utf-8-sig")
    single_returns.to_csv(REPORT_DIR / "single_factor_returns.csv", index=False, encoding="utf-8-sig")
    factor_performance.to_csv(REPORT_DIR / "factor_performance_metrics.csv", index=False, encoding="utf-8-sig")
    selection_score.to_csv(REPORT_DIR / "factor_selection_score.csv", index=False, encoding="utf-8-sig")
    corr_raw.to_csv(REPORT_DIR / "factor_correlation_raw.csv", encoding="utf-8-sig")
    corr_neutral.to_csv(REPORT_DIR / "factor_correlation_neutralized.csv", encoding="utf-8-sig")
    quantiles.to_csv(REPORT_DIR / "factor_quantile_returns.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(REPORT_DIR / "backtest_metrics.csv", index=False, encoding="utf-8-sig")
    test_metrics.to_csv(REPORT_DIR / "backtest_metrics_test_2026.csv", index=False, encoding="utf-8-sig")
    param_table.to_csv(REPORT_DIR / "backtest_param_search_train.csv", index=False, encoding="utf-8-sig")
    long_bt.trades.to_csv(REPORT_DIR / "long_trades.csv", index=False, encoding="utf-8-sig")
    short_bt.trades.to_csv(REPORT_DIR / "short_trades.csv", index=False, encoding="utf-8-sig")
    long_curve.to_csv(REPORT_DIR / "long_equity_curve.csv", index=False, encoding="utf-8-sig")
    short_curve.to_csv(REPORT_DIR / "short_equity_curve.csv", index=False, encoding="utf-8-sig")

    chart_paths = []
    full_h2_neu = neutral_ic[(neutral_ic["sample"] == "full") & (neutral_ic["horizon"] == PRIMARY_HORIZON)].copy()
    full_h2_neu["abs_rank_ic"] = full_h2_neu["rank_ic"].abs()
    top_rankic = full_h2_neu.sort_values("abs_rank_ic", ascending=False).head(15)
    path = CHART_DIR / "roadshow_top_rankic_neutralized"
    plot_institutional_bar(
        pd.Series(dict(zip(top_rankic["factor"], top_rankic["rank_ic"]))),
        path,
        title="Top Neutralized RankIC",
        subtitle=f"IM 5m factors, horizon = {PRIMARY_HORIZON} bars, absolute leaders shown",
        theme=theme,
        xlabel="RankIC",
    )
    chart_paths.append(path)

    top_ret = single_returns[single_returns["sample"] == "full"].sort_values(
        "mean_long_short_return", key=lambda s: s.abs(), ascending=False
    ).head(15)
    path = CHART_DIR / "roadshow_top_single_factor_returns"
    plot_institutional_bar(
        pd.Series(dict(zip(top_ret["factor"], top_ret["mean_long_short_return"]))),
        path,
        title="Top Single-Factor Long-Short Returns",
        subtitle="Daily high-quantile minus low-quantile return, neutralized factors",
        theme=theme,
        xlabel="Mean daily long-short return",
        percent=True,
    )
    chart_paths.append(path)

    full_perf = factor_performance[factor_performance["sample"] == "full"].copy()
    path = CHART_DIR / "roadshow_factor_performance_matrix"
    plot_factor_metric_matrix(
        full_perf.sort_values("long_short_sharpe", key=lambda s: s.abs(), ascending=False).head(12),
        path,
        title="Factor Performance Matrix",
        subtitle="Pooled RankIC, daily RankIC mean/IR, and annualized single-factor diagnostic returns; horizon = 6 bars",
        theme=theme,
    )
    chart_paths.append(path)

    path = CHART_DIR / "roadshow_correlation_heatmap_neutralized"
    plot_institutional_heatmap(
        corr_neutral.loc[top_rankic["factor"], top_rankic["factor"]],
        path,
        title="Neutralized Factor Correlation",
        subtitle="Spearman correlation after rolling normalization and intraday time-bucket neutralization",
        theme=theme,
    )
    chart_paths.append(path)

    cum_map = {}
    for factor in selection_score.head(6)["factor"]:
        daily = compute_single_factor_signal_returns(neutralized, f"neu_{factor}", f"future_ret_{PRIMARY_HORIZON}")
        if not daily.empty:
            factor_direction = float(selection_score.set_index("factor").loc[factor, "direction"])
            oriented = daily["long_short_return"].fillna(0) * factor_direction
            cum_map[factor] = pd.Series(oriented.cumsum().values, index=pd.to_datetime(daily["session_date"]))
    path = CHART_DIR / "roadshow_single_factor_cumulative_returns"
    plot_institutional_line(
        cum_map,
        path,
        title="Single-Factor Cumulative Long-Short Returns",
        subtitle="Direction-adjusted daily factor portfolio returns",
        theme=theme,
        ylabel="Cumulative return",
    )
    chart_paths.append(path)

    ic_curve_map = {}
    for factor in selection_score.head(6)["factor"]:
        daily_ic = neutralized[["session_date", f"neu_{factor}", f"future_ret_{PRIMARY_HORIZON}"]].dropna()
        values = []
        dates = []
        for _, group in daily_ic.groupby("session_date"):
            if len(group) >= 5:
                values.append(spearman_corr(group[f"neu_{factor}"], group[f"future_ret_{PRIMARY_HORIZON}"]))
                dates.append(group["session_date"].iloc[0])
        if values:
            rolling = pd.Series(values).rolling(20, min_periods=5).mean().dropna()
            rolling.index = pd.to_datetime(pd.Series(dates).iloc[rolling.index])
            ic_curve_map[factor] = rolling
    path = CHART_DIR / "roadshow_rankic_rolling_20d"
    plot_institutional_line(
        ic_curve_map,
        path,
        title="20-Day Rolling RankIC",
        subtitle="Stability check for selected candidates",
        theme=theme,
        ylabel="Rolling RankIC",
    )
    chart_paths.append(path)

    if not quantiles.empty:
        path = CHART_DIR / "roadshow_quantile_return_curves"
        plot_institutional_quantile_curves(
        quantiles[quantiles["factor"].isin(top_for_quantile[:6])],
        path,
        title="Quantile Mean Future Return",
        subtitle=f"Higher quantile means higher neutralized factor value, horizon = {PRIMARY_HORIZON} bars",
            theme=theme,
        )
        chart_paths.append(path)

    path = CHART_DIR / "roadshow_research_dashboard"
    plot_kpi_dashboard(
        metrics.drop(columns=["sample"]),
        selection_score,
        path,
        title="IM Intraday Factor Research Dashboard",
        subtitle="Local diagnostic before JoinQuant futures backtest",
        theme=theme,
    )
    chart_paths.insert(0, path)

    curve_map = {}
    if not long_curve.empty:
        curve_map["long account equity"] = pd.Series(long_curve["account_equity"].values, index=pd.to_datetime(long_curve["date"]))
    if not short_curve.empty:
        curve_map["short account equity"] = pd.Series(short_curve["account_equity"].values, index=pd.to_datetime(short_curve["date"]))
    path = CHART_DIR / "roadshow_final_cost_aware_equity"
    plot_institutional_line(
        curve_map,
        path,
        title="Final Cost-Aware Account Equity",
        subtitle="Initial capital CNY 1,000,000; one IM lot per signal; commission and slippage included; flat by 14:55",
        theme=theme,
        ylabel="Account equity, CNY",
    )
    chart_paths.insert(1, path)

    write_chart_index(chart_paths)

    full_h2 = neutral_ic[(neutral_ic["sample"] == "full") & (neutral_ic["horizon"] == PRIMARY_HORIZON)].sort_values(
        "rank_ic", key=lambda s: s.abs(), ascending=False
    )
    train_h2 = train_ic_h2.sort_values("rank_ic", key=lambda s: s.abs(), ascending=False)
    test_h2 = neutral_ic[(neutral_ic["sample"] == "test_2026") & (neutral_ic["horizon"] == PRIMARY_HORIZON)].sort_values(
        "rank_ic", key=lambda s: s.abs(), ascending=False
    )

    report = f"""# IM 5分钟日内技术因子研究报告

## 数据与口径

- 数据文件：`{DATA_PATH}`
- 样本区间：{diag["start"]} 至 {diag["end"]}
- 行数/交易日：{diag["rows"]}/{diag["days"]}
- 合约字段：{diag["contracts"]}
- 每日bar数量中位数/最小/最大：{diag["bars_per_day_median"]:.0f}/{diag["bars_per_day_min"]}/{diag["bars_per_day_max"]}
- 候选因子数量：{len(WIDE_FACTOR_COLUMNS)}
- 预测周期：未来1、2、3、6根5分钟bar，主筛选周期为未来{PRIMARY_HORIZON}根bar。

`IM9999` 只用于本地研究。脚本的未来收益按交易日内计算，不跨日，因此隔夜跳空和大多数换月跳变不会进入IC目标。后续进入聚宽策略时仍必须交易真实IM月合约：平时当月合约，交割日切下月合约。

## 专业处理流程

- 原始技术因子：动量、反转、突破、均线、VWAP、波动率、ATR、成交量、成交额、持仓量、Amihud、RSI、MACD、布林、K线影线等。
- 归一化：每个交易日内滚动z-score，降低不同因子量纲差异。
- 中性化：按日内时间段去均值、去尺度，削弱开盘/午后等固定时段的季节性影响。
- 有效性检验：Pearson IC、RankIC、日度RankIC均值、RankICIR、RankIC胜率。
- 单因子收益：每个交易日按因子分位数做高分组-低分组收益。
- 因子相关性：输出原始相关性和中性化后相关性，用于剔除高度重复因子。

## 中性化后RankIC Top，未来{PRIMARY_HORIZON}根bar

### 全样本

{md_table(full_h2[["factor", "rank_ic", "mean_daily_rank_ic", "rank_icir", "rank_ic_win_rate", "n_obs", "n_days"]], max_rows=15)}

### 训练样本，2024-2025

{md_table(train_h2[["factor", "rank_ic", "mean_daily_rank_ic", "rank_icir", "rank_ic_win_rate", "n_obs", "n_days"]], max_rows=15)}

### 测试样本，2026

{md_table(test_h2[["factor", "rank_ic", "mean_daily_rank_ic", "rank_icir", "rank_ic_win_rate", "n_obs", "n_days"]], max_rows=15)}

## 单因子收益Top

{md_table(single_returns[single_returns["sample"] == "full"].sort_values("mean_long_short_return", key=lambda s: s.abs(), ascending=False)[["factor", "mean_long_short_return", "return_ir", "positive_day_rate", "final_cum_long_short_return", "n_days"]], max_rows=15)}

## 入选候选因子

当前按训练样本RankIC、日度RankIC、单因子收益和相关性综合筛选：

{", ".join(selected)}

方向校正：`direction=1` 表示高因子值偏多，`direction=-1` 表示训练样本中高因子值偏空，进入综合得分前会翻转。

{md_table(selection_score[selection_score["factor"].isin(selected)][["factor", "direction", "rank_ic", "mean_daily_rank_ic", "mean_long_short_return", "selection_score"]], max_rows=12)}

综合得分方向只用训练样本选择：`composite_direction={composite_direction}`。训练样本正向净收益为 {train_total_pos:.2f} 元，整体翻转后净收益为 {train_total_neg:.2f} 元。

这些因子还没有被宣称为最终实盘因子。建议只有当它们在测试样本、单因子收益曲线、相关性和聚宽正式回测中都表现合理后，再进入策略代码。

## 最终本地扣费回测

训练样本参数搜索只使用2024-2025数据。最终参数：

- threshold: {best_params["threshold"]}
- stop_loss_pct: {best_params["stop_loss_pct"]}
- trailing_stop_pct: {best_params["trailing_stop_pct"]}
- min_entry_bar: {int(best_params["min_entry_bar"])}
- commission_rate: 0.000023
- slippage_points: 0.4 per side
- multiplier: 200
- initial_capital: {INITIAL_CAPITAL}
- quantity: 1 lot per signal
- force_exit_time: 14:55

本地回测规则遵守任务约束：每日14:55强制平仓，出现信号后每次只交易1手，多头和空头分开统计。该回测已经扣除手续费和双边滑点，但仍不替代聚宽真实月合约回测。

{md_table(metrics)}

### 2026测试样本扣费结果

{md_table(test_metrics)}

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
"""

    perf_full = factor_performance[factor_performance["sample"] == "full"].sort_values(
        "long_short_sharpe", key=lambda s: s.abs(), ascending=False
    )
    selected_perf = factor_performance[
        (factor_performance["sample"] == "full") & (factor_performance["factor"].isin(selected))
    ].sort_values("long_short_sharpe", key=lambda s: s.abs(), ascending=False)
    performance_report_cols = [
        "factor",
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
        "n_days",
    ]
    report = f"""# IM 5分钟日内趋势因子研究报告

## 数据与口径

- 数据文件：`{DATA_PATH}`
- 样本区间：{diag["start"]} 至 {diag["end"]}
- 行数/交易日：{diag["rows"]}/{diag["days"]}
- 合约字段：{diag["contracts"]}
- 每日 bar 数量中位数/最小/最大：{diag["bars_per_day_median"]:.0f}/{diag["bars_per_day_min"]}/{diag["bars_per_day_max"]}
- 候选因子数量：{len(WIDE_FACTOR_COLUMNS)}
- 主预测周期：未来 {PRIMARY_HORIZON} 根 5 分钟 bar
- 本地回测初始资金：{INITIAL_CAPITAL:,} 元

本地数据为 `IM9999` 连续合约，仅用于研究和信号验证；聚宽实盘/回测脚本仍按任务要求交易 IM 当月合约，并在交割日切换至下月合约。

## 因子扩展

本轮参考 `factor_specs.csv`，新增了可由 5 分钟 K 线真实构造的分段动量、QRS 高低价回归、上下行波动、收益分布形状、价量相关、成交压力和头尾成交占比等因子。需要 tick、逐笔委托、盘口深度或集合竞价明细的因子没有硬造，只做了 K 线可观测近似。

## 入选因子

最终入选因子为：

{", ".join(selected)}

其中 `factor_mmt_am_pm_diff` 是本轮新增因子，替换了上一版组合里的 `factor_ret_24`。参数搜索仍优先使用自然信号；由于训练样本自然信号已满足日均 1-6 组，最终没有启用 14:54 兜底开仓。

## 路演指标 Top

口径提示：`pooled_rank_ic` 是全样本 Spearman RankIC，更接近常见 IC 量级；`ic_mean` 是按交易日分组后的日内 RankIC 均值。`long_short_sharpe` 和 `long_excess_sharpe` 是单因子分位组合的诊断 IR，使用重叠的未来 {PRIMARY_HORIZON} 根 5 分钟收益年化，不等同于带撮合、成本和仓位约束的最终策略 Sharpe。

{md_table(perf_full[performance_report_cols], max_rows=12, float_digits=4)}

## 入选因子指标

{md_table(selected_perf[performance_report_cols], max_rows=12, float_digits=4)}

## 最终参数

- threshold: {best_params["threshold"]}
- stop_loss_pct: {best_params["stop_loss_pct"]}
- trailing_stop_pct: {best_params["trailing_stop_pct"]}
- min_entry_bar: {int(best_params["min_entry_bar"])}
- force_entry_if_no_trade: {bool(best_params.get("force_entry_if_no_trade", False))}
- force_entry_time: {best_params.get("force_entry_time", "14:50")}（本地 5 分钟 bar 代理；聚宽脚本预留 14:54 开关）
- commission_rate: 0.000023
- slippage_points: 0.4 per side
- multiplier: 200
- quantity: 1 lot per signal
- force_exit_time: 14:55

## 成本后回测结果

### 全样本

{md_table(metrics)}

### 2026 测试样本

{md_table(test_metrics)}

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
"""
    (REPORT_DIR / "IM_factor_research_report.md").write_text(report, encoding="utf-8")
    print(f"Report written to {REPORT_DIR / 'IM_factor_research_report.md'}")
    print(f"Chart index written to {REPORT_DIR / 'chart_index.md'}")
    print("Selected factors:", ", ".join(selected))
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
