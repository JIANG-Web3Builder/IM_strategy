from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import pandas as pd


FACTOR_COLUMNS = [
    "factor_breakout",
    "factor_mom_voladj",
    "factor_ma_slope",
    "factor_vwap_deviation",
    "factor_volume_confirm",
]

WIDE_FACTOR_COLUMNS = [
    "factor_ret_1",
    "factor_ret_2",
    "factor_ret_3",
    "factor_ret_6",
    "factor_ret_12",
    "factor_ret_18",
    "factor_ret_24",
    "factor_ret_36",
    "factor_reverse_1",
    "factor_reverse_3",
    "factor_volatility_6",
    "factor_volatility_12",
    "factor_volatility_24",
    "factor_volatility_36",
    "factor_atr_6",
    "factor_atr_12",
    "factor_close_pos_6",
    "factor_close_pos_12",
    "factor_close_pos_24",
    "factor_close_pos_36",
    "factor_breakout_12",
    "factor_breakout_24",
    "factor_breakout_36",
    "factor_ma_slope_6_18",
    "factor_ma_slope_12_24",
    "factor_ma_gap_6_18",
    "factor_cum_ret",
    "factor_vwap_deviation",
    "factor_intraday_vwap_slope",
    "factor_opening_range_width",
    "factor_opening_range_position",
    "factor_opening_range_break_up",
    "factor_opening_range_break_down",
    "factor_volume_z_12",
    "factor_volume_ratio_12",
    "factor_amount_ratio_12",
    "factor_oi_change_1",
    "factor_oi_change_3",
    "factor_oi_change_6",
    "factor_oi_change_12",
    "factor_price_oi_confirm_12",
    "factor_amihud_12",
    "factor_rsi_6",
    "factor_rsi_12",
    "factor_macd",
    "factor_macd_hist",
    "factor_boll_z_20",
    "factor_range_1",
    "factor_upper_shadow",
    "factor_lower_shadow",
    "factor_body_strength",
    "factor_volume_confirm",
    "factor_mom_voladj",
    "factor_trend_eff_12",
    "factor_trend_eff_24",
    "factor_trend_eff_36",
    "factor_trend_lowvol_24",
    "factor_vol_compress_break_24",
    "factor_reversal_extreme_24",
    "factor_vwap_trend_confirm_24",
    "factor_late_trend_eff_24",
    "factor_mmt_am",
    "factor_mmt_pm",
    "factor_mmt_last30",
    "factor_mmt_am_pm_diff",
    "factor_qrs_beta_24",
    "factor_qrs_r2_24",
    "factor_qrs_beta_r2_24",
    "factor_top_volume_ret_20",
    "factor_pos_volume_ret_20",
    "factor_neg_volume_ret_20",
    "factor_up_vol_24",
    "factor_down_vol_24",
    "factor_up_down_vol_ratio_24",
    "factor_shape_skew_24",
    "factor_shape_kurt_24",
    "factor_shape_skew_kurt_ratio_24",
    "factor_corr_ret_volume_24",
    "factor_corr_ret_volchg_24",
    "factor_corr_price_volume_24",
    "factor_corr_price_lag_volume_24",
    "factor_chip_pos_pressure_24",
    "factor_chip_neg_pressure_24",
    "factor_chip_pressure_diff_24",
    "factor_head_volume_share",
    "factor_tail_volume_share",
]


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    metrics: pd.Series


def load_im_5m_data(path):
    path = Path(path)
    df = pd.read_csv(path)
    if "datetime" not in df.columns:
        raise ValueError("CSV must contain a datetime column")

    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    df["session_date"] = df["datetime"].dt.date

    numeric_cols = ["open", "high", "low", "close", "volume", "amount", "open_interest"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    required = ["open", "high", "low", "close", "volume"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    return df


def ensure_session_date(df):
    result = df.copy()
    if "datetime" in result.columns:
        result["datetime"] = pd.to_datetime(result["datetime"])
    if "session_date" not in result.columns:
        result["session_date"] = result["datetime"].dt.date
    return result


def _group_transform(df, column, func):
    return df.groupby("session_date", group_keys=False)[column].transform(func)


def _safe_div(numerator, denominator):
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def spearman_corr(left, right):
    pair = pd.concat([left, right], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < 3:
        return np.nan
    ranked = pair.rank(method="average")
    if ranked.iloc[:, 0].std(ddof=1) == 0 or ranked.iloc[:, 1].std(ddof=1) == 0:
        return np.nan
    return ranked.iloc[:, 0].corr(ranked.iloc[:, 1])


def pearson_corr(left, right):
    pair = pd.concat([left, right], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < 3:
        return np.nan
    if pair.iloc[:, 0].std(ddof=1) == 0 or pair.iloc[:, 1].std(ddof=1) == 0:
        return np.nan
    return pair.iloc[:, 0].corr(pair.iloc[:, 1])


def compute_trend_factors(df):
    result = ensure_session_date(df).sort_values("datetime").reset_index(drop=True)
    result["ret_1"] = _group_transform(result, "close", lambda s: s.pct_change())
    result["ret_3"] = _group_transform(result, "close", lambda s: s.pct_change(3))

    prev_high = _group_transform(
        result,
        "high",
        lambda s: s.rolling(12, min_periods=3).max().shift(1),
    )
    prev_low = _group_transform(
        result,
        "low",
        lambda s: s.rolling(12, min_periods=3).min().shift(1),
    )
    channel_width = (prev_high - prev_low).replace(0, np.nan)
    result["factor_breakout"] = ((result["close"] - prev_high) / channel_width).clip(-3, 3)

    intraday_vol = _group_transform(
        result,
        "ret_1",
        lambda s: s.rolling(12, min_periods=6).std(),
    )
    result["factor_mom_voladj"] = _safe_div(result["ret_3"], intraday_vol).clip(-5, 5)

    ma_short = _group_transform(result, "close", lambda s: s.rolling(6, min_periods=3).mean())
    ma_long = _group_transform(result, "close", lambda s: s.rolling(18, min_periods=9).mean())
    result["factor_ma_slope"] = _safe_div(ma_short - ma_long, result["close"])

    vol_cumsum = result.groupby("session_date")["volume"].cumsum()
    pxv_cumsum = (result["close"] * result["volume"]).groupby(result["session_date"]).cumsum()
    intraday_vwap = _safe_div(pxv_cumsum, vol_cumsum)
    result["factor_vwap_deviation"] = _safe_div(result["close"] - intraday_vwap, intraday_vwap)

    vol_base = _group_transform(
        result,
        "volume",
        lambda s: s.rolling(12, min_periods=6).median(),
    )
    result["factor_volume_confirm"] = np.sign(result["ret_3"]) * _safe_div(result["volume"], vol_base)
    result["factor_volume_confirm"] = result["factor_volume_confirm"].clip(-5, 5)

    return result


def add_forward_returns(df, horizons=(1, 2, 3)):
    result = ensure_session_date(df).sort_values("datetime").reset_index(drop=True)
    grouped_close = result.groupby("session_date")["close"]
    for horizon in horizons:
        future_close = grouped_close.shift(-horizon)
        result[f"future_ret_{horizon}"] = future_close / result["close"] - 1
    return result


def compute_ic_table(df, factors, horizons=(1, 2, 3)):
    rows = []
    for factor in factors:
        for horizon in horizons:
            ret_col = f"future_ret_{horizon}"
            valid = df[[factor, ret_col, "session_date"]].replace([np.inf, -np.inf], np.nan).dropna()
            overall_ic = spearman_corr(valid[factor], valid[ret_col])

            daily_ic = valid.groupby("session_date")[[factor, ret_col]].apply(
                lambda x: spearman_corr(x[factor], x[ret_col]) if len(x) >= 5 else np.nan
            )
            daily_ic = daily_ic.dropna()
            daily_std = daily_ic.std(ddof=1)
            rows.append(
                {
                    "factor": factor,
                    "horizon": horizon,
                    "ic": overall_ic,
                    "mean_daily_ic": daily_ic.mean() if len(daily_ic) else np.nan,
                    "icir": daily_ic.mean() / daily_std if daily_std and not np.isnan(daily_std) else np.nan,
                    "ic_win_rate": (daily_ic > 0).mean() if len(daily_ic) else np.nan,
                    "n_obs": len(valid),
                    "n_days": valid["session_date"].nunique(),
                }
            )
    return pd.DataFrame(rows)


def compute_factor_correlation(df, factors):
    ranked = df[factors].replace([np.inf, -np.inf], np.nan).rank(method="average")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return ranked.corr()


def quantile_return_table(df, factor, return_col, quantiles=5):
    valid = df[[factor, return_col]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if valid.empty:
        return pd.DataFrame(columns=["quantile", "mean_return", "median_return", "count"])

    valid["quantile"] = pd.qcut(valid[factor], quantiles, labels=False, duplicates="drop") + 1
    return (
        valid.groupby("quantile", dropna=True)[return_col]
        .agg(mean_return="mean", median_return="median", count="count")
        .reset_index()
    )


def zscore_by_session(df, factors, window=48):
    result = ensure_session_date(df)
    for factor in factors:
        mean = _group_transform(result, factor, lambda s: s.rolling(window, min_periods=12).mean())
        std = _group_transform(result, factor, lambda s: s.rolling(window, min_periods=12).std())
        result[f"z_{factor}"] = _safe_div(result[factor] - mean, std).clip(-3, 3)
    return result


def build_trend_score(df, factors):
    result = zscore_by_session(df.copy(), factors)
    z_cols = [f"z_{factor}" for factor in factors]
    result["trend_score"] = result[z_cols].mean(axis=1)
    return result


def make_threshold_signal(df, score_col="trend_score", long_threshold=0.8, short_threshold=-0.8):
    result = df.copy()
    result["long_signal"] = (result[score_col] >= long_threshold).astype(int)
    result["short_signal"] = (result[score_col] <= short_threshold).astype(int) * -1
    return result


def run_trailing_backtest(
    df,
    signal_col,
    direction,
    stop_loss_pct=0.006,
    trailing_stop_pct=0.01,
    force_exit_time="14:55",
):
    if direction not in {"long", "short"}:
        raise ValueError("direction must be long or short")

    bars = ensure_session_date(df).sort_values("datetime").reset_index(drop=True)
    total_session_days = bars["session_date"].nunique()
    force_exit = pd.to_datetime(force_exit_time).time()
    trades = []
    position = None

    for _, row in bars.iterrows():
        now = row["datetime"]
        close = float(row["close"])
        high = float(row["high"])
        low = float(row["low"])
        signal = row.get(signal_col, 0)

        if position is None:
            active_signal = signal > 0 if direction == "long" else signal < 0
            if active_signal and now.time() < force_exit:
                position = {
                    "entry_time": now,
                    "entry_price": close,
                    "best_price": close,
                    "session_date": row["session_date"],
                }
            continue

        exit_reason = None
        exit_price = close
        if direction == "long":
            position["best_price"] = max(position["best_price"], high)
            stop_price = position["entry_price"] * (1 - stop_loss_pct)
            trail_price = position["best_price"] * (1 - trailing_stop_pct)
            if low <= stop_price:
                exit_reason = "stop_loss"
                exit_price = stop_price
            elif low <= trail_price and position["best_price"] > position["entry_price"]:
                exit_reason = "trailing_stop"
                exit_price = trail_price
        else:
            position["best_price"] = min(position["best_price"], low)
            stop_price = position["entry_price"] * (1 + stop_loss_pct)
            trail_price = position["best_price"] * (1 + trailing_stop_pct)
            if high >= stop_price:
                exit_reason = "stop_loss"
                exit_price = stop_price
            elif high >= trail_price and position["best_price"] < position["entry_price"]:
                exit_reason = "trailing_stop"
                exit_price = trail_price

        if now.time() >= force_exit:
            exit_reason = "force_exit"
            exit_price = close

        if exit_reason:
            multiplier = 1 if direction == "long" else -1
            pnl = (exit_price - position["entry_price"]) * multiplier
            trades.append(
                {
                    "direction": direction,
                    "entry_time": position["entry_time"],
                    "exit_time": now,
                    "entry_price": position["entry_price"],
                    "exit_price": exit_price,
                    "pnl": pnl,
                    "return": pnl / position["entry_price"],
                    "exit_reason": exit_reason,
                }
            )
            position = None

    trades_df = pd.DataFrame(trades)
    metrics = summarize_trades(trades_df)
    return BacktestResult(trades=trades_df, metrics=metrics)


def summarize_trades(trades):
    if trades.empty:
        return pd.Series(
            {
                "trade_count": 0,
                "win_rate": np.nan,
                "avg_win": np.nan,
                "avg_loss": np.nan,
                "profit_loss_ratio": np.nan,
                "total_pnl_points": 0.0,
                "max_loss_points": np.nan,
            }
        )

    wins = trades.loc[trades["pnl"] > 0, "pnl"]
    losses = trades.loc[trades["pnl"] < 0, "pnl"]
    avg_win = wins.mean() if len(wins) else np.nan
    avg_loss = losses.mean() if len(losses) else np.nan
    return pd.Series(
        {
            "trade_count": len(trades),
            "win_rate": (trades["pnl"] > 0).mean(),
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_loss_ratio": avg_win / abs(avg_loss) if avg_loss and not np.isnan(avg_loss) else np.nan,
            "total_pnl_points": trades["pnl"].sum(),
            "max_loss_points": losses.min() if len(losses) else np.nan,
        }
    )


def run_cost_aware_intraday_backtest(
    df,
    signal_col,
    direction,
    stop_loss_pct=0.006,
    trailing_stop_pct=0.012,
    force_exit_time="14:55",
    no_entry_after="14:45",
    force_entry_if_no_trade=False,
    force_entry_time="14:54",
    multiplier=200,
    commission_rate=0.000023,
    slippage_points=0.4,
    quantity=1,
):
    if direction not in {"long", "short"}:
        raise ValueError("direction must be long or short")
    if quantity != 1:
        raise ValueError("task requirement fixes each signal quantity at one lot")

    bars = ensure_session_date(df).sort_values("datetime").reset_index(drop=True)
    total_session_days = bars["session_date"].nunique()
    force_exit = pd.to_datetime(force_exit_time).time()
    no_entry = pd.to_datetime(no_entry_after).time()
    force_entry = pd.to_datetime(force_entry_time).time()
    trades = []
    position = None
    current_session = None
    session_opened = False

    for _, row in bars.iterrows():
        now = row["datetime"]
        close = float(row["close"])
        high = float(row["high"])
        low = float(row["low"])
        signal = row.get(signal_col, 0)
        if current_session != row["session_date"]:
            current_session = row["session_date"]
            session_opened = False

        if position is None:
            active_signal = signal > 0 if direction == "long" else signal < 0
            forced_signal = (
                force_entry_if_no_trade
                and not session_opened
                and now.time() >= force_entry
                and now.time() < force_exit
            )
            if ((active_signal and now.time() < no_entry) or forced_signal) and now.time() < force_exit:
                position = {
                    "entry_time": now,
                    "entry_price": close,
                    "best_price": close,
                    "session_date": row["session_date"],
                    "entry_reason": "force_entry" if forced_signal and not active_signal else "signal",
                }
                session_opened = True
            continue

        exit_reason = None
        exit_price = close
        if direction == "long":
            position["best_price"] = max(position["best_price"], high)
            stop_price = position["entry_price"] * (1 - stop_loss_pct)
            trail_price = position["best_price"] * (1 - trailing_stop_pct)
            if low <= stop_price:
                exit_reason = "stop_loss"
                exit_price = stop_price
            elif low <= trail_price and position["best_price"] > position["entry_price"]:
                exit_reason = "trailing_stop"
                exit_price = trail_price
        else:
            position["best_price"] = min(position["best_price"], low)
            stop_price = position["entry_price"] * (1 + stop_loss_pct)
            trail_price = position["best_price"] * (1 + trailing_stop_pct)
            if high >= stop_price:
                exit_reason = "stop_loss"
                exit_price = stop_price
            elif high >= trail_price and position["best_price"] < position["entry_price"]:
                exit_reason = "trailing_stop"
                exit_price = trail_price

        if now.time() >= force_exit:
            exit_reason = "force_exit"
            exit_price = close

        if exit_reason:
            exit_time = now
            if exit_reason == "force_exit":
                exit_time = pd.Timestamp.combine(now.date(), force_exit)
            side_multiplier = 1 if direction == "long" else -1
            gross_points = (exit_price - position["entry_price"]) * side_multiplier
            gross_pnl = gross_points * multiplier * quantity
            commission = (position["entry_price"] + exit_price) * multiplier * quantity * commission_rate
            slippage_cost = slippage_points * 2 * multiplier * quantity
            total_cost = commission + slippage_cost
            net_pnl = gross_pnl - total_cost
            trades.append(
                {
                    "direction": direction,
                    "quantity": quantity,
                    "entry_time": position["entry_time"],
                    "exit_time": exit_time,
                    "entry_price": position["entry_price"],
                    "exit_price": exit_price,
                    "entry_reason": position.get("entry_reason", "signal"),
                    "gross_points": gross_points,
                    "gross_pnl": gross_pnl,
                    "commission": commission,
                    "slippage_cost": slippage_cost,
                    "total_cost": total_cost,
                    "net_pnl": net_pnl,
                    "net_points": net_pnl / (multiplier * quantity),
                    "exit_reason": exit_reason,
                }
            )
            position = None

    trades_df = pd.DataFrame(trades)
    metrics = summarize_cost_aware_trades(trades_df, total_session_days=total_session_days)
    return BacktestResult(trades=trades_df, metrics=metrics)


def summarize_cost_aware_trades(trades, total_session_days=None):
    total_session_days = total_session_days or 0
    if trades.empty:
        return pd.Series(
            {
                "trade_count": 0,
                "trading_days": total_session_days,
                "avg_trades_per_day": 0.0,
                "win_rate": np.nan,
                "avg_win": np.nan,
                "avg_loss": np.nan,
                "profit_loss_ratio": np.nan,
                "total_gross_pnl": 0.0,
                "total_cost": 0.0,
                "total_net_pnl": 0.0,
                "max_drawdown": np.nan,
            }
        )

    wins = trades.loc[trades["net_pnl"] > 0, "net_pnl"]
    losses = trades.loc[trades["net_pnl"] < 0, "net_pnl"]
    avg_win = wins.mean() if len(wins) else np.nan
    avg_loss = losses.mean() if len(losses) else np.nan
    curve = build_cost_aware_equity_curve(trades)
    return pd.Series(
        {
            "trade_count": len(trades),
            "trading_days": total_session_days,
            "avg_trades_per_day": len(trades) / total_session_days if total_session_days else np.nan,
            "win_rate": (trades["net_pnl"] > 0).mean(),
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_loss_ratio": avg_win / abs(avg_loss) if avg_loss and not np.isnan(avg_loss) else np.nan,
            "total_gross_pnl": trades["gross_pnl"].sum(),
            "total_cost": trades["total_cost"].sum(),
            "total_net_pnl": trades["net_pnl"].sum(),
            "max_drawdown": curve["drawdown"].min() if not curve.empty else np.nan,
        }
    )


def build_cost_aware_equity_curve(trades, initial_capital=1_000_000):
    if trades.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "daily_net_pnl",
                "cum_net_pnl",
                "account_equity",
                "running_max",
                "drawdown",
                "drawdown_pct",
            ]
        )
    result = trades.copy()
    result["date"] = pd.to_datetime(result["exit_time"]).dt.date
    curve = result.groupby("date")["net_pnl"].sum().rename("daily_net_pnl").reset_index()
    first_date = pd.to_datetime(curve["date"].iloc[0]) - pd.Timedelta(days=1)
    initial_row = pd.DataFrame(
        [{"date": first_date.date(), "daily_net_pnl": 0.0}]
    )
    curve = pd.concat([initial_row, curve], ignore_index=True)
    curve["cum_net_pnl"] = curve["daily_net_pnl"].cumsum()
    curve["account_equity"] = initial_capital + curve["cum_net_pnl"]
    curve["running_max"] = curve["account_equity"].cummax()
    curve["drawdown"] = curve["account_equity"] - curve["running_max"]
    curve["drawdown_pct"] = curve["drawdown"] / curve["running_max"].replace(0, np.nan)
    return curve


def data_diagnostics(df):
    bars = ensure_session_date(df)
    counts = bars.groupby("session_date").size()
    ret_abs = bars["close"].pct_change().abs()
    return {
        "rows": len(bars),
        "start": bars["datetime"].min(),
        "end": bars["datetime"].max(),
        "contracts": bars["contract"].value_counts().to_dict() if "contract" in bars.columns else {},
        "days": counts.size,
        "bars_per_day_median": float(counts.median()),
        "bars_per_day_min": int(counts.min()),
        "bars_per_day_max": int(counts.max()),
        "large_abs_return_99pct": float(ret_abs.quantile(0.99)),
        "large_abs_return_999pct": float(ret_abs.quantile(0.999)),
    }


def _rolling_by_session(df, column, window, func, min_periods=None):
    if min_periods is None:
        min_periods = max(2, window // 2)
    min_periods = min(window, min_periods)
    return _group_transform(df, column, lambda s: getattr(s.rolling(window, min_periods=min_periods), func)())


def _ema_by_session(df, column, span):
    return _group_transform(df, column, lambda s: s.ewm(span=span, adjust=False, min_periods=max(2, span // 2)).mean())


def _rolling_corr_pair_by_session(df, left, right, window, min_periods=None):
    if min_periods is None:
        min_periods = max(3, window // 2)
    values = []
    for _, group in df.groupby("session_date", sort=False):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            values.append(group[left].rolling(window, min_periods=min_periods).corr(group[right]))
    if not values:
        return pd.Series(index=df.index, dtype=float)
    return pd.concat(values).sort_index()


def _rolling_beta_pair_by_session(df, y_col, x_col, window, min_periods=None):
    if min_periods is None:
        min_periods = max(3, window // 2)
    values = []
    for _, group in df.groupby("session_date", sort=False):
        cov = group[y_col].rolling(window, min_periods=min_periods).cov(group[x_col])
        var = group[x_col].rolling(window, min_periods=min_periods).var()
        values.append(_safe_div(cov, var))
    if not values:
        return pd.Series(index=df.index, dtype=float)
    return pd.concat(values).sort_index()


def compute_wide_factor_library(df):
    result = ensure_session_date(df).sort_values("datetime").reset_index(drop=True)
    result["time_bucket"] = result["datetime"].dt.strftime("%H:%M")
    result["ret_1"] = _group_transform(result, "close", lambda s: s.pct_change())

    for window in [1, 2, 3, 6, 12, 18, 24, 36]:
        result[f"factor_ret_{window}"] = _group_transform(result, "close", lambda s, w=window: s.pct_change(w))
    result["factor_reverse_1"] = -result["factor_ret_1"]
    result["factor_reverse_3"] = -result["factor_ret_3"]

    for window in [6, 12, 24, 36]:
        result[f"factor_volatility_{window}"] = _rolling_by_session(result, "ret_1", window, "std")

    prev_close = result.groupby("session_date")["close"].shift(1)
    tr = pd.concat(
        [
            result["high"] - result["low"],
            (result["high"] - prev_close).abs(),
            (result["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    result["true_range"] = tr
    for window in [6, 12]:
        result[f"factor_atr_{window}"] = _safe_div(
            _group_transform(result.assign(true_range=tr), "true_range", lambda s, w=window: s.rolling(w, min_periods=max(3, w // 2)).mean()),
            result["close"],
        )

    for window in [6, 12, 24, 36]:
        hh = _group_transform(result, "high", lambda s, w=window: s.rolling(w, min_periods=max(3, w // 2)).max())
        ll = _group_transform(result, "low", lambda s, w=window: s.rolling(w, min_periods=max(3, w // 2)).min())
        result[f"factor_close_pos_{window}"] = _safe_div(result["close"] - ll, hh - ll)

    for window in [12, 24, 36]:
        hh = _group_transform(result, "high", lambda s, w=window: s.rolling(w, min_periods=max(3, w // 2)).max().shift(1))
        ll = _group_transform(result, "low", lambda s, w=window: s.rolling(w, min_periods=max(3, w // 2)).min().shift(1))
        result[f"factor_breakout_{window}"] = _safe_div(result["close"] - hh, hh - ll).clip(-5, 5)

    ma_6 = _group_transform(result, "close", lambda s: s.rolling(6, min_periods=3).mean())
    ma_12 = _group_transform(result, "close", lambda s: s.rolling(12, min_periods=6).mean())
    ma_18 = _group_transform(result, "close", lambda s: s.rolling(18, min_periods=9).mean())
    ma_24 = _group_transform(result, "close", lambda s: s.rolling(24, min_periods=12).mean())
    result["factor_ma_slope_6_18"] = _safe_div(ma_6 - ma_18, result["close"])
    result["factor_ma_slope_12_24"] = _safe_div(ma_12 - ma_24, result["close"])
    result["factor_ma_gap_6_18"] = _safe_div(ma_6, ma_18) - 1
    result["day_open"] = result.groupby("session_date")["open"].transform("first")
    result["factor_cum_ret"] = _safe_div(result["close"], result["day_open"]) - 1

    vol_cumsum = result.groupby("session_date")["volume"].cumsum()
    pxv_cumsum = (result["close"] * result["volume"]).groupby(result["session_date"]).cumsum()
    intraday_vwap = _safe_div(pxv_cumsum, vol_cumsum)
    result["intraday_vwap"] = intraday_vwap
    result["factor_vwap_deviation"] = _safe_div(result["close"] - intraday_vwap, intraday_vwap)
    result["factor_intraday_vwap_slope"] = _group_transform(
        result.assign(intraday_vwap=intraday_vwap),
        "intraday_vwap",
        lambda s: s.pct_change(3),
    )
    opening = result[result.groupby("session_date").cumcount() < 6]
    opening_high = opening.groupby("session_date")["high"].max()
    opening_low = opening.groupby("session_date")["low"].min()
    result["opening_range_high"] = result["session_date"].map(opening_high)
    result["opening_range_low"] = result["session_date"].map(opening_low)
    opening_width = (result["opening_range_high"] - result["opening_range_low"]).replace(0, np.nan)
    result["factor_opening_range_width"] = _safe_div(opening_width, result["day_open"])
    result["factor_opening_range_position"] = _safe_div(result["close"] - result["opening_range_low"], opening_width)
    result["factor_opening_range_break_up"] = _safe_div(result["close"] - result["opening_range_high"], opening_width)
    result["factor_opening_range_break_down"] = _safe_div(result["opening_range_low"] - result["close"], opening_width)

    vol_mean_12 = _group_transform(result, "volume", lambda s: s.rolling(12, min_periods=6).mean())
    vol_std_12 = _group_transform(result, "volume", lambda s: s.rolling(12, min_periods=6).std())
    vol_med_12 = _group_transform(result, "volume", lambda s: s.rolling(12, min_periods=6).median())
    result["factor_volume_z_12"] = _safe_div(result["volume"] - vol_mean_12, vol_std_12).clip(-5, 5)
    result["factor_volume_ratio_12"] = _safe_div(result["volume"], vol_med_12)
    if "amount" in result.columns:
        amt_med_12 = _group_transform(result, "amount", lambda s: s.rolling(12, min_periods=6).median())
        result["factor_amount_ratio_12"] = _safe_div(result["amount"], amt_med_12)
    else:
        result["factor_amount_ratio_12"] = result["factor_volume_ratio_12"]

    if "open_interest" in result.columns:
        for window in [1, 3, 6, 12]:
            result[f"factor_oi_change_{window}"] = _group_transform(result, "open_interest", lambda s, w=window: s.pct_change(w))
    else:
        for window in [1, 3, 6, 12]:
            result[f"factor_oi_change_{window}"] = np.nan
    result["factor_price_oi_confirm_12"] = np.sign(result["factor_ret_12"]) * result["factor_oi_change_12"]

    result["factor_amihud_12"] = _safe_div(
        result["ret_1"].abs().rolling(12, min_periods=6).mean(),
        result["amount"].replace(0, np.nan).rolling(12, min_periods=6).mean() if "amount" in result.columns else result["volume"].replace(0, np.nan).rolling(12, min_periods=6).mean(),
    )

    delta = result.groupby("session_date")["close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    for window in [6, 12]:
        avg_gain = gain.groupby(result["session_date"]).transform(lambda s, w=window: s.rolling(w, min_periods=max(3, w // 2)).mean())
        avg_loss = loss.groupby(result["session_date"]).transform(lambda s, w=window: s.rolling(w, min_periods=max(3, w // 2)).mean())
        rs = _safe_div(avg_gain, avg_loss)
        result[f"factor_rsi_{window}"] = 100 - 100 / (1 + rs)

    ema_12 = _ema_by_session(result, "close", 12)
    ema_26 = _ema_by_session(result, "close", 26)
    macd = ema_12 - ema_26
    signal = macd.groupby(result["session_date"]).transform(lambda s: s.ewm(span=9, adjust=False, min_periods=4).mean())
    result["factor_macd"] = _safe_div(macd, result["close"])
    result["factor_macd_hist"] = _safe_div(macd - signal, result["close"])

    ma_20 = _group_transform(result, "close", lambda s: s.rolling(20, min_periods=10).mean())
    std_20 = _group_transform(result, "close", lambda s: s.rolling(20, min_periods=10).std())
    result["factor_boll_z_20"] = _safe_div(result["close"] - ma_20, std_20)

    candle_range = (result["high"] - result["low"]).replace(0, np.nan)
    result["factor_range_1"] = _safe_div(candle_range, result["close"])
    result["factor_upper_shadow"] = _safe_div(result["high"] - result[["open", "close"]].max(axis=1), candle_range)
    result["factor_lower_shadow"] = _safe_div(result[["open", "close"]].min(axis=1) - result["low"], candle_range)
    result["factor_body_strength"] = _safe_div(result["close"] - result["open"], candle_range)

    result["factor_volume_confirm"] = np.sign(result["factor_ret_3"]) * result["factor_volume_ratio_12"]
    result["factor_mom_voladj"] = _safe_div(result["factor_ret_3"], result["factor_volatility_12"]).clip(-5, 5)
    for window in [12, 24, 36]:
        path = result.groupby("session_date")["ret_1"].transform(
            lambda s, w=window: s.abs().rolling(w, min_periods=max(3, w // 2)).sum()
        )
        eff = _safe_div(result[f"factor_ret_{window}"].abs(), path)
        result[f"factor_trend_eff_{window}"] = np.sign(result[f"factor_ret_{window}"]) * eff
    vol_med_24 = result.groupby("session_date")["factor_volatility_24"].transform(
        lambda s: s.rolling(24, min_periods=12).median()
    )
    result["factor_trend_lowvol_24"] = _safe_div(result["factor_ret_24"], result["factor_volatility_24"])
    result["factor_vol_compress_break_24"] = result["factor_trend_lowvol_24"] * _safe_div(vol_med_24, result["factor_volatility_24"])
    result["factor_reversal_extreme_24"] = -(result["factor_close_pos_24"] - 0.5) * result["factor_volatility_24"]
    result["factor_vwap_trend_confirm_24"] = result["factor_ret_24"] * np.sign(result["factor_vwap_deviation"])
    result["factor_late_trend_eff_24"] = result["factor_trend_eff_24"] * (result.groupby("session_date").cumcount() >= 18).astype(float)

    result = result.copy()
    result["bar_index"] = result.groupby("session_date").cumcount() + 1
    result["time_of_day"] = result["datetime"].dt.time
    morning_mask = result["datetime"].dt.strftime("%H:%M") <= "11:30"
    afternoon_mask = result["datetime"].dt.strftime("%H:%M") >= "13:00"
    morning_close = result["close"].where(morning_mask)
    afternoon_close = result["close"].where(afternoon_mask)
    morning_start = morning_close.groupby(result["session_date"]).transform("first")
    afternoon_start = afternoon_close.groupby(result["session_date"]).transform("first")
    result["factor_mmt_am"] = _safe_div(morning_close, morning_start) - 1
    result["factor_mmt_am"] = result.groupby("session_date")["factor_mmt_am"].ffill()
    result["factor_mmt_pm"] = _safe_div(afternoon_close, afternoon_start) - 1
    result["factor_mmt_am_pm_diff"] = result["factor_mmt_am"] - result["factor_mmt_pm"]
    result["factor_mmt_last30"] = result["factor_ret_6"]

    result["factor_qrs_beta_24"] = _rolling_beta_pair_by_session(result, "high", "low", 24)
    qrs_corr = _rolling_corr_pair_by_session(result, "high", "low", 24)
    result["factor_qrs_r2_24"] = qrs_corr.pow(2)
    result["factor_qrs_beta_r2_24"] = result["factor_qrs_beta_24"] * result["factor_qrs_r2_24"]

    weighted_ret = result["ret_1"] * result["factor_volume_ratio_12"]
    result["weighted_ret"] = weighted_ret
    result["pos_weighted_ret"] = weighted_ret.where(result["ret_1"] > 0, 0.0)
    result["neg_weighted_ret"] = weighted_ret.where(result["ret_1"] < 0, 0.0)
    result["factor_top_volume_ret_20"] = _group_transform(
        result, "weighted_ret", lambda s: s.rolling(20, min_periods=10).mean()
    )
    result["factor_pos_volume_ret_20"] = _group_transform(
        result, "pos_weighted_ret", lambda s: s.rolling(20, min_periods=10).mean()
    )
    result["factor_neg_volume_ret_20"] = _group_transform(
        result, "neg_weighted_ret", lambda s: s.rolling(20, min_periods=10).mean()
    )

    result["up_ret_1"] = result["ret_1"].where(result["ret_1"] > 0, 0.0)
    result["down_ret_1"] = result["ret_1"].where(result["ret_1"] < 0, 0.0)
    result["factor_up_vol_24"] = _group_transform(result, "up_ret_1", lambda s: s.rolling(24, min_periods=12).std())
    result["factor_down_vol_24"] = _group_transform(result, "down_ret_1", lambda s: s.rolling(24, min_periods=12).std())
    result["factor_up_down_vol_ratio_24"] = _safe_div(result["factor_up_vol_24"], result["factor_down_vol_24"])

    result["factor_shape_skew_24"] = _group_transform(result, "ret_1", lambda s: s.rolling(24, min_periods=12).skew())
    result["factor_shape_kurt_24"] = _group_transform(result, "ret_1", lambda s: s.rolling(24, min_periods=12).kurt())
    result["factor_shape_skew_kurt_ratio_24"] = _safe_div(result["factor_shape_skew_24"], result["factor_shape_kurt_24"].abs())

    result["volume_change"] = result.groupby("session_date")["volume"].pct_change()
    result["lag_volume"] = result.groupby("session_date")["volume"].shift(1)
    result["factor_corr_ret_volume_24"] = _rolling_corr_pair_by_session(result, "ret_1", "volume", 24)
    result["factor_corr_ret_volchg_24"] = _rolling_corr_pair_by_session(result, "ret_1", "volume_change", 24)
    result["factor_corr_price_volume_24"] = _rolling_corr_pair_by_session(result, "close", "volume", 24)
    result["factor_corr_price_lag_volume_24"] = _rolling_corr_pair_by_session(result, "close", "lag_volume", 24)

    pos_flow = (result["ret_1"].clip(lower=0) * result["volume"]).fillna(0.0)
    neg_flow = ((-result["ret_1"].clip(upper=0)) * result["volume"]).fillna(0.0)
    result["pos_flow"] = pos_flow
    result["neg_flow"] = neg_flow
    rolling_volume_24 = _group_transform(result, "volume", lambda s: s.rolling(24, min_periods=12).sum())
    result["factor_chip_pos_pressure_24"] = _safe_div(
        _group_transform(result, "pos_flow", lambda s: s.rolling(24, min_periods=12).sum()),
        rolling_volume_24,
    )
    result["factor_chip_neg_pressure_24"] = _safe_div(
        _group_transform(result, "neg_flow", lambda s: s.rolling(24, min_periods=12).sum()),
        rolling_volume_24,
    )
    result["factor_chip_pressure_diff_24"] = result["factor_chip_pos_pressure_24"] - result["factor_chip_neg_pressure_24"]

    head_volume = result["volume"].where(result["bar_index"] <= 3, 0.0).groupby(result["session_date"]).cumsum()
    tail_volume = result.groupby("session_date")["volume"].transform(lambda s: s.rolling(6, min_periods=3).sum())
    cumulative_volume = result.groupby("session_date")["volume"].cumsum()
    result["factor_head_volume_share"] = _safe_div(head_volume, cumulative_volume)
    result["factor_tail_volume_share"] = _safe_div(tail_volume, cumulative_volume)

    for col in WIDE_FACTOR_COLUMNS:
        if col not in result.columns:
            result[col] = np.nan
        result[col] = result[col].replace([np.inf, -np.inf], np.nan)
    return result


def normalize_factors(df, factors, method="rolling_zscore", window=48):
    result = ensure_session_date(df).copy()
    if "time_bucket" not in result.columns:
        result["time_bucket"] = result["datetime"].dt.strftime("%H:%M")
    for factor in factors:
        if method == "rank":
            ranks = result.groupby("session_date")[factor].rank(pct=True)
            result[f"z_{factor}"] = (ranks - 0.5) * 2
        elif method == "global_zscore":
            std = result[factor].std()
            result[f"z_{factor}"] = (result[factor] - result[factor].mean()) / std if std else np.nan
        else:
            mean = _group_transform(result, factor, lambda s: s.rolling(window, min_periods=12).mean())
            std = _group_transform(result, factor, lambda s: s.rolling(window, min_periods=12).std())
            result[f"z_{factor}"] = _safe_div(result[factor] - mean, std).clip(-5, 5)
    return result


def neutralize_factors(df, factors, source_prefix="z_", output_prefix="neu_"):
    result = ensure_session_date(df).copy()
    if "time_bucket" not in result.columns:
        result["time_bucket"] = result["datetime"].dt.strftime("%H:%M")
    for factor in factors:
        src = f"{source_prefix}{factor}" if f"{source_prefix}{factor}" in result.columns else factor
        bucket_mean = result.groupby("time_bucket")[src].transform("mean")
        bucket_std = result.groupby("time_bucket")[src].transform("std").replace(0, np.nan)
        result[f"{output_prefix}{factor}"] = ((result[src] - bucket_mean) / bucket_std).clip(-5, 5)
    return result


def compute_daily_factor_ic(df, factor, return_col):
    valid = ensure_session_date(df)[["session_date", factor, return_col]].replace([np.inf, -np.inf], np.nan).dropna()
    if valid.empty:
        return pd.DataFrame(columns=["session_date", "factor", "return_col", "ic", "rank_ic", "n_obs"])

    n_obs = valid.groupby("session_date").size().rename("n_obs")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ic = valid.groupby("session_date")[[factor, return_col]].corr().iloc[0::2, -1]
        ic.index = ic.index.droplevel(1)

        ranked = valid.copy()
        ranked["_factor_rank"] = ranked.groupby("session_date")[factor].rank(method="average")
        ranked["_return_rank"] = ranked.groupby("session_date")[return_col].rank(method="average")
        rank_ic = ranked.groupby("session_date")[["_factor_rank", "_return_rank"]].corr().iloc[0::2, -1]
        rank_ic.index = rank_ic.index.droplevel(1)

    result = pd.concat([ic.rename("ic"), rank_ic.rename("rank_ic"), n_obs], axis=1).reset_index()
    result = result[result["n_obs"] >= 5]
    result.insert(1, "factor", factor)
    result.insert(2, "return_col", return_col)
    return result


def compute_factor_ic_summary(df, factors, horizons=(1, 2, 3), prefix=""):
    rows = []
    for factor in factors:
        source = f"{prefix}{factor}" if prefix and f"{prefix}{factor}" in df.columns else factor
        for horizon in horizons:
            ret_col = f"future_ret_{horizon}"
            daily = compute_daily_factor_ic(df, source, ret_col)
            valid = df[[source, ret_col]].replace([np.inf, -np.inf], np.nan).dropna()
            rank_std = daily["rank_ic"].std(ddof=1)
            ic_std = daily["ic"].std(ddof=1)
            rows.append(
                {
                    "factor": factor,
                    "source_column": source,
                    "horizon": horizon,
                    "ic": pearson_corr(valid[source], valid[ret_col]),
                    "rank_ic": spearman_corr(valid[source], valid[ret_col]),
                    "mean_daily_ic": daily["ic"].mean(),
                    "mean_daily_rank_ic": daily["rank_ic"].mean(),
                    "icir": daily["ic"].mean() / ic_std if ic_std and not np.isnan(ic_std) else np.nan,
                    "rank_icir": daily["rank_ic"].mean() / rank_std if rank_std and not np.isnan(rank_std) else np.nan,
                    "rank_ic_win_rate": (daily["rank_ic"] > 0).mean(),
                    "n_obs": len(valid),
                    "n_days": daily["session_date"].nunique() if not daily.empty else 0,
                }
            )
    return pd.DataFrame(rows)


def compute_single_factor_signal_returns(df, factor, return_col, quantiles=5):
    valid = ensure_session_date(df)[["session_date", "datetime", factor, return_col]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    rows = []
    for session_date, group in valid.groupby("session_date"):
        if len(group) < quantiles:
            continue
        try:
            q = pd.qcut(group[factor], quantiles, labels=False, duplicates="drop") + 1
        except ValueError:
            continue
        tmp = group.copy()
        tmp["quantile"] = q
        if tmp["quantile"].nunique() < 2:
            continue
        lo = tmp.loc[tmp["quantile"] == tmp["quantile"].min(), return_col].mean()
        hi = tmp.loc[tmp["quantile"] == tmp["quantile"].max(), return_col].mean()
        benchmark = tmp[return_col].mean()
        high_count = int((tmp["quantile"] == tmp["quantile"].max()).sum())
        low_count = int((tmp["quantile"] == tmp["quantile"].min()).sum())
        rows.append(
            {
                "session_date": session_date,
                "factor": factor,
                "low_quantile_return": lo,
                "high_quantile_return": hi,
                "long_short_return": hi - lo,
                "long_excess_return": hi - benchmark,
                "benchmark_return": benchmark,
                "turnover_rate": (high_count + low_count) / len(tmp),
                "high_count": high_count,
                "low_count": low_count,
            }
        )
    result = pd.DataFrame(rows)
    if not result.empty:
        result["cum_long_short_return"] = result["long_short_return"].fillna(0).cumsum()
        result["cum_long_excess_return"] = result["long_excess_return"].fillna(0).cumsum()
    return result


def summarize_single_factor_returns(df, factors, return_col, quantiles=5):
    rows = []
    for factor in factors:
        daily = compute_single_factor_signal_returns(df, factor, return_col, quantiles=quantiles)
        if daily.empty:
            rows.append({"factor": factor, "mean_long_short_return": np.nan, "return_ir": np.nan, "positive_day_rate": np.nan, "n_days": 0})
            continue
        std = daily["long_short_return"].std(ddof=1)
        rows.append(
            {
                "factor": factor,
                "mean_long_short_return": daily["long_short_return"].mean(),
                "return_ir": daily["long_short_return"].mean() / std if std and not np.isnan(std) else np.nan,
                "positive_day_rate": (daily["long_short_return"] > 0).mean(),
                "n_days": len(daily),
                "final_cum_long_short_return": daily["cum_long_short_return"].iloc[-1],
            }
        )
    return pd.DataFrame(rows)


def _annualized_return(daily_returns, periods_per_year):
    if len(daily_returns) == 0:
        return np.nan
    return daily_returns.mean() * periods_per_year


def _annualized_sharpe(daily_returns, periods_per_year):
    if len(daily_returns) < 2:
        return np.nan
    std = daily_returns.std(ddof=1)
    return daily_returns.mean() / std * np.sqrt(periods_per_year) if std and not np.isnan(std) else np.nan


def _max_drawdown_from_returns(daily_returns):
    if len(daily_returns) == 0:
        return np.nan
    curve = daily_returns.fillna(0).cumsum()
    return (curve - curve.cummax()).min()


def compute_factor_performance_metrics(df, factors, return_col, quantiles=5, periods_per_year=252):
    rows = []
    for factor in factors:
        daily_ic = compute_daily_factor_ic(df, factor, return_col)
        valid = df[[factor, return_col]].replace([np.inf, -np.inf], np.nan).dropna()
        pooled_ic = pearson_corr(valid[factor], valid[return_col]) if not valid.empty else np.nan
        pooled_rank_ic = spearman_corr(valid[factor], valid[return_col]) if not valid.empty else np.nan
        rank_std = daily_ic["rank_ic"].std(ddof=1) if not daily_ic.empty else np.nan
        daily_returns = compute_single_factor_signal_returns(df, factor, return_col, quantiles=quantiles)
        if daily_returns.empty:
            rows.append(
                {
                    "factor": factor,
                    "pooled_ic": pooled_ic,
                    "pooled_rank_ic": pooled_rank_ic,
                    "ic_mean": daily_ic["rank_ic"].mean() if not daily_ic.empty else np.nan,
                    "icir": np.nan,
                    "long_short_annual_return": np.nan,
                    "long_short_sharpe": np.nan,
                    "long_excess_annual_return": np.nan,
                    "long_excess_sharpe": np.nan,
                    "long_excess_max_drawdown": np.nan,
                    "long_excess_win_rate": np.nan,
                    "turnover_rate": np.nan,
                    "n_days": 0,
                }
            )
            continue
        long_short = daily_returns["long_short_return"].replace([np.inf, -np.inf], np.nan).dropna()
        long_excess = daily_returns["long_excess_return"].replace([np.inf, -np.inf], np.nan).dropna()
        rows.append(
            {
                "factor": factor,
                "pooled_ic": pooled_ic,
                "pooled_rank_ic": pooled_rank_ic,
                "ic_mean": daily_ic["rank_ic"].mean() if not daily_ic.empty else np.nan,
                "icir": daily_ic["rank_ic"].mean() / rank_std if rank_std and not np.isnan(rank_std) else np.nan,
                "long_short_annual_return": _annualized_return(long_short, periods_per_year),
                "long_short_sharpe": _annualized_sharpe(long_short, periods_per_year),
                "long_excess_annual_return": _annualized_return(long_excess, periods_per_year),
                "long_excess_sharpe": _annualized_sharpe(long_excess, periods_per_year),
                "long_excess_max_drawdown": _max_drawdown_from_returns(long_excess),
                "long_excess_win_rate": (long_excess > 0).mean() if len(long_excess) else np.nan,
                "turnover_rate": daily_returns["turnover_rate"].mean(),
                "n_days": len(daily_returns),
            }
        )
    return pd.DataFrame(rows)


def select_candidate_factors(ic_summary, return_summary, corr, horizon=2, max_factors=6, corr_limit=0.85):
    score = ic_summary[ic_summary["horizon"] == horizon].merge(return_summary, on="factor", how="left")
    direction_source = score["mean_long_short_return"].where(score["mean_long_short_return"].notna(), score["rank_ic"])
    score["direction"] = np.sign(direction_source).replace(0, np.nan).fillna(1.0)
    score["selection_score"] = (
        score["rank_ic"].fillna(0).abs()
        + score["mean_daily_rank_ic"].fillna(0).abs()
        + score["mean_long_short_return"].fillna(0).abs() * 100
    )
    score = score.sort_values("selection_score", ascending=False)
    selected = []
    for factor in score["factor"]:
        if not selected:
            selected.append(factor)
        else:
            max_corr = corr.loc[factor, selected].abs().max() if factor in corr.index else 0
            if pd.isna(max_corr) or max_corr <= corr_limit:
                selected.append(factor)
        if len(selected) >= max_factors:
            break
    return selected, score


def _svg_escape(value):
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def plot_bar_svg(values, path, title="", width=900, height=420):
    path = Path(path)
    items = [(str(k), float(v)) for k, v in values.items() if v is not None and not pd.isna(v)]
    if not items:
        items = [("empty", 0.0)]
    margin = 70
    plot_w = width - margin * 2
    plot_h = height - margin * 2
    max_abs = max(abs(v) for _, v in items) or 1.0
    zero_y = margin + plot_h / 2
    bar_w = plot_w / len(items) * 0.72
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-size="18" font-family="Arial">{_svg_escape(title)}</text>',
        f'<line x1="{margin}" y1="{zero_y:.2f}" x2="{width-margin}" y2="{zero_y:.2f}" stroke="#777" stroke-width="1"/>',
    ]
    for i, (label, value) in enumerate(items):
        x = margin + i * (plot_w / len(items)) + (plot_w / len(items) - bar_w) / 2
        bar_h = abs(value) / max_abs * (plot_h / 2 - 10)
        y = zero_y - bar_h if value >= 0 else zero_y
        color = "#2f7d32" if value >= 0 else "#b23a3a"
        parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{bar_h:.2f}" fill="{color}" opacity="0.82"/>')
        parts.append(f'<text x="{x + bar_w/2:.2f}" y="{height-38}" text-anchor="end" transform="rotate(-35 {x + bar_w/2:.2f},{height-38})" font-size="10" font-family="Arial">{_svg_escape(label)}</text>')
        parts.append(f'<text x="{x + bar_w/2:.2f}" y="{y - 4 if value >= 0 else y + bar_h + 13:.2f}" text-anchor="middle" font-size="10" font-family="Arial">{value:.4g}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def plot_line_svg(series_map, path, title="", width=900, height=420):
    path = Path(path)
    cleaned = {}
    for name, values in series_map.items():
        vals = [float(v) for v in values if v is not None and not pd.isna(v)]
        if vals:
            cleaned[str(name)] = vals
    if not cleaned:
        cleaned = {"empty": [0.0]}
    margin = 60
    plot_w = width - margin * 2
    plot_h = height - margin * 2
    all_values = [v for vals in cleaned.values() for v in vals]
    y_min, y_max = min(all_values), max(all_values)
    if y_min == y_max:
        y_min -= 1
        y_max += 1
    colors = ["#285c8f", "#b66b00", "#2f7d32", "#8b3fa8", "#b23a3a", "#008c8c"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-size="18" font-family="Arial">{_svg_escape(title)}</text>',
        f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#888"/>',
        f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#888"/>',
    ]
    for idx, (name, vals) in enumerate(cleaned.items()):
        if len(vals) == 1:
            xs = [margin]
        else:
            xs = [margin + i * plot_w / (len(vals) - 1) for i in range(len(vals))]
        ys = [height - margin - (v - y_min) / (y_max - y_min) * plot_h for v in vals]
        points = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))
        color = colors[idx % len(colors)]
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{width-margin-150}" y="{margin + 18 * idx}" font-size="12" font-family="Arial" fill="{color}">{_svg_escape(name)}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def plot_heatmap_svg(matrix, path, title="", width=900, cell=42):
    path = Path(path)
    matrix = matrix.copy()
    labels = list(matrix.index)
    n = len(labels)
    left = 210
    top = 70
    height = top + n * cell + 80
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-size="18" font-family="Arial">{_svg_escape(title)}</text>',
    ]
    for i, row in enumerate(labels):
        parts.append(f'<text x="{left-8}" y="{top+i*cell+cell*0.62:.2f}" text-anchor="end" font-size="10" font-family="Arial">{_svg_escape(row.replace("factor_", ""))}</text>')
        for j, col in enumerate(labels):
            val = matrix.loc[row, col]
            val = 0.0 if pd.isna(val) else float(val)
            intensity = int(255 - min(abs(val), 1.0) * 155)
            color = f"rgb({intensity},{intensity},255)" if val >= 0 else f"rgb(255,{intensity},{intensity})"
            x = left + j * cell
            y = top + i * cell
            parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{color}" stroke="#fff"/>')
            if n <= 18:
                parts.append(f'<text x="{x+cell/2}" y="{y+cell*0.58:.2f}" text-anchor="middle" font-size="8" font-family="Arial">{val:.2f}</text>')
    for j, col in enumerate(labels):
        x = left + j * cell + cell / 2
        parts.append(f'<text x="{x:.2f}" y="{top+n*cell+12}" text-anchor="end" transform="rotate(-55 {x:.2f},{top+n*cell+12})" font-size="10" font-family="Arial">{_svg_escape(col.replace("factor_", ""))}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")
