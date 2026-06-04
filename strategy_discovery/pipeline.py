from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
import yaml

from im_strategy.research import (
    WIDE_FACTOR_COLUMNS,
    add_forward_returns,
    build_cost_aware_equity_curve,
    compute_wide_factor_library,
)


DEFAULT_CONFIG = {
    "data": {
        "one_min_path": "data/jq_im_1m.csv",
        "five_min_path": "data/jq_im_5m.csv",
        "holdout_start": "2026-01-01",
    },
    "output": {
        "results_dir": "strategy_discovery/results",
        "reports_dir": "strategy_discovery/reports",
    },
    "walk_forward": {"train_days": 120, "validation_days": 20},
    "model": {"alpha": 10.0, "horizon": 6},
    "search": {
        "thresholds": [0.4, 0.5, 0.6, 0.75, 1.0],
        "min_entry_bars": [1, 7, 13, 19],
        "stop_loss_pct": [0.004, 0.006, 0.008, 0.01],
        "trailing_stop_pct": [0.01, 0.012, 0.016, 0.02],
    },
    "selection": {
        "min_avg_trades_per_day": 1.0,
        "max_avg_trades_per_day": 6.0,
        "min_profit_loss_ratio": 1.0,
        "max_drawdown_floor": -350000.0,
    },
    "backtest": {
        "force_exit_time": "14:55",
        "no_entry_after": "14:45",
        "multiplier": 200,
        "commission_rate": 0.000023,
        "slippage_points": 0.4,
        "quantity": 1,
    },
}


@dataclass
class WalkForwardSplit:
    train_index: pd.Index
    validation_index: pd.Index
    train_start: object
    train_end: object
    validation_start: object
    validation_end: object


@dataclass
class RidgeRanker:
    feature_columns: list
    mean: pd.Series
    std: pd.Series
    coef: np.ndarray
    intercept: float


@dataclass
class CandidateResult:
    trades: pd.DataFrame
    metrics: pd.Series


def deep_update(base, override):
    result = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path):
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return deep_update(DEFAULT_CONFIG, raw)


def load_bars(path):
    df = pd.read_csv(path)
    if "datetime" not in df.columns:
        raise ValueError(f"{path} must contain a datetime column")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    df["session_date"] = df["datetime"].dt.date
    for col in ["open", "high", "low", "close", "volume", "amount", "open_interest"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _safe_div(numerator, denominator):
    denominator = denominator.replace(0, np.nan) if isinstance(denominator, pd.Series) else denominator
    return numerator / denominator


def _by_session(df, column, func):
    return df.groupby("session_date", group_keys=False)[column].transform(func)


def _rolling_corr(df, left, right, window):
    parts = []
    for _, group in df.groupby("session_date", sort=False):
        corr = group[left].rolling(window, min_periods=max(3, window // 2)).corr(group[right])
        parts.append(corr)
    if not parts:
        return pd.Series(index=df.index, dtype=float)
    return pd.concat(parts).sort_index()


def build_minute_features(one_min):
    result = load_bars(one_min) if not isinstance(one_min, pd.DataFrame) else one_min.copy()
    result["datetime"] = pd.to_datetime(result["datetime"])
    if "session_date" not in result.columns:
        result["session_date"] = result["datetime"].dt.date
    result = result.sort_values("datetime").reset_index(drop=True)
    result["bar_index_1m"] = result.groupby("session_date").cumcount() + 1
    result["ret_1m"] = result.groupby("session_date")["close"].pct_change()

    result["m1_ret_3"] = result.groupby("session_date")["close"].pct_change(2)
    result["m1_ret_5"] = result.groupby("session_date")["close"].pct_change(4)
    result["m1_ret_15"] = result.groupby("session_date")["close"].pct_change(14)
    result["m1_volatility_5"] = _by_session(result, "ret_1m", lambda s: s.rolling(5, min_periods=3).std())
    result["m1_volatility_15"] = _by_session(result, "ret_1m", lambda s: s.rolling(15, min_periods=8).std())

    volume_mean = _by_session(result, "volume", lambda s: s.rolling(20, min_periods=8).mean())
    volume_std = _by_session(result, "volume", lambda s: s.rolling(20, min_periods=8).std())
    result["m1_volume_z_20"] = _safe_div(result["volume"] - volume_mean, volume_std).clip(-5, 5)

    cumulative_volume = result.groupby("session_date")["volume"].cumsum()
    cumulative_amount = (result["close"] * result["volume"]).groupby(result["session_date"]).cumsum()
    intraday_vwap = _safe_div(cumulative_amount, cumulative_volume)
    result["m1_vwap_deviation"] = _safe_div(result["close"] - intraday_vwap, intraday_vwap)
    result["m1_vwap_slope_5"] = intraday_vwap.groupby(result["session_date"]).pct_change(5)

    up_flow = result["ret_1m"].clip(lower=0).fillna(0) * result["volume"]
    down_flow = (-result["ret_1m"].clip(upper=0).fillna(0)) * result["volume"]
    result["up_flow"] = up_flow
    result["down_flow"] = down_flow
    up_pressure = _by_session(result, "up_flow", lambda s: s.rolling(15, min_periods=8).sum())
    down_pressure = _by_session(result, "down_flow", lambda s: s.rolling(15, min_periods=8).sum())
    total_pressure = up_pressure + down_pressure
    result["m1_up_pressure_15"] = _safe_div(up_pressure, total_pressure)
    result["m1_down_pressure_15"] = _safe_div(down_pressure, total_pressure)
    result["m1_pressure_diff_15"] = result["m1_up_pressure_15"] - result["m1_down_pressure_15"]

    rolling_high = _by_session(result, "high", lambda s: s.rolling(5, min_periods=3).max())
    rolling_low = _by_session(result, "low", lambda s: s.rolling(5, min_periods=3).min())
    result["m1_range_5"] = _safe_div(rolling_high - rolling_low, result["close"])
    day_open = result.groupby("session_date")["open"].transform("first")
    result["m1_open_impact"] = result["close"] / day_open - 1
    result["m1_tail_momentum"] = result["ret_1m"].where(result["bar_index_1m"] >= 210, 0.0).groupby(result["session_date"]).cumsum()
    result["m1_corr_ret_volume_15"] = _rolling_corr(result, "ret_1m", "volume", 15)

    feature_cols = [c for c in result.columns if c.startswith("m1_")]
    result[feature_cols] = result[feature_cols].replace([np.inf, -np.inf], np.nan)
    return result[["datetime", "session_date"] + feature_cols]


def align_minute_features_to_5m(five_min, minute_features):
    five = five_min.copy()
    five["datetime"] = pd.to_datetime(five["datetime"])
    if "session_date" not in five.columns:
        five["session_date"] = five["datetime"].dt.date
    minute = minute_features.copy()
    minute["datetime"] = pd.to_datetime(minute["datetime"])
    if "session_date" not in minute.columns:
        minute["session_date"] = minute["datetime"].dt.date

    aligned = pd.merge_asof(
        five.sort_values("datetime"),
        minute.sort_values("datetime"),
        on="datetime",
        direction="backward",
        suffixes=("", "_m1"),
    )
    feature_cols = [c for c in aligned.columns if c.startswith("m1_")]
    cross_session = aligned["session_date"] != aligned["session_date_m1"]
    if cross_session.any():
        aligned.loc[cross_session, feature_cols] = np.nan
    aligned = aligned.drop(columns=["session_date_m1"], errors="ignore")
    return aligned.sort_values("datetime").reset_index(drop=True)


def build_feature_table(one_min_path, five_min_path, horizons=(3, 6, 12)):
    one_min = load_bars(one_min_path)
    five_min = load_bars(five_min_path)
    minute_features = build_minute_features(one_min)
    five_factor = compute_wide_factor_library(five_min)
    aligned = align_minute_features_to_5m(five_factor, minute_features)
    return add_forward_returns(aligned, horizons=horizons)


def feature_columns(df):
    candidates = [c for c in df.columns if c.startswith("factor_") or c.startswith("m1_")]
    excluded = {"factor"}
    return [c for c in candidates if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]


def make_walk_forward_splits(df, train_days=120, validation_days=20, holdout_start="2026-01-01"):
    data = df.copy()
    if "session_date" not in data.columns:
        data["session_date"] = pd.to_datetime(data["datetime"]).dt.date
    holdout = pd.Timestamp(holdout_start).date()
    dates = sorted(d for d in data["session_date"].dropna().unique() if d < holdout)
    splits = []
    step = max(1, int(validation_days))
    total = int(train_days) + int(validation_days)
    for start in range(0, len(dates) - total + 1, step):
        train_dates = dates[start : start + int(train_days)]
        validation_dates = dates[start + int(train_days) : start + total]
        train_mask = data["session_date"].isin(train_dates)
        validation_mask = data["session_date"].isin(validation_dates)
        splits.append(
            WalkForwardSplit(
                train_index=data.index[train_mask],
                validation_index=data.index[validation_mask],
                train_start=train_dates[0],
                train_end=train_dates[-1],
                validation_start=validation_dates[0],
                validation_end=validation_dates[-1],
            )
        )
    return splits


def fit_ridge_ranker(x, y, alpha=10.0):
    x = x.copy().replace([np.inf, -np.inf], np.nan)
    y = pd.Series(y).replace([np.inf, -np.inf], np.nan)
    valid_y = y.notna()
    x = x.loc[valid_y]
    y = y.loc[valid_y]
    columns = list(x.columns)
    mean = x.mean()
    std = x.std(ddof=0).replace(0, np.nan)
    xz = ((x - mean) / std).fillna(0.0)
    y_center = y - y.mean()
    matrix = xz.to_numpy(dtype=float)
    target = y_center.to_numpy(dtype=float)
    penalty = float(alpha) * np.eye(matrix.shape[1])
    coef = np.linalg.pinv(matrix.T @ matrix + penalty) @ matrix.T @ target
    return RidgeRanker(columns, mean, std, coef, float(y.mean()))


def score_with_ranker(model, x):
    x = x.reindex(columns=model.feature_columns).replace([np.inf, -np.inf], np.nan)
    xz = ((x - model.mean) / model.std).fillna(0.0)
    return model.intercept + xz.to_numpy(dtype=float) @ model.coef


def _standardize_score(train_scores, target_scores):
    train_scores = pd.Series(train_scores).replace([np.inf, -np.inf], np.nan)
    target_scores = pd.Series(target_scores).replace([np.inf, -np.inf], np.nan)
    scale = train_scores.std(ddof=0)
    center = train_scores.mean()
    if not scale or np.isnan(scale):
        scale = target_scores.std(ddof=0)
        center = target_scores.mean()
    if not scale or np.isnan(scale):
        return pd.Series(0.0, index=target_scores.index)
    return ((target_scores - center) / scale).clip(-5, 5)


def build_walk_forward_predictions(df, features, horizon=6, alpha=10.0, train_days=120, validation_days=20, holdout_start="2026-01-01"):
    predictions = []
    splits = make_walk_forward_splits(df, train_days=train_days, validation_days=validation_days, holdout_start=holdout_start)
    target_col = f"future_ret_{horizon}"
    for split_id, split in enumerate(splits, start=1):
        train = df.loc[split.train_index]
        validation = df.loc[split.validation_index]
        model = fit_ridge_ranker(train[features], train[target_col], alpha=alpha)
        train_raw = score_with_ranker(model, train[features])
        validation_raw = score_with_ranker(model, validation[features])
        scored = validation[["datetime", "session_date", "open", "high", "low", "close", "volume", target_col]].copy()
        scored["split_id"] = split_id
        scored["sample"] = "walk_forward"
        scored["ml_score_long"] = _standardize_score(train_raw, pd.Series(validation_raw, index=validation.index)).to_numpy()
        scored["ml_score_short"] = -scored["ml_score_long"]
        predictions.append(scored)

    holdout_start_date = pd.Timestamp(holdout_start).date()
    train_all = df[df["session_date"] < holdout_start_date]
    holdout = df[df["session_date"] >= holdout_start_date]
    if not train_all.empty and not holdout.empty:
        model = fit_ridge_ranker(train_all[features], train_all[target_col], alpha=alpha)
        train_raw = score_with_ranker(model, train_all[features])
        holdout_raw = score_with_ranker(model, holdout[features])
        scored = holdout[["datetime", "session_date", "open", "high", "low", "close", "volume", target_col]].copy()
        scored["split_id"] = 0
        scored["sample"] = "holdout"
        scored["ml_score_long"] = _standardize_score(train_raw, pd.Series(holdout_raw, index=holdout.index)).to_numpy()
        scored["ml_score_short"] = -scored["ml_score_long"]
        predictions.append(scored)

    if not predictions:
        return pd.DataFrame(
            columns=[
                "datetime",
                "session_date",
                "open",
                "high",
                "low",
                "close",
                "volume",
                target_col,
                "split_id",
                "sample",
                "ml_score_long",
                "ml_score_short",
            ]
        )
    return pd.concat(predictions, ignore_index=True)


def _combine_metrics(trades, trading_days):
    if trades.empty:
        return pd.Series(
            {
                "trade_count": 0,
                "trading_days": trading_days,
                "avg_trades_per_day": 0.0,
                "win_rate": np.nan,
                "avg_win": np.nan,
                "avg_loss": np.nan,
                "profit_loss_ratio": np.nan,
                "total_net_pnl": 0.0,
                "total_cost": 0.0,
                "max_drawdown": 0.0,
            }
        )
    wins = trades.loc[trades["net_pnl"] > 0, "net_pnl"]
    losses = trades.loc[trades["net_pnl"] < 0, "net_pnl"]
    avg_win = wins.mean() if len(wins) else np.nan
    avg_loss = losses.mean() if len(losses) else np.nan
    curve = build_cost_aware_equity_curve(trades, initial_capital=1_000_000)
    return pd.Series(
        {
            "trade_count": len(trades),
            "trading_days": trading_days,
            "avg_trades_per_day": len(trades) / trading_days if trading_days else 0.0,
            "win_rate": (trades["net_pnl"] > 0).mean(),
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_loss_ratio": avg_win / abs(avg_loss) if avg_loss and not np.isnan(avg_loss) else np.nan,
            "total_net_pnl": trades["net_pnl"].sum(),
            "total_cost": trades["total_cost"].sum(),
            "max_drawdown": curve["drawdown"].min() if not curve.empty else 0.0,
        }
    )


def _run_fast_intraday_backtest(
    bars,
    signal_col,
    direction,
    stop_loss_pct,
    trailing_stop_pct,
    force_exit_time,
    no_entry_after,
    multiplier,
    commission_rate,
    slippage_points,
    quantity,
):
    if quantity != 1:
        raise ValueError("task requirement fixes each signal quantity at one lot")
    side = 1 if direction == "long" else -1
    force_exit = pd.to_datetime(force_exit_time).time()
    no_entry = pd.to_datetime(no_entry_after).time()
    position = None
    trades = []
    columns = ["datetime", "session_date", "high", "low", "close", signal_col]
    for row in bars[columns].itertuples(index=False):
        now = row.datetime
        now_time = now.time()
        high = float(row.high)
        low = float(row.low)
        close = float(row.close)
        signal = getattr(row, signal_col)
        if position is None:
            active = signal > 0 if direction == "long" else signal < 0
            if active and now_time < no_entry and now_time < force_exit:
                position = {
                    "entry_time": now,
                    "entry_price": close,
                    "best_price": high if direction == "long" else low,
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

        if now_time >= force_exit:
            exit_reason = "force_exit"
            exit_price = close

        if exit_reason:
            gross_points = (exit_price - position["entry_price"]) * side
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
                    "exit_time": pd.Timestamp.combine(now.date(), force_exit) if exit_reason == "force_exit" else now,
                    "entry_price": position["entry_price"],
                    "exit_price": exit_price,
                    "entry_reason": "signal",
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
    return pd.DataFrame(trades)


def evaluate_candidate_strategy(
    df,
    threshold=0.5,
    min_entry_bar=1,
    stop_loss_pct=0.006,
    trailing_stop_pct=0.016,
    backtest_config=None,
):
    cfg = deep_update(DEFAULT_CONFIG["backtest"], backtest_config or {})
    bars = df.copy().sort_values("datetime").reset_index(drop=True)
    if "session_date" not in bars.columns:
        bars["session_date"] = pd.to_datetime(bars["datetime"]).dt.date
    bars["bar_index"] = bars.groupby("session_date").cumcount() + 1
    allowed = bars["bar_index"] >= int(min_entry_bar)
    bars["long_signal"] = ((bars["ml_score_long"] >= float(threshold)) & allowed).astype(int)
    bars["short_signal"] = ((bars["ml_score_short"] >= float(threshold)) & allowed).astype(int) * -1

    common = {
        "stop_loss_pct": float(stop_loss_pct),
        "trailing_stop_pct": float(trailing_stop_pct),
        "force_exit_time": cfg["force_exit_time"],
        "no_entry_after": cfg["no_entry_after"],
        "multiplier": int(cfg["multiplier"]),
        "commission_rate": float(cfg["commission_rate"]),
        "slippage_points": float(cfg["slippage_points"]),
        "quantity": int(cfg["quantity"]),
    }
    long_trades = _run_fast_intraday_backtest(bars, "long_signal", "long", **common)
    short_trades = _run_fast_intraday_backtest(bars, "short_signal", "short", **common)
    trades = pd.concat([long_trades, short_trades], ignore_index=True)
    if not trades.empty:
        trades = trades.sort_values("exit_time").reset_index(drop=True)
    metrics = _combine_metrics(trades, bars["session_date"].nunique())
    return CandidateResult(trades=trades, metrics=metrics)


def passes_selection(metrics, selection_config):
    return (
        metrics["avg_trades_per_day"] >= float(selection_config["min_avg_trades_per_day"])
        and metrics["avg_trades_per_day"] <= float(selection_config["max_avg_trades_per_day"])
        and metrics["total_net_pnl"] > 0
        and (pd.notna(metrics["profit_loss_ratio"]) and metrics["profit_loss_ratio"] >= float(selection_config["min_profit_loss_ratio"]))
        and metrics["max_drawdown"] >= float(selection_config["max_drawdown_floor"])
    )


def search_strategies(predictions, config):
    wf = predictions[predictions["sample"] == "walk_forward"].copy()
    rows = []
    if wf.empty:
        return pd.DataFrame()
    for threshold in config["search"]["thresholds"]:
        for min_entry_bar in config["search"]["min_entry_bars"]:
            for stop_loss_pct in config["search"]["stop_loss_pct"]:
                for trailing_stop_pct in config["search"]["trailing_stop_pct"]:
                    result = evaluate_candidate_strategy(
                        wf,
                        threshold=threshold,
                        min_entry_bar=min_entry_bar,
                        stop_loss_pct=stop_loss_pct,
                        trailing_stop_pct=trailing_stop_pct,
                        backtest_config=config["backtest"],
                    )
                    metrics = result.metrics.to_dict()
                    passed = passes_selection(result.metrics, config["selection"])
                    objective = (
                        metrics["total_net_pnl"]
                        + 50000 * (metrics["profit_loss_ratio"] if pd.notna(metrics["profit_loss_ratio"]) else 0)
                        + 0.25 * metrics["max_drawdown"]
                        + (250000 if passed else 0)
                    )
                    rows.append(
                        {
                            "threshold": threshold,
                            "min_entry_bar": min_entry_bar,
                            "stop_loss_pct": stop_loss_pct,
                            "trailing_stop_pct": trailing_stop_pct,
                            "passed": passed,
                            "objective": objective,
                            **metrics,
                        }
                    )
    return pd.DataFrame(rows).sort_values(["passed", "objective"], ascending=[False, False]).reset_index(drop=True)


def evaluate_holdout(predictions, best_row, config):
    holdout = predictions[predictions["sample"] == "holdout"].copy()
    if holdout.empty or best_row is None:
        return CandidateResult(pd.DataFrame(), _combine_metrics(pd.DataFrame(), 0))
    return evaluate_candidate_strategy(
        holdout,
        threshold=best_row["threshold"],
        min_entry_bar=best_row["min_entry_bar"],
        stop_loss_pct=best_row["stop_loss_pct"],
        trailing_stop_pct=best_row["trailing_stop_pct"],
        backtest_config=config["backtest"],
    )


def markdown_table(df, max_rows=10):
    if df.empty:
        return "_No rows._"
    view = df.head(max_rows).copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda value: "" if pd.isna(value) else f"{value:.6g}")
    headers = list(view.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in view.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in headers) + " |")
    return "\n".join(lines)


def write_report(report_path, config, feature_count, top_table, best_strategy, holdout_result):
    lines = [
        "# IM 1m + ML Assisted Strategy Discovery",
        "",
        "## Data",
        f"- 1m path: `{config['data']['one_min_path']}`",
        f"- 5m path: `{config['data']['five_min_path']}`",
        f"- Holdout start: `{config['data']['holdout_start']}`",
        f"- Feature count: {feature_count}",
        "",
        "## Result",
    ]
    if best_strategy["status"] != "ok":
        lines.append("No strategy passed the configured selection gates.")
    else:
        lines.extend(
            [
                f"- Best threshold: {best_strategy['threshold']}",
                f"- Best min entry bar: {best_strategy['min_entry_bar']}",
                f"- Stop loss pct: {best_strategy['stop_loss_pct']}",
                f"- Trailing stop pct: {best_strategy['trailing_stop_pct']}",
                f"- Walk-forward net pnl: {best_strategy['walk_forward']['total_net_pnl']:.2f}",
                f"- Holdout net pnl: {holdout_result.metrics['total_net_pnl']:.2f}",
                f"- Holdout avg trades/day: {holdout_result.metrics['avg_trades_per_day']:.4f}",
            ]
        )
    lines.extend(["", "## Top Candidates", ""])
    if top_table.empty:
        lines.append("_No candidates were evaluated._")
    else:
        lines.append(markdown_table(top_table, max_rows=10))
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_discovery(config_path):
    config = load_config(config_path)
    results_dir = Path(config["output"]["results_dir"])
    reports_dir = Path(config["output"]["reports_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    horizon = int(config["model"]["horizon"])
    horizons = sorted(set([3, 6, 12, horizon]))
    features_df = build_feature_table(config["data"]["one_min_path"], config["data"]["five_min_path"], horizons=horizons)
    features = feature_columns(features_df)
    predictions = build_walk_forward_predictions(
        features_df,
        features,
        horizon=horizon,
        alpha=float(config["model"]["alpha"]),
        train_days=int(config["walk_forward"]["train_days"]),
        validation_days=int(config["walk_forward"]["validation_days"]),
        holdout_start=config["data"]["holdout_start"],
    )
    predictions.to_csv(results_dir / "walk_forward_predictions.csv", index=False, encoding="utf-8-sig")

    top_table = search_strategies(predictions, config)
    top_table.to_csv(results_dir / "top_strategies.csv", index=False, encoding="utf-8-sig")
    passed = top_table[top_table["passed"]] if not top_table.empty else pd.DataFrame()

    if passed.empty:
        best_strategy = {
            "status": "no_strategy_passed",
            "reason": "No strategy passed the configured selection gates.",
            "feature_count": len(features),
        }
        holdout_result = CandidateResult(pd.DataFrame(), _combine_metrics(pd.DataFrame(), 0))
    else:
        best = passed.iloc[0].to_dict()
        holdout_result = evaluate_holdout(predictions, best, config)
        best_strategy = {
            "status": "ok",
            "threshold": best["threshold"],
            "min_entry_bar": int(best["min_entry_bar"]),
            "stop_loss_pct": best["stop_loss_pct"],
            "trailing_stop_pct": best["trailing_stop_pct"],
            "feature_count": len(features),
            "walk_forward": {k: best[k] for k in ["trade_count", "avg_trades_per_day", "profit_loss_ratio", "total_net_pnl", "max_drawdown"]},
            "holdout": holdout_result.metrics.to_dict(),
        }
        holdout_result.trades.to_csv(results_dir / "holdout_trades.csv", index=False, encoding="utf-8-sig")

    (results_dir / "best_strategy.json").write_text(json.dumps(best_strategy, indent=2, default=str), encoding="utf-8")
    write_report(reports_dir / "discovery_report.md", config, len(features), top_table, best_strategy, holdout_result)
    return {
        "candidate_count": int(len(top_table)),
        "passed_strategy_count": int(len(passed)),
        "feature_count": int(len(features)),
        "best_status": best_strategy["status"],
        "results_dir": str(results_dir),
        "reports_dir": str(reports_dir),
    }
