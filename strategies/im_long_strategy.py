# 导入函数库
from jqdata import *
import numpy as np
import pandas as pd
from datetime import time


def initialize(context):
    set_benchmark('000852.XSHG')
    set_option('use_real_price', True)
    log.info('IM intraday long trend strategy initialized')

    set_subportfolios([SubPortfolioConfig(cash=context.portfolio.starting_cash, type='index_futures')])
    set_order_cost(
        OrderCost(open_commission=0.000023, close_commission=0.000023, close_today_commission=0.000023),
        type='index_futures'
    )
    set_option('futures_margin_rate', 0.15)
    set_slippage(StepRelatedSlippage(2))

    g.trade_contract = None
    g.entry_price = None
    g.best_price = None
    g.stop_loss_pct = 0.006
    g.trailing_stop_pct = 0.016
    g.signal_threshold = 1.25

    run_daily(before_market_open, time='09:00', reference_security='IM8888.CCFX')
    run_daily(market_open, time='every_bar', reference_security='IM8888.CCFX')
    run_daily(after_market_close, time='15:30', reference_security='IM8888.CCFX')


def before_market_open(context):
    g.trade_contract = select_im_contract(context)
    g.entry_price = None
    g.best_price = None
    log.info('today trade contract: %s' % g.trade_contract)


def market_open(context):
    now_time = context.current_dt.time()
    if g.trade_contract is None:
        g.trade_contract = select_im_contract(context)

    if now_time >= time(14, 55):
        close_long(g.trade_contract)
        g.entry_price = None
        g.best_price = None
        return

    bars = get_recent_bars(g.trade_contract, 80)
    if bars is None or len(bars) < 42:
        return

    close = float(bars['close'].iloc[-1])
    high = float(bars['high'].iloc[-1])
    low = float(bars['low'].iloc[-1])

    if has_long_position(context, g.trade_contract):
        update_long_exit(g.trade_contract, close, high, low)
        return

    if now_time >= time(14, 45):
        return

    score = compute_trend_score(bars)
    if score is not None and score >= g.signal_threshold:
        order(g.trade_contract, 1, side='long')
        g.entry_price = close
        g.best_price = high
        log.info('open long %s score=%.4f price=%.2f' % (g.trade_contract, score, close))


def after_market_close(context):
    log.info('after close: %s' % str(context.current_dt))


def select_im_contract(context):
    today = context.current_dt.date()
    contracts = list(get_future_contracts('IM', date=today))
    contracts = [c for c in contracts if get_security_info(c).end_date >= today]
    contracts = sorted(contracts, key=lambda c: get_security_info(c).end_date)
    if not contracts:
        return 'IM8888.CCFX'

    front = contracts[0]
    if get_security_info(front).end_date == today and len(contracts) > 1:
        return contracts[1]
    return front


def get_recent_bars(contract, count):
    bars = get_bars(
        contract,
        count=count,
        unit='5m',
        fields=['date', 'open', 'high', 'low', 'close', 'volume'],
        include_now=True,
        df=True
    )
    if bars is None or len(bars) == 0:
        return None
    bars = bars.copy()
    if 'date' not in bars.columns:
        bars['date'] = bars.index
    bars['date'] = pd.to_datetime(bars['date'])
    today = bars['date'].iloc[-1].date()
    bars = bars[bars['date'].dt.date == today].copy()
    return bars


def compute_trend_score(bars):
    df = bars.copy().reset_index(drop=True)
    if len(df) < 42:
        return None

    ret18 = df['close'].pct_change(18)
    ret24 = df['close'].pct_change(24)
    prev_high36 = df['high'].rolling(36, min_periods=18).max().shift(1)
    prev_low36 = df['low'].rolling(36, min_periods=18).min().shift(1)
    breakout36 = (df['close'] - prev_high36) / (prev_high36 - prev_low36).replace(0, np.nan)

    ema12 = df['close'].ewm(span=12, adjust=False, min_periods=6).mean()
    ema26 = df['close'].ewm(span=26, adjust=False, min_periods=13).mean()
    macd = (ema12 - ema26) / df['close']
    vwap = (df['close'] * df['volume']).cumsum() / df['volume'].replace(0, np.nan).cumsum()
    vwap_slope = vwap.pct_change(3)

    opening_high = df['high'].iloc[:6].max()
    opening_low = df['low'].iloc[:6].min()
    opening_width = opening_high - opening_low
    opening_break_down = (opening_low - df['close']) / opening_width if opening_width != 0 else np.nan

    selected = pd.DataFrame({
        'opening_range_break_down': -opening_break_down,
        'breakout_36': breakout36,
        'macd': macd,
        'ret_18': ret18,
        'intraday_vwap_slope': vwap_slope,
        'ret_24': ret24,
    })
    z = selected.apply(rolling_zscore)
    score = z.iloc[-1].mean()
    if np.isnan(score):
        return None
    return float(score)


def rolling_zscore(series):
    mean = series.rolling(48, min_periods=12).mean()
    std = series.rolling(48, min_periods=12).std()
    return ((series - mean) / std.replace(0, np.nan)).clip(-3, 3)


def update_long_exit(contract, close, high, low):
    if g.entry_price is None:
        g.entry_price = close
    if g.best_price is None:
        g.best_price = high

    g.best_price = max(g.best_price, high)
    stop_price = g.entry_price * (1 - g.stop_loss_pct)
    trail_price = g.best_price * (1 - g.trailing_stop_pct)

    if low <= stop_price:
        close_long(contract)
        log.info('long stop loss %s price=%.2f stop=%.2f' % (contract, close, stop_price))
        g.entry_price = None
        g.best_price = None
    elif low <= trail_price and g.best_price > g.entry_price:
        close_long(contract)
        log.info('long trailing stop %s price=%.2f trail=%.2f' % (contract, close, trail_price))
        g.entry_price = None
        g.best_price = None


def has_long_position(context, contract):
    pos = context_position(context, contract)
    return getattr(pos, 'long_amount', getattr(pos, 'total_amount', 0)) > 0 if pos is not None else False


def context_position(context, contract):
    try:
        return context.portfolio.positions[contract]
    except Exception:
        return None


def close_long(contract):
    try:
        order_target(contract, 0, side='long')
    except Exception as err:
        log.info('close long failed: %s' % err)
