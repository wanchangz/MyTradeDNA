"""Normalize daily yfinance frames for the backtest and the LSTM."""

import pandas as pd
import yfinance as yf

OHLCV = ['Open', 'High', 'Low', 'Close', 'Volume']


def ticker_frame(raw, ticker):
    """Accept both ticker-first and price-first yfinance column layouts."""
    if isinstance(raw.columns, pd.MultiIndex):
        for level in range(raw.columns.nlevels):
            if ticker in raw.columns.get_level_values(level):
                raw = raw.xs(ticker, axis=1, level=level)
                break
        else:
            raise ValueError(f"Missing market data for {ticker}")
    frame = raw.rename(columns=str.capitalize)
    if not set(OHLCV).issubset(frame.columns):
        raise ValueError(f"Missing OHLCV columns for {ticker}")
    frame = frame[OHLCV].dropna().copy()
    if frame.empty:
        raise ValueError(f"No usable market data for {ticker}")
    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    frame.index.name = 'Date'
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate daily bars for {ticker}")
    return frame.sort_index()


def download_prices(tickers, start, end):
    tickers = list(dict.fromkeys(tickers))
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      group_by='ticker', progress=False, threads=False)
    if raw is None or raw.empty:
        raise ValueError("No prices returned. Check connectivity and the requested dates.")
    if len(tickers) > 1 and not isinstance(raw.columns, pd.MultiIndex):
        raise ValueError("Cannot identify tickers in the downloaded prices")
    return {ticker: ticker_frame(raw, ticker) for ticker in tickers}
