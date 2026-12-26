"""Replay each ticker's trade log and compare combined equity with the S&P 500."""

import random
from collections import defaultdict
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import pandas as pd
from backtesting import Backtest, Strategy

from market_data import download_prices

BENCHMARK = '^GSPC'
INITIAL_CASH = 100_000


def generate_mock_trades(num_trades=100):
    """Generates a DataFrame of simulated trade records."""
    print("STEP 1: Generating mock trade data...")
    TICKERS = ['AAPL', 'MSFT', 'GOOGL', 'NVDA', 'JPM', 'XOM']
    trade_list = []
    for _ in range(num_trades):
        ticker = random.choice(TICKERS)
        entry_date = datetime(2022, 2, 1) + timedelta(days=random.randint(0, 365*2))
        exit_date = entry_date + timedelta(days=random.randint(5, 120))
        trade_list.append({'Ticker': ticker, 'EntryDate': pd.to_datetime(entry_date).normalize(),
                           'ExitDate': pd.to_datetime(exit_date).normalize()})
    df = pd.DataFrame(trade_list)
    print(f"Generated {len(df)} mock trades.\n")
    return df


class FromLogStrategy(Strategy):
    trades_log = None

    def init(self):
        # Orders submitted in next() execute at the next session's open.
        # Queue each dated order on the preceding bar, including weekend orders.
        dates = self.data.index
        self.entries = defaultdict(list)
        for row in self.trades_log.itertuples():
            entry = dates.searchsorted(pd.Timestamp(row.EntryDate).normalize())
            exit_ = dates.searchsorted(pd.Timestamp(row.ExitDate).normalize())
            if entry < 2 or exit_ >= len(dates):
                raise ValueError(f"Insufficient price history for {row.Ticker}")
            if exit_ <= entry:
                raise ValueError("Exit must be on a later trading session than entry")
            self.entries[dates[entry - 1]].append(dates[exit_ - 1])

    def next(self):
        today = self.data.index[-1]
        for trade in self.trades:
            if trade.tag == today:
                trade.close()
        for exit_signal in self.entries.get(today, ()):
            self.buy(size=0.1, tag=exit_signal)


def replay(trades, prices):
    """Allocate equal starting cash to each ticker, without cross-funding."""
    if trades.empty:
        raise ValueError("The trade log is empty")
    benchmark = prices[BENCHMARK]['Close']
    cash = INITIAL_CASH / trades['Ticker'].nunique()
    reports = {}
    curves = {}
    for ticker, log in trades.groupby('Ticker'):
        data = prices[ticker]
        if not data.index.equals(benchmark.index):
            raise ValueError(f"Trading sessions for {ticker} differ from the benchmark")
        bt = Backtest(data, FromLogStrategy, cash=cash, commission=0.002)
        stats = bt.run(trades_log=log)
        if stats['# Trades'] != len(log):
            raise ValueError(f"Some orders for {ticker} did not fill. Check cash and prices.")
        reports[ticker] = stats
        curves[ticker] = stats['_equity_curve']['Equity']

    equity = pd.DataFrame(curves).sum(axis=1)
    comparison = pd.DataFrame({
        'Portfolio': equity,
        'S&P 500': INITIAL_CASH * benchmark / benchmark.iloc[0],
    })
    return comparison, reports


def run_backtest(trades_df):
    if trades_df.empty:
        raise ValueError("The trade log is empty")
    tickers = trades_df['Ticker'].unique().tolist()
    start = trades_df['EntryDate'].min() - timedelta(days=14)
    end = trades_df['ExitDate'].max() + timedelta(days=10)
    prices = download_prices([*tickers, BENCHMARK], start, end)
    comparison, reports = replay(trades_df, prices)
    metrics = ['# Trades', 'Return [%]', 'Max. Drawdown [%]', 'Sharpe Ratio', 'Sortino Ratio']
    print(pd.DataFrame({ticker: stats[metrics] for ticker, stats in reports.items()}))
    print("Cumulative returns")
    print(comparison.iloc[-1] / INITIAL_CASH - 1)
    daily = comparison.pct_change().dropna()
    market = daily['S&P 500']
    if market.var() > 0:
        beta = daily['Portfolio'].cov(market) / market.var()
        alpha = (daily['Portfolio'].mean() - beta * market.mean()) * 252
        print(f"Portfolio beta {beta:.3f}, annualized alpha (zero risk-free rate) {alpha:.2%}")
    comparison.plot(title='Mock trade log vs. S&P 500', ylabel='Equity (USD)')
    plt.tight_layout()
    plt.show()
    return comparison, reports


if __name__ == "__main__":
    run_backtest(generate_mock_trades())
