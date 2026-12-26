"""Offline regression checks using synthetic price bars only."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from backtester import BENCHMARK, INITIAL_CASH, replay
from market_data import download_prices, ticker_frame
from run_lstm_analysis import create_sequences, get_full_market_data, prepare_datasets


def bars(count=15, shift=0):
    dates = pd.bdate_range('2024-01-01', periods=count, name='Date')
    price = 100.0 + shift + np.arange(count) + np.sin(np.arange(count) * 1.7)
    return pd.DataFrame({'Open': price, 'High': price + 2, 'Low': price - 2,
                         'Close': price + 1, 'Volume': 1000.0}, index=dates)


class MarketDataTests(unittest.TestCase):
    def test_column_orders_and_missing_symbols(self):
        raw = pd.concat({'AAA': bars(), 'BBB': bars(shift=5)}, axis=1)
        for layout in (raw, raw.swaplevel(axis=1), raw['AAA']):
            pd.testing.assert_frame_equal(ticker_frame(layout, 'AAA'), bars(), check_freq=False)
        with self.assertRaisesRegex(ValueError, 'CCC'):
            ticker_frame(raw, 'CCC')

    @patch('market_data.yf.download')
    def test_failed_download_does_not_report_success(self, download):
        for data in (pd.DataFrame(), bars()):
            download.return_value = data
            with self.assertRaises(ValueError):
                download_prices(['AAA', 'BBB'], '2024-01-01', '2024-01-05')

    @patch('market_data.yf.download')
    def test_indicators_run_on_flattened_ticker_data(self, download):
        download.return_value = pd.concat({'AAA': bars(260)}, axis=1).swaplevel(axis=1)
        log = pd.DataFrame({'Ticker': ['AAA'], 'EntryDate': [pd.Timestamp('2024-12-20')]})
        market = get_full_market_data(log)
        self.assertGreaterEqual(len(market), 30)
        self.assertIn('SMA_200', market)
        self.assertFalse(market.isna().any().any())


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.prices = {'AAA': bars(), 'BBB': bars(shift=5), BENCHMARK: bars(shift=20)}
        self.log = pd.DataFrame([
            ('AAA', '2024-01-04', '2024-01-12'),
            ('AAA', '2024-01-06', '2024-01-09'),
            ('BBB', '2024-01-05', '2024-01-13'),
        ], columns=['Ticker', 'EntryDate', 'ExitDate'])

    def test_weekends_and_overlapping_trades_preserve_exit_dates(self):
        comparison, reports = replay(self.log, self.prices)
        self.assertEqual(set(reports), {'AAA', 'BBB'})
        trades = reports['AAA']['_trades'].sort_values('EntryTime')
        self.assertEqual(trades['EntryTime'].dt.day.tolist(), [4, 8])
        self.assertEqual(trades['ExitTime'].dt.day.tolist(), [12, 9])
        self.assertEqual(reports['BBB']['_trades']['ExitTime'].iloc[0].day, 15)
        np.testing.assert_allclose(comparison.iloc[0], INITIAL_CASH)
        expected = sum(s['Equity Final [$]'] for s in reports.values())
        self.assertAlmostEqual(comparison['Portfolio'].iloc[-1], expected)
        index = self.prices[BENCHMARK]['Close']
        self.assertAlmostEqual(comparison['S&P 500'].iloc[-1], INITIAL_CASH * index.iloc[-1] / index.iloc[0])

    def test_missing_bars_are_not_silently_skipped(self):
        self.prices['AAA'] = bars().iloc[1:]
        with self.assertRaisesRegex(ValueError, 'sessions'):
            replay(self.log, self.prices)


class SequenceTests(unittest.TestCase):
    def test_weekends_include_friday_but_entry_bars_are_excluded(self):
        market = bars().reset_index().assign(Ticker='AAA')
        log = pd.DataFrame({'Ticker': ['AAA'] * 2,
                            'EntryDate': pd.to_datetime(['2024-01-06', '2024-01-08']),
                            'IsWin': [True, False]})
        x, y = create_sequences(log, market, 2)
        np.testing.assert_allclose(x[0], x[1])
        np.testing.assert_allclose(x[0, :, 3], market['Close'].iloc[3:5])
        np.testing.assert_array_equal(y, [1, 0])

    def test_open_trades_and_future_outliers_do_not_enter_training(self):
        dates = pd.date_range('2024-01-01', periods=12)
        market = pd.DataFrame({'Date': dates, 'Ticker': 'AAA', 'Close': np.arange(12.)})
        log = pd.DataFrame({'Ticker': 'AAA', 'EntryDate': dates[[3, 5, 6, 9]],
                            'ExitDate': dates[[4, 7, 9, 11]], 'IsWin': [1, 0, 1, 1]})
        train, test, y, _ = prepare_datasets(log, market, 2)
        np.testing.assert_array_equal(y, [1, 0])
        self.assertAlmostEqual(train.mean(), 0.0, places=6)
        market.loc[8, 'Close'] = 1e6
        changed_train, changed_test, _, _ = prepare_datasets(log, market, 2)
        np.testing.assert_allclose(train, changed_train)
        self.assertGreater(changed_test.max(), test.max() * 100)
