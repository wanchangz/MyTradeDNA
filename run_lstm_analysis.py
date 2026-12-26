"""Train an illustrative LSTM on pre-entry data for simulated trades."""

import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from market_data import download_prices


def generate_mock_trades(num_trades=200):
    """Generates a DataFrame of simulated trade records."""
    print("STEP 1: Generating mock trade data...")
    TICKERS = ['AAPL', 'MSFT', 'GOOGL', 'NVDA', 'JPM', 'GS', 'BAC', 'XOM', 'CVX', 'JNJ', 'PFE', 'UNH']
    trade_list = []
    for _ in range(num_trades):
        ticker = random.choice(TICKERS)
        # Ensure entry date has enough historical data for sequence creation
        entry_date = datetime(2023, 3, 1) + timedelta(days=random.randint(0, 365))
        exit_date = entry_date + timedelta(days=random.randint(5, 120))
        entry_price = round(random.uniform(50.0, 500.0), 2)
        is_win = np.random.rand() < 0.55
        price_change_percent = random.uniform(0.05, 0.40)
        exit_price = round(entry_price * (1 + price_change_percent if is_win else 1 - price_change_percent), 2)
        trade_list.append({'Ticker': ticker, 'EntryDate': entry_date, 'ExitDate': exit_date, 'EntryPrice': entry_price, 'ExitPrice': exit_price})
    df = pd.DataFrame(trade_list)
    df['IsWin'] = (df['ExitPrice'] > df['EntryPrice'])
    print(f"Generated {len(df)} mock trades.\n")
    return df


def get_full_market_data(trades_df):
    """Compute trailing indicators per ticker. Scaling happens after the split."""
    import pandas_ta as ta

    start = trades_df['EntryDate'].min() - timedelta(days=400)
    end = trades_df['EntryDate'].max() + timedelta(days=1)
    prices = download_prices(trades_df['Ticker'].unique(), start, end)
    frames = []
    for ticker, frame in prices.items():
        if len(frame) < 200:
            raise ValueError(f"Need at least 200 market sessions for {ticker}")
        close = frame['Close']
        indicators = [ta.sma(close, length=50), ta.sma(close, length=200),
                      ta.rsi(close, length=14), ta.macd(close)]
        features = pd.concat([frame, *indicators], axis=1).dropna()
        features['Ticker'] = ticker
        frames.append(features)
    return pd.concat(frames).rename_axis('Date').reset_index()


def create_sequences(trades_df, market_df, sequence_length=30):
    """Only use closes strictly before entry, even for weekend entry dates."""
    groups = {
        ticker: group.drop(columns='Ticker').set_index('Date').sort_index()
        for ticker, group in market_df.groupby('Ticker')
    }
    sequences, labels = [], []
    for trade in trades_df.itertuples():
        market = groups.get(trade.Ticker)
        if market is None:
            raise ValueError(f"No market features for {trade.Ticker}")
        entry = pd.Timestamp(trade.EntryDate).normalize()
        end = market.index.searchsorted(entry, side='left')
        if end >= sequence_length:
            sequences.append(market.iloc[end-sequence_length:end].to_numpy(dtype=np.float32))
            labels.append(trade.IsWin)
    if not sequences:
        raise ValueError("No complete pre-entry sequences. Check the price history.")
    return np.stack(sequences), np.asarray(labels, dtype=np.float32)


def prepare_datasets(trades, market, sequence_length=30):
    """Hold out recent entries and exclude training trades still open at cutoff."""
    if trades.empty:
        raise ValueError("The trade log is empty")
    cutoff = trades['EntryDate'].sort_values().iloc[int(len(trades) * 0.75)]
    train = trades[(trades['EntryDate'] < cutoff) & (trades['ExitDate'] < cutoff)]
    test = trades[trades['EntryDate'] >= cutoff]
    X_train, y_train = create_sequences(train, market, sequence_length)
    X_test, y_test = create_sequences(test, market, sequence_length)
    n_features = X_train.shape[-1]
    scaler = StandardScaler().fit(X_train.reshape(-1, n_features))
    X_train = scaler.transform(X_train.reshape(-1, n_features)).reshape(X_train.shape)
    X_test = scaler.transform(X_test.reshape(-1, n_features)).reshape(X_test.shape)
    return X_train, X_test, y_train, y_test


def train_and_evaluate_lstm(trades, market, epochs=15):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input

    X_train, X_test, y_train, y_test = prepare_datasets(trades, market)
    print(f"Training on {len(y_train)} closed trades, testing on {len(y_test)} later entries.")
    model = Sequential([
        Input(shape=X_train.shape[1:]),
        LSTM(units=50, return_sequences=True),
        Dropout(0.2),
        LSTM(units=50),
        Dropout(0.2),
        Dense(units=25, activation='relu'),
        Dense(units=1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()
    model.fit(X_train, y_train, epochs=epochs, batch_size=16, verbose=2)
    _, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Accuracy on simulated outcomes for later entries {accuracy:.2%}")
    return accuracy


if __name__ == "__main__":
    my_trades = generate_mock_trades()
    train_and_evaluate_lstm(my_trades, get_full_market_data(my_trades))
