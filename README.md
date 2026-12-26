# MyTradeDNA

**See Your Trading in a New Light: Your Personal AI-Powered Trading Journal.**

> "The goal is not to be right all the time, but to be wrong for shorter periods." — MyTradeDNA helps you understand *how* and *when* you are wrong, so you can build on what works.


---

## 📖 About The Project

For most individual investors, trading decisions often rely on intuition, news, and a vague "feel" for the market. We rarely perform a systematic review to answer critical questions:

* Am I actually beating the market?
* Am I better at short-term scalps or long-term holds?
* Which sectors are my "Alpha zone," and which are my blind spots?
* Does the size of my trade or the day of the week affect my win rate?

**MyTradeDNA** is engineered to answer these questions. It is not a trading bot or a stock-picking service. It is a powerful **personal trading analysis engine**. By ingesting your (or mock) trading history, it combines real-world market data and technical indicators, then leverages data visualization, machine learning, and deep learning models to give you a deep, objective "check-up" on your own trading behavior.

This project serves as a complete, end-to-end case study in building a Python data science pipeline—from data generation and environment setup to advanced modeling and professional backtesting.

## ✨ Key Features

* **📈 Multi-Dimensional Performance Analysis (`comprehensive_analyzer.py`)**
    * **Holding Period:** Compares the win rate of your short-term vs. long-term trades.
    * **Sector Breakdown:** Identifies which market sectors you excel or struggle in.
    * **Trade Size-Category:** Analyzes how the financial size of your trades impacts performance.
    * **Timing Analysis:** Reveals performance patterns based on the day of the week you enter trades.
    * **Progress Visualization:** Plots your rolling win-rate over time to track skill development.

* **🧠 AI-Powered Prediction (`run_lstm_analysis.py`)**
    * **Sequence Generation:** Transforms market state (price, volume, SMA, RSI and MACD) into time-series sequences for deep learning.
    * **LSTM Model:** Builds and trains a Long Short-Term Memory (LSTM) network, a model with "memory" designed to predict trade outcomes based on recent market patterns.
    * **Establishes a Baseline:** Provides a measurable deep learning benchmark that can be systematically improved.

* **📊 Professional Backtesting vs. Market (`backtester.py`)**
    * **Alpha and Beta:** Estimates the combined portfolio’s daily return relationship to the S&P 500.
    * **Benchmark Comparison:** Visually plots your equity curve against a benchmark (e.g., S&P 500) to see exactly when and where you outperform or underperform.
    * **Per-ticker metrics:** Reports the number of closed trades, return, maximum drawdown, Sharpe ratio and Sortino ratio.

## 🛠️ Tech Stack

* **Core Language**: Python 3.12
* **Data Handling**: Pandas, NumPy
* **Market Data**: yfinance
* **Technical Analysis**: pandas-ta
* **Machine Learning**: Scikit-learn
* **Deep Learning**: TensorFlow (Keras)
* **Strategy Backtesting**: Backtesting.py
* **Visualization**: Matplotlib

## 🚀 Getting Started

Use Python 3.12 for the dependency versions in `requirements.txt`.

```sh
git clone https://github.com/wanchangz/MyTradeDNA.git
cd MyTradeDNA
python -m venv .venv
# macOS and Linux
source .venv/bin/activate
# On Windows PowerShell use .\.venv\Scripts\Activate.ps1 instead
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use synthetic prices and run offline. The three demos generate separate random trade logs. The LSTM and backtest need internet access to download historical prices through yfinance. None of these scripts connects to a brokerage account.

### Performance summary

```sh
python comprehensive_analyzer.py
```

The four tables group simulated trades by holding period, sector, size and entry weekday. The rolling chart counts each outcome when the trade closes.

### LSTM experiment

```sh
python run_lstm_analysis.py
```

Each sequence contains 30 trading sessions ending before entry. The most recent quarter of entries serves as the test set. Training excludes trades still open at the split, and the scaler learns from training sequences only. The demo generates winning and losing labels at random, so accuracy on this data does not measure a market signal.

### Backtest against the S&P 500

```sh
python backtester.py
```

The simulator starts with $100,000 divided equally among tickers. Each ticker runs independently in Backtesting.py. Orders use 10% of the ticker’s available buying power, with a 0.2% commission per side. Each trade closes on its own exit date. Orders execute at the open on the requested date or the next trading session when markets are closed. An incomplete download or unfilled order stops the report.

Daily account values are added together and plotted against the S&P 500, rebased to the same initial amount. Beta uses daily return covariance divided by benchmark variance. Alpha is the mean daily return residual multiplied by 252, assuming a zero risk-free rate. Per-ticker performance statistics appear in the terminal.

## 🗺️ Roadmap

* [ ] **Enhance Feature Library:** Integrate fundamental data (e.g., P/E, P/S ratios) or alternative data (e.g., sentiment analysis) as model features.
* [ ] **Advanced Model Tuning:** Implement hyperparameter optimization for the LSTM model using tools like KerasTuner or Optuna.
* [ ] **Broker API Integration:** Allow users to automatically import their real trading history from popular brokerage APIs.
* [ ] **Web Interface:** Develop a user-friendly web dashboard using Flask or Django to display analysis results interactively.

## 📄 License

Distributed under the MIT License.
