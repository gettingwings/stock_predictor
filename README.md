# Stock Predictor Project

A complete, ready-to-run Python project that: fetches OHLCV data (Zerodha Kite when configured, falls back to yfinance), engineers features, trains an XGBoost classifier and an LSTM regressor, provides a `buy/wait/sell` recommendation, and exposes a simple Streamlit UI with candlestick + bar charts showing predictions.

## Quick start
1. Create a Python 3.10+ venv and activate it.
2. Copy `.env.example` to `.env` and fill Kite credentials (or skip to use yfinance fallback).
3. `pip install -r requirements.txt`
4. Train models (optional): `python src/train.py --symbol AAPL --days 365 --train`
5. Run the app: `streamlit run src/app_streamlit.py`
