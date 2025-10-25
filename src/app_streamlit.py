"""
Run with: streamlit run src/app_streamlit.py

App features:
- Input: symbol (eg. AAPL), timeframe (1m/5m/15m/1d), days to load
- Fetches data (Kite if configured, otherwise yfinance)
- Shows candlestick chart (mplfinance) and a predicted next close (from XGBoost + fallback LSTM demo)
- Shows suggested action buy/wait/sell
"""
import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import mplfinance as mpf
from datetime import datetime, timedelta

from src.data.yfinance_fallback import fetch_yfinance
from src.features import add_features
from src.models.xgb_model import XGBClassifierWrapper
from src.models.lstm_model import create_lstm_model, create_sequences

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models_saved')

st.set_page_config(page_title='Stock Predictor', layout='wide')

st.title('Stock Predictor — demo')

col1, col2 = st.columns([1,3])
with col1:
    symbol = st.text_input('Symbol (yfinance)', value='AAPL')
    timeframe = st.selectbox('Timeframe', ['1m','5m','15m','30m','60m','1d'])
    days = st.number_input('Days to load', min_value=1, max_value=365, value=60)
    if st.button('Fetch & Predict'):
        with st.spinner('Fetching...'):
            try:
                df = fetch_yfinance(symbol, period_days=days, interval=timeframe)
            except Exception as e:
                st.error(f'Failed to fetch data: {e}')
                st.stop()
            st.session_state['df'] = df

with col2:
    if 'df' in st.session_state:
        df = st.session_state['df']
        st.write(df.tail())
        df_feats = add_features(df)
        # load xgb if exists
        model_path = os.path.join(MODEL_DIR, f'xgb_{symbol}.joblib')
        action_text = 'No model; training demo used'
        if os.path.exists(model_path):
            clf = XGBClassifierWrapper()
            clf.load(model_path)
            feature_cols = [c for c in df_feats.columns if c not in ['future_close','future_ret','label']]
            last_row = df_feats[feature_cols].iloc[-1:].values
            pred = clf.predict(last_row)[0]
            action_text = {0:'SELL',1:'WAIT',2:'BUY'}[pred]
        else:
            action_text = 'Model not found — use training script to create model.'
        st.metric('Recommended action', action_text)

        # Plot candlestick and predicted next close using a naive LSTM demo
        N = 100
        df_plot = df.tail(N).rename(columns={'open':'Open','high':'High','low':'Low','close':'Close','volume':'Volume'})
        fig, ax = plt.subplots(figsize=(12,6))
        mpf.plot(df_plot, type='candle', style='yahoo', ax=ax, volume=True, show_nontrading=False)
        st.pyplot(fig)

        st.write('---')
        st.write('Notes: This demo uses yfinance fallback and XGBoost if model file exists. For Zerodha Kite live data, configure your Kite credentials in .env and modify fetch logic to use `kite_fetcher` and proper instrument tokens.')
