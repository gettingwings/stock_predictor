import pandas as pd
import numpy as np
import ta

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['return'] = df['close'].pct_change()
    df['sma_10'] = df['close'].rolling(10).mean()
    df['ema_20'] = df['close'].ewm(span=20).mean()
    df['vol_10'] = df['volume'].rolling(10).mean()
    df['rsi_14'] = ta.momentum.rsi(df['close'], window=14)
    macd = ta.trend.MACD(df['close'])
    df['macd'] = macd.macd()
    df['atr_14'] = ta.volatility.average_true_range(df['high'], df['low'], df['close'], window=14)
    for lag in [1,2,3,5,10]:
        df[f'close_lag_{lag}'] = df['close'].shift(lag)
    df = df.dropna()
    return df

def make_labels(df: pd.DataFrame, horizon:int=1, up:float=0.003, down:float=-0.003) -> pd.DataFrame:
    df = df.copy()
    df['future_close'] = df['close'].shift(-horizon)
    df['future_ret'] = (df['future_close'] - df['close']) / df['close']
    def label_from_ret(r):
        if r > up: return 2  # buy
        if r < down: return 0 # sell
        return 1              # wait
    df['label'] = df['future_ret'].apply(lambda x: label_from_ret(x))
    df = df.dropna()
    return df
