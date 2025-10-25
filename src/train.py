"""
Usage examples:
python src/train.py --symbol AAPL --days 180 --train
"""
import argparse
import os
from datetime import datetime, timedelta
import pandas as pd

from src.data.yfinance_fallback import fetch_yfinance
from src.features import add_features, make_labels
from src.models.xgb_model import XGBClassifierWrapper
from sklearn.model_selection import train_test_split

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models_saved')
os.makedirs(MODEL_DIR, exist_ok=True)

def train_xgb(symbol, days=180, interval='15m'):
    df = fetch_yfinance(symbol, period_days=days, interval=interval)
    df = add_features(df)
    df = make_labels(df, horizon=1, up=0.003, down=-0.003)
    feature_cols = [c for c in df.columns if c not in ['future_close','future_ret','label']]
    X = df[feature_cols].values
    y = df['label'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)
    clf = XGBClassifierWrapper()
    clf.fit(X_train, y_train)
    acc = clf.model.score(clf.scaler.transform(X_test), y_test)
    print('XGBoost acc:', acc)
    clf.save(os.path.join(MODEL_DIR, f'xgb_{symbol}.joblib'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbol', required=True)
    parser.add_argument('--days', type=int, default=180)
    parser.add_argument('--train', action='store_true')
    args = parser.parse_args()
    if args.train:
        train_xgb(args.symbol, days=args.days, interval='15m')
