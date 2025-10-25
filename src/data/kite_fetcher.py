from kiteconnect import KiteConnect
import pandas as pd
import os
from ..utils import env

KITE_API_KEY = env('KITE_API_KEY', '')
KITE_API_SECRET = env('KITE_API_SECRET', '')
KITE_ACCESS_TOKEN = env('KITE_ACCESS_TOKEN', '')

INSTRUMENTS_FILE = os.path.join(os.path.dirname(__file__), 'instruments.csv')

def load_instrument_tokens():
    if not os.path.exists(INSTRUMENTS_FILE):
        raise FileNotFoundError('instruments.csv not found — download it via kite.instruments()')
    df = pd.read_csv(INSTRUMENTS_FILE)
    mapping = {f"{row['exchange']}:{row['tradingsymbol']}": row['instrument_token'] for _, row in df.iterrows()}
    return mapping

def get_instrument_token(symbol: str, exchange: str='NSE') -> int:
    mapping = load_instrument_tokens()
    key = f"{exchange}:{symbol.upper()}"
    if key not in mapping:
        raise KeyError(f'Symbol {key} not found in instruments mapping')
    return mapping[key]

def fetch_kite_historical(symbol: str, from_date, to_date, interval='5minute', exchange='NSE') -> pd.DataFrame:
    if not KITE_API_KEY or not KITE_ACCESS_TOKEN:
        raise RuntimeError('Kite credentials missing in env')

    kite = KiteConnect(api_key=KITE_API_KEY)
    kite.set_access_token(KITE_ACCESS_TOKEN)
    instrument_token = get_instrument_token(symbol, exchange)

    data = kite.historical_data(instrument_token, from_date, to_date, interval)
    df = pd.DataFrame(data)
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index('date')
    return df[['open', 'high', 'low', 'close', 'volume']]