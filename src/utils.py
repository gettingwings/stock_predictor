import os
from dotenv import load_dotenv
load_dotenv()

from datetime import datetime

def env(key, default=None):
    return os.getenv(key, default)

def parse_timeframe(tf: str):
    # Accepts: '1m','5m','15m','30m','60m','1d'
    if tf.endswith('m') or tf.endswith('d'):
        return tf
    raise ValueError('Unsupported timeframe')

def now_str():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')
