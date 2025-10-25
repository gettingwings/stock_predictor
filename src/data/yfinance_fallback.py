import yfinance as yf
import pandas as pd

interval_map = {
    '1m':'1m','5m':'5m','15m':'15m','30m':'30m','60m':'60m','1d':'1d'
}

def fetch_yfinance(symbol: str, period_days: int=60, interval: str='5m') -> pd.DataFrame:
    interval = interval_map.get(interval, '5m')
    if interval == '1m' and period_days > 7:
        period = '7d'
    else:
        period = f"{period_days}d"
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval, actions=False)
    if df.empty:
        raise RuntimeError('No data from yfinance for %s' % symbol)
    df = df.rename(columns={
        'Open':'open','High':'high','Low':'low','Close':'close','Volume':'volume'
    })
    df.index = pd.to_datetime(df.index)
    return df[['open','high','low','close','volume']]
