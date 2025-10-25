from src.data.yfinance_fallback import fetch_yfinance

def test_fetch():
    df = fetch_yfinance('AAPL', period_days=7, interval='15m')
    assert not df.empty

if __name__ == '__main__':
    test_fetch()
    print('smoke test passed')
