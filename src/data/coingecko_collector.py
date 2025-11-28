import os
import time
from typing import Dict, List, Optional, Union
import pandas as pd
import requests
from datetime import datetime, timedelta

from .base_collector import BaseDataCollector

class CoinGeckoCollector(BaseDataCollector):
    """Data collector for CoinGecko API."""
    
    BASE_URL = "https://api.coingecko.com/api/v3"
    
    def __init__(self, api_key: str = None, max_retries: int = 3, rate_limit_delay: float = 1.0):
        """Initialize the CoinGecko collector.
        
        Args:
            api_key: CoinGecko API key (optional but recommended)
            max_retries: Maximum number of retries for failed requests
            rate_limit_delay: Delay between API requests in seconds
        """
        super().__init__(max_retries, rate_limit_delay)
        self.api_key = api_key or os.getenv('COINGECKO_API_KEY')
        self.session = requests.Session()
        if self.api_key:
            self.session.headers.update({'x-cg-pro-api-key': self.api_key})
    
    def _make_request(self, endpoint: str, params: dict = None) -> dict:
        """Make a request to the CoinGecko API.
        
        Args:
            endpoint: API endpoint (e.g., '/coins/bitcoin/market_chart')
            params: Query parameters
            
        Returns:
            JSON response as a dictionary
        """
        url = f"{self.BASE_URL}{endpoint}"
        return self._handle_request(self.session.get, url, params=params).json()
    
    def get_coin_id(self, symbol: str) -> str:
        """Get CoinGecko coin ID from symbol.
        
        Args:
            symbol: Cryptocurrency symbol (e.g., 'BTC')
            
        Returns:
            CoinGecko coin ID (e.g., 'bitcoin')
        """
        # In a real implementation, you'd want to cache this mapping
        coin_list = self._make_request('/coins/list')
        for coin in coin_list:
            if coin['symbol'].upper() == symbol.upper():
                return coin['id']
        raise ValueError(f"Coin with symbol {symbol} not found")
    
    def get_historical_data(
        self, 
        symbol: str, 
        start_date: str, 
        end_date: Optional[str] = None,
        interval: str = '1d'
    ) -> pd.DataFrame:
        """Get historical price data for a cryptocurrency.
        
        Args:
            symbol: Cryptocurrency symbol (e.g., 'BTC')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format (defaults to today)
            interval: Data interval (e.g., '1m', '1h', '1d')
            
        Returns:
            DataFrame with historical price data
        """
        coin_id = self.get_coin_id(symbol)
        
        # Convert dates to timestamps
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        start_ts = int(start_dt.timestamp())
        
        if end_date:
            end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        else:
            end_dt = datetime.now()
        end_ts = int(end_dt.timestamp())
        
        # Map interval to days for the API
        interval_days = {
            '1m': 1/24/60,
            '5m': 5/24/60,
            '15m': 15/24/60,
            '1h': 1/24,
            '6h': 0.25,
            '12h': 0.5,
            '1d': 1,
            '1w': 7
        }.get(interval, 1)  # Default to 1 day
        
        # Get market data
        endpoint = f'/coins/{coin_id}/market_chart/range'
        params = {
            'vs_currency': 'usd',  # Always use USD for consistency
            'from': start_ts,
            'to': end_ts
        }
        
        data = self._make_request(endpoint, params)
        
        # Process the data into a DataFrame
        df = pd.DataFrame(data['prices'], columns=['timestamp', 'price'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)
        
        # Resample to the desired interval
        ohlc_dict = {
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }
        
        # Get volume data if available
        if 'total_volumes' in data:
            volumes = pd.DataFrame(data['total_volumes'], columns=['timestamp', 'volume'])
            volumes['timestamp'] = pd.to_datetime(volumes['timestamp'], unit='ms')
            volumes.set_index('timestamp', inplace=True)
            df = df.join(volumes, how='outer')
        
        # Resample to the desired interval
        df = df.resample(interval).agg(ohlc_dict).dropna()
        
        return df
    
    def get_current_price(self, symbol: str) -> Dict[str, float]:
        """Get the current price for a cryptocurrency.
        
        Args:
            symbol: Cryptocurrency symbol (e.g., 'BTC')
            
        Returns:
            Dictionary with price information
        """
        coin_id = self.get_coin_id(symbol)
        endpoint = f'/simple/price'
        params = {
            'ids': coin_id,
            'vs_currencies': 'usd',
            'include_market_cap': 'true',
            'include_24hr_vol': 'true',
            'include_24hr_change': 'true',
            'include_last_updated_at': 'true'
        }
        
        data = self._make_request(endpoint, params)
        
        if coin_id not in data:
            raise ValueError(f"Could not fetch price data for {symbol}")
            
        return {
            'symbol': symbol,
            'price': data[coin_id]['usd'],
            'market_cap': data[coin_id].get('usd_market_cap'),
            'volume_24h': data[coin_id].get('usd_24h_vol'),
            'price_change_24h': data[coin_id].get('usd_24h_change'),
            'last_updated': datetime.fromtimestamp(data[coin_id]['last_updated_at'])
        }
    
    def get_market_data(self, symbols: List[str]) -> Dict[str, Dict]:
        """Get market data for multiple cryptocurrencies.
        
        Args:
            symbols: List of cryptocurrency symbols
            
        Returns:
            Dictionary with market data for each symbol
        """
        results = {}
        for symbol in symbols:
            try:
                results[symbol] = self.get_current_price(symbol)
            except Exception as e:
                print(f"Error fetching data for {symbol}: {str(e)}")
                continue
        return results
