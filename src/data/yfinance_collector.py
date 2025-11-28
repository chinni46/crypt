import os
from typing import Dict, List, Optional, Union
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import logging

from .base_collector import BaseDataCollector

logger = logging.getLogger(__name__)

class YFinanceCollector(BaseDataCollector):
    """Data collector for Yahoo Finance API."""
    
    def __init__(self, max_retries: int = 3, rate_limit_delay: float = 1.0):
        """Initialize the Yahoo Finance collector.
        
        Args:
            max_retries: Maximum number of retries for failed requests
            rate_limit_delay: Delay between API requests in seconds
        """
        super().__init__(max_retries, rate_limit_delay)
        
        # Yahoo Finance doesn't require an API key for basic data
        self.session = None
    
    def _get_yf_ticker(self, symbol: str):
        """Get Yahoo Finance ticker object for a symbol.
        
        Args:
            symbol: Stock/cryptocurrency symbol (e.g., 'BTC-USD')
            
        Returns:
            yfinance.Ticker object
        """
        # For cryptocurrencies, Yahoo Finance uses format like 'BTC-USD'
        if not ('-' in symbol or '/' in symbol):
            symbol = f"{symbol}-USD"
        return yf.Ticker(symbol)
    
    def get_historical_data(
        self, 
        symbol: str, 
        start_date: str, 
        end_date: Optional[str] = None,
        interval: str = '1d'
    ) -> pd.DataFrame:
        """Get historical price data for a cryptocurrency or stock.
        
        Args:
            symbol: Cryptocurrency/Stock symbol (e.g., 'BTC-USD' or 'AAPL')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format (defaults to today)
            interval: Data interval (e.g., '1m', '1h', '1d')
            
        Returns:
            DataFrame with historical price data
        """
        # Convert interval to yfinance format
        interval_map = {
            '1m': '1m',
            '2m': '2m',
            '5m': '5m',
            '15m': '15m',
            '30m': '30m',
            '60m': '60m',
            '90m': '90m',
            '1h': '60m',
            '1d': '1d',
            '5d': '5d',
            '1wk': '1wk',
            '1mo': '1mo',
            '3mo': '3mo'
        }
        
        yf_interval = interval_map.get(interval, '1d')
        
        # Convert dates to datetime objects
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        
        if end_date:
            end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        else:
            end_dt = datetime.now()
        
        # For intraday data, we need to adjust the period
        if 'm' in interval or 'h' in interval:
            # Yahoo Finance has limitations on how far back we can get intraday data
            max_days = 60  # Maximum days for intraday data
            if (end_dt - start_dt).days > max_days:
                logger.warning(f"Yahoo Finance limits intraday data to {max_days} days. Adjusting start date.")
                start_dt = end_dt - timedelta(days=max_days)
        
        # Get the data
        ticker = self._get_yf_ticker(symbol)
        
        # Use the _handle_request wrapper for retry logic
        def _download():
            return ticker.history(
                start=start_dt,
                end=end_dt,
                interval=yf_interval,
                prepost=False,
                auto_adjust=True
            )
        
        try:
            df = self._handle_request(_download)
            
            # Clean up the DataFrame
            if df.empty:
                logger.warning(f"No data found for {symbol} in the specified date range")
                return pd.DataFrame()
            
            # Rename columns to match our standard format
            df = df.rename(columns={
                'Open': 'open',
                'High': 'high',
                'Low': 'low',
                'Close': 'close',
                'Volume': 'volume',
                'Dividends': 'dividends',
                'Stock Splits': 'splits'
            })
            
            # Add symbol to the DataFrame
            df['symbol'] = symbol
            
            return df[['open', 'high', 'low', 'close', 'volume']]
            
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_current_price(self, symbol: str) -> Dict[str, float]:
        """Get the current price for a cryptocurrency or stock.
        
        Args:
            symbol: Cryptocurrency/Stock symbol (e.g., 'BTC-USD' or 'AAPL')
            
        Returns:
            Dictionary with price information
        """
        ticker = self._get_yf_ticker(symbol)
        
        try:
            # Get the most recent data
            hist = ticker.history(period='1d')
            
            if hist.empty:
                raise ValueError(f"No data available for {symbol}")
            
            # Get the last row (most recent data)
            last_row = hist.iloc[-1]
            
            # Get additional info
            info = ticker.info
            
            return {
                'symbol': symbol,
                'price': last_row['Close'],
                'open': last_row['Open'],
                'high': last_row['High'],
                'low': last_row['Low'],
                'volume': last_row['Volume'],
                'previous_close': info.get('previousClose'),
                'market_cap': info.get('marketCap'),
                'fifty_two_week_high': info.get('fiftyTwoWeekHigh'),
                'fifty_two_week_low': info.get('fiftyTwoWeekLow'),
                'fifty_day_average': info.get('fiftyDayAverage'),
                'two_hundred_day_average': info.get('twoHundredDayAverage'),
                'currency': info.get('currency'),
                'exchange': info.get('exchange'),
                'short_name': info.get('shortName'),
                'long_name': info.get('longName'),
                'quote_type': info.get('quoteType'),
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error getting current price for {symbol}: {str(e)}")
            return {
                'symbol': symbol,
                'error': str(e)
            }
    
    def get_market_data(self, symbols: List[str]) -> Dict[str, Dict]:
        """Get market data for multiple cryptocurrencies or stocks.
        
        Args:
            symbols: List of cryptocurrency/stock symbols
            
        Returns:
            Dictionary with market data for each symbol
        """
        results = {}
        for symbol in symbols:
            try:
                results[symbol] = self.get_current_price(symbol)
            except Exception as e:
                logger.error(f"Error fetching data for {symbol}: {str(e)}")
                results[symbol] = {'error': str(e)}
        return results
    
    def get_dividend_history(self, symbol: str) -> pd.DataFrame:
        """Get dividend history for a stock.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            
        Returns:
            DataFrame with dividend history
        """
        ticker = self._get_yf_ticker(symbol)
        return ticker.dividends
    
    def get_splits_history(self, symbol: str) -> pd.DataFrame:
        """Get stock split history for a stock.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            
        Returns:
            DataFrame with split history
        """
        ticker = self._get_yf_ticker(symbol)
        return ticker.splits
    
    def get_company_info(self, symbol: str) -> Dict:
        """Get detailed company information.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            
        Returns:
            Dictionary with company information
        """
        ticker = self._get_yf_ticker(symbol)
        return ticker.info
