import os
import time
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union
import pandas as pd
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class BaseDataCollector(ABC):
    """Base class for all data collectors with common functionality."""
    
    def __init__(self, max_retries: int = 3, rate_limit_delay: float = 1.0):
        """Initialize the base data collector.
        
        Args:
            max_retries: Maximum number of retries for failed requests
            rate_limit_delay: Delay between API requests in seconds
        """
        self.max_retries = max_retries
        self.rate_limit_delay = rate_limit_delay
        self.last_request_time = 0
        load_dotenv()  # Load environment variables
    
    def _rate_limit(self):
        """Enforce rate limiting between API calls."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)
        self.last_request_time = time.time()
    
    def _handle_request(self, func, *args, **kwargs):
        """Handle API requests with retries and error handling.
        
        Args:
            func: The API function to call
            *args: Positional arguments to pass to the function
            **kwargs: Keyword arguments to pass to the function
            
        Returns:
            The API response
            
        Raises:
            Exception: If all retries fail
        """
        for attempt in range(self.max_retries):
            try:
                self._rate_limit()
                response = func(*args, **kwargs)
                return response
            except Exception as e:
                if attempt == self.max_retries - 1:
                    logger.error(f"Failed after {self.max_retries} attempts: {str(e)}")
                    raise
                wait_time = 2 ** attempt  # Exponential backoff
                logger.warning(f"Attempt {attempt + 1} failed: {str(e)}. Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
    
    @abstractmethod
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
        pass
    
    @abstractmethod
    def get_current_price(self, symbol: str) -> Dict[str, float]:
        """Get the current price for a cryptocurrency.
        
        Args:
            symbol: Cryptocurrency symbol (e.g., 'BTC')
            
        Returns:
            Dictionary with price information
        """
        pass
    
    @abstractmethod
    def get_market_data(self, symbols: List[str]) -> Dict[str, Dict]:
        """Get market data for multiple cryptocurrencies.
        
        Args:
            symbols: List of cryptocurrency symbols
            
        Returns:
            Dictionary with market data for each symbol
        """
        pass
