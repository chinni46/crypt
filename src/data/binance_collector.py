import os
import json
import asyncio
import logging
from typing import Dict, List, Optional, Callable, Any
import pandas as pd
from datetime import datetime
import websockets
import aiohttp
from urllib.parse import urlencode

from .base_collector import BaseDataCollector

logger = logging.getLogger(__name__)

class BinanceCollector(BaseDataCollector):
    """Data collector for Binance WebSocket and REST API."""
    
    BASE_URL = "https://api.binance.com"
    WS_URL = "wss://stream.binance.com:9443/ws"
    
    def __init__(
        self, 
        api_key: str = None, 
        api_secret: str = None,
        max_retries: int = 3, 
        rate_limit_delay: float = 0.1
    ):
        """Initialize the Binance collector.
        
        Args:
            api_key: Binance API key
            api_secret: Binance API secret
            max_retries: Maximum number of retries for failed requests
            rate_limit_delay: Delay between API requests in seconds
        """
        super().__init__(max_retries, rate_limit_delay)
        self.api_key = api_key or os.getenv('BINANCE_API_KEY')
        self.api_secret = api_secret or os.getenv('BINANCE_API_SECRET')
        self.ws = None
        self.ws_connected = False
        self.subscriptions = set()
        self.message_handlers = {}
        self.last_kline_data = {}
        
        # For async operations
        self.loop = asyncio.get_event_loop()
        self.session = aiohttp.ClientSession()
    
    async def _make_rest_request(self, endpoint: str, method: str = 'GET', params: dict = None) -> dict:
        """Make a REST API request to Binance.
        
        Args:
            endpoint: API endpoint (e.g., '/api/v3/klines')
            method: HTTP method (GET, POST, etc.)
            params: Query parameters
            
        Returns:
            JSON response as a dictionary
        """
        url = f"{self.BASE_URL}{endpoint}"
        headers = {}
        
        if self.api_key:
            headers['X-MBX-APIKEY'] = self.api_key
        
        async with self.session.request(
            method, 
            url, 
            params=params,
            headers=headers
        ) as response:
            response.raise_for_status()
            return await response.json()
    
    async def get_historical_klines(
        self, 
        symbol: str, 
        interval: str = '1d',
        start_time: int = None,
        end_time: int = None,
        limit: int = 1000
    ) -> List[list]:
        """Get historical kline/candlestick data.
        
        Args:
            symbol: Trading pair (e.g., 'BTCUSDT')
            interval: Kline interval (e.g., '1m', '1h', '1d')
            start_time: Start timestamp in milliseconds
            end_time: End timestamp in milliseconds
            limit: Number of data points to return (max 1000)
            
        Returns:
            List of kline data
        """
        params = {
            'symbol': symbol.upper(),
            'interval': interval,
            'limit': min(limit, 1000)  # Binance max limit is 1000
        }
        
        if start_time:
            params['startTime'] = start_time
        if end_time:
            params['endTime'] = end_time
        
        return await self._make_rest_request('/api/v3/klines', params=params)
    
    async def get_historical_data(
        self, 
        symbol: str, 
        start_date: str, 
        end_date: Optional[str] = None,
        interval: str = '1d'
    ) -> pd.DataFrame:
        """Get historical price data for a cryptocurrency.
        
        Args:
            symbol: Trading pair (e.g., 'BTCUSDT')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format (defaults to today)
            interval: Data interval (e.g., '1m', '1h', '1d')
            
        Returns:
            DataFrame with historical price data
        """
        # Convert dates to timestamps
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        start_ts = int(start_dt.timestamp() * 1000)  # Binance uses milliseconds
        
        if end_date:
            end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        else:
            end_dt = datetime.now()
        end_ts = int(end_dt.timestamp() * 1000)
        
        all_klines = []
        current_ts = start_ts
        
        # Fetch data in chunks of 1000 (Binance limit)
        while current_ts < end_ts:
            klines = await self.get_historical_klines(
                symbol=symbol,
                interval=interval,
                start_time=current_ts,
                end_time=end_ts,
                limit=1000
            )
            
            if not klines:
                break
                
            all_klines.extend(klines)
            
            # Update current timestamp to the last kline's open time + interval
            current_ts = klines[-1][0] + 1
            
            # Avoid hitting rate limits
            await asyncio.sleep(0.1)
        
        # Convert to DataFrame
        columns = [
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_asset_volume', 'number_of_trades',
            'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
        ]
        
        df = pd.DataFrame(all_klines, columns=columns)
        
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['open_time'], unit='ms')
        df.set_index('timestamp', inplace=True)
        
        # Convert string values to float
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)
        
        return df[['open', 'high', 'low', 'close', 'volume']]
    
    async def get_current_price(self, symbol: str) -> Dict[str, Any]:
        """Get the current price for a trading pair.
        
        Args:
            symbol: Trading pair (e.g., 'BTCUSDT')
            
        Returns:
            Dictionary with price information
        """
        endpoint = '/api/v3/ticker/24hr'
        params = {'symbol': symbol.upper()}
        
        data = await self._make_rest_request(endpoint, params=params)
        
        return {
            'symbol': data['symbol'],
            'price': float(data['lastPrice']),
            'price_change': float(data['priceChange']),
            'price_change_percent': float(data['priceChangePercent']),
            'weighted_avg_price': float(data['weightedAvgPrice']),
            'open_price': float(data['openPrice']),
            'high_price': float(data['highPrice']),
            'low_price': float(data['lowPrice']),
            'volume': float(data['volume']),
            'quote_volume': float(data['quoteVolume']),
            'open_time': datetime.fromtimestamp(data['openTime'] / 1000),
            'close_time': datetime.fromtimestamp(data['closeTime'] / 1000),
            'first_id': data['firstId'],
            'last_id': data['lastId'],
            'count': data['count']
        }
    
    async def get_market_data(self, symbols: List[str]) -> Dict[str, Dict]:
        """Get market data for multiple trading pairs.
        
        Args:
            symbols: List of trading pairs
            
        Returns:
            Dictionary with market data for each symbol
        """
        results = {}
        for symbol in symbols:
            try:
                data = await self.get_current_price(symbol)
                results[symbol] = data
            except Exception as e:
                logger.error(f"Error fetching data for {symbol}: {str(e)}")
                continue
        return results
    
    # WebSocket Methods
    async def _connect_websocket(self):
        """Connect to Binance WebSocket."""
        if self.ws_connected and self.ws:
            return
            
        try:
            self.ws = await websockets.connect(self.WS_URL)
            self.ws_connected = True
            logger.info("WebSocket connected")
        except Exception as e:
            logger.error(f"WebSocket connection failed: {str(e)}")
            raise
    
    async def _subscribe(self, streams: List[str]):
        """Subscribe to WebSocket streams.
        
        Args:
            streams: List of stream names to subscribe to
        """
        if not self.ws_connected:
            await self._connect_websocket()
        
        subscribe_message = {
            "method": "SUBSCRIBE",
            "params": streams,
            "id": 1
        }
        
        await self.ws.send(json.dumps(subscribe_message))
        self.subscriptions.update(streams)
    
    async def _unsubscribe(self, streams: List[str]):
        """Unsubscribe from WebSocket streams.
        
        Args:
            streams: List of stream names to unsubscribe from
        """
        if not self.ws_connected:
            return
            
        unsubscribe_message = {
            "method": "UNSUBSCRIBE",
            "params": streams,
            "id": 1
        }
        
        await self.ws.send(json.dumps(unsubscribe_message))
        self.subscriptions.difference_update(streams)
    
    async def subscribe_to_klines(
        self, 
        symbol: str, 
        interval: str = '1m',
        callback: Callable[[Dict], None] = None
    ):
        """Subscribe to kline/candlestick updates.
        
        Args:
            symbol: Trading pair (e.g., 'BTCUSDT')
            interval: Kline interval (e.g., '1m', '1h', '1d')
            callback: Function to call when kline data is received
        """
        stream_name = f"{symbol.lower()}@kline_{interval}"
        self.message_handlers[stream_name] = callback or self._default_kline_handler
        await self._subscribe([stream_name])
    
    async def subscribe_to_trades(
        self, 
        symbol: str,
        callback: Callable[[Dict], None] = None
    ):
        """Subscribe to trade updates.
        
        Args:
            symbol: Trading pair (e.g., 'BTCUSDT')
            callback: Function to call when trade data is received
        """
        stream_name = f"{symbol.lower()}@trade"
        self.message_handlers[stream_name] = callback or self._default_trade_handler
        await self._subscribe([stream_name])
    
    async def subscribe_to_ticker(
        self,
        symbol: str,
        callback: Callable[[Dict], None] = None
    ):
        """Subscribe to 24hr ticker updates.
        
        Args:
            symbol: Trading pair (e.g., 'BTCUSDT')
            callback: Function to call when ticker data is received
        """
        stream_name = f"{symbol.lower()}@ticker"
        self.message_handlers[stream_name] = callback or self._default_ticker_handler
        await self._subscribe([stream_name])
    
    async def listen(self):
        """Start listening to WebSocket messages."""
        if not self.ws_connected:
            await self._connect_websocket()
            
        try:
            async for message in self.ws:
                data = json.loads(message)
                
                # Handle different message types
                if 'e' in data:  # Event type
                    stream_name = f"{data['s'].lower()}@{data['e']}"
                    if data['e'] == 'kline':
                        stream_name += f"_{data['k']['i']}"
                        
                    if stream_name in self.message_handlers:
                        self.message_handlers[stream_name](data)
                    
        except websockets.exceptions.ConnectionClosed:
            logger.error("WebSocket connection closed")
            self.ws_connected = False
        except Exception as e:
            logger.error(f"WebSocket error: {str(e)}")
            self.ws_connected = False
    
    # Default message handlers
    def _default_kline_handler(self, data: Dict):
        """Default handler for kline/candlestick updates."""
        k = data['k']
        self.last_kline_data[data['s']] = {
            'symbol': data['s'],
            'interval': k['i'],
            'open': float(k['o']),
            'high': float(k['h']),
            'low': float(k['l']),
            'close': float(k['c']),
            'volume': float(k['v']),
            'is_closed': k['x'],
            'event_time': datetime.fromtimestamp(data['E'] / 1000),
            'open_time': datetime.fromtimestamp(k['t'] / 1000),
            'close_time': datetime.fromtimestamp(k['T'] / 1000)
        }
        
    def _default_trade_handler(self, data: Dict):
        """Default handler for trade updates."""
        logger.debug(f"Trade update: {data}")
        
    def _default_ticker_handler(self, data: Dict):
        """Default handler for 24hr ticker updates."""
        logger.debug(f"Ticker update: {data}")
    
    async def close(self):
        """Close all connections and cleanup."""
        if self.ws and self.ws_connected:
            await self._unsubscribe(list(self.subscriptions))
            await self.ws.close()
            self.ws_connected = False
            
        if not self.session.closed:
            await self.session.close()
    
    def __del__(self):
        """Ensure connections are closed when the object is destroyed."""
        if hasattr(self, 'ws') and self.ws and not self.ws.closed:
            self.loop.run_until_complete(self.close())
        
        if hasattr(self, 'session') and not self.session.closed:
            self.loop.run_until_complete(self.session.close())
