import os
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Union
import pandas as pd
from sqlalchemy import create_engine, func, and_, or_
from sqlalchemy.orm import sessionmaker, scoped_session
from sqlalchemy.exc import SQLAlchemyError
from dotenv import load_dotenv

from .models import (
    Base, Asset, Price, MarketData, Portfolio, PortfolioHolding,
    Trade, Alert, NewsArticle, NewsAssetMention, create_tables
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DatabaseManager:
    """Manages database connections and operations."""
    
    def __init__(self, database_url: str = None):
        """Initialize the database manager.
        
        Args:
            database_url: SQLAlchemy database URL. If not provided, uses DATABASE_URL from .env
        """
        load_dotenv()
        
        # Use provided URL or get from environment
        self.database_url = database_url or os.getenv('DATABASE_URL', 'sqlite:///crypto_analysis.db')
        
        # Create engine and session
        self.engine = create_engine(
            self.database_url,
            pool_pre_ping=True,
            pool_recycle=3600,
            connect_args={"check_same_thread": False} if 'sqlite' in self.database_url else {}
        )
        
        # Create session factory
        self.Session = scoped_session(
            sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        )
        
        # Create all tables if they don't exist
        Base.metadata.create_all(self.engine)
        
        logger.info(f"Database connected: {self.database_url}")
    
    def get_session(self):
        """Get a new database session."""
        return self.Session()
    
    def close_session(self):
        """Close the current session."""
        self.Session.remove()
    
    def add_asset(
        self,
        symbol: str,
        name: str = None,
        asset_type: str = 'crypto',
        session=None
    ) -> Asset:
        """Add a new asset to the database.
        
        Args:
            symbol: Asset symbol (e.g., 'BTC')
            name: Full name of the asset
            asset_type: Type of asset ('crypto', 'stock', 'forex', etc.)
            session: Existing database session (optional)
            
        Returns:
            The created or existing Asset object
        """
        close_session = False
        if session is None:
            session = self.get_session()
            close_session = True
            
        try:
            # Check if asset already exists
            asset = session.query(Asset).filter_by(symbol=symbol).first()
            
            if asset is None:
                # Create new asset
                asset = Asset(
                    symbol=symbol,
                    name=name or symbol,
                    asset_type=asset_type
                )
                session.add(asset)
                session.commit()
                logger.info(f"Added new asset: {symbol}")
            
            return asset
            
        except Exception as e:
            session.rollback()
            logger.error(f"Error adding asset {symbol}: {str(e)}")
            raise
        finally:
            if close_session:
                self.close_session()
    
    def add_price(
        self,
        symbol: str,
        timestamp: datetime,
        open_price: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        interval: str = '1d',
        source: str = 'unknown',
        session=None
    ) -> Price:
        """Add price data for an asset.
        
        Args:
            symbol: Asset symbol
            timestamp: Price timestamp
            open_price: Opening price
            high: Highest price in the interval
            low: Lowest price in the interval
            close: Closing price
            volume: Trading volume
            interval: Time interval (e.g., '1m', '1h', '1d')
            source: Data source (e.g., 'binance', 'coingecko', 'yfinance')
            session: Existing database session (optional)
            
        Returns:
            The created Price object
        """
        close_session = False
        if session is None:
            session = self.get_session()
            close_session = True
            
        try:
            # Get or create the asset
            asset = self.add_asset(symbol, session=session)
            
            # Check if price data already exists for this timestamp and interval
            existing = session.query(Price).filter(
                Price.asset_id == asset.id,
                Price.timestamp == timestamp,
                Price.interval == interval
            ).first()
            
            if existing:
                # Update existing price data
                existing.open = open_price
                existing.high = high
                existing.low = low
                existing.close = close
                existing.volume = volume
                existing.source = source
            else:
                # Create new price data
                price = Price(
                    asset_id=asset.id,
                    timestamp=timestamp,
                    open=open_price,
                    high=high,
                    low=low,
                    close=close,
                    volume=volume,
                    interval=interval,
                    source=source
                )
                session.add(price)
            
            session.commit()
            return price if 'price' in locals() else existing
            
        except Exception as e:
            session.rollback()
            logger.error(f"Error adding price for {symbol} at {timestamp}: {str(e)}")
            raise
        finally:
            if close_session:
                self.close_session()
    
    def add_prices_from_dataframe(
        self,
        df: pd.DataFrame,
        symbol: str,
        interval: str = '1d',
        source: str = 'unknown',
        session=None
    ) -> int:
        """Add multiple price records from a pandas DataFrame.
        
        Args:
            df: DataFrame with price data (must include 'open', 'high', 'low', 'close', 'volume' columns)
            symbol: Asset symbol
            interval: Time interval (e.g., '1m', '1h', '1d')
            source: Data source (e.g., 'binance', 'coingecko', 'yfinance')
            session: Existing database session (optional)
            
        Returns:
            Number of records added/updated
        """
        close_session = False
        if session is None:
            session = self.get_session()
            close_session = True
            
        try:
            # Get or create the asset
            asset = self.add_asset(symbol, session=session)
            
            # Ensure the DataFrame has the required columns
            required_columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            if not all(col in df.columns for col in required_columns):
                raise ValueError(f"DataFrame must contain columns: {required_columns}")
            
            # Convert timestamp to datetime if it's not already
            if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Process each row in the DataFrame
            count = 0
            for _, row in df.iterrows():
                # Check if price data already exists for this timestamp and interval
                existing = session.query(Price).filter(
                    Price.asset_id == asset.id,
                    Price.timestamp == row['timestamp'],
                    Price.interval == interval
                ).first()
                
                if existing:
                    # Update existing price data
                    existing.open = row['open']
                    existing.high = row['high']
                    existing.low = row['low']
                    existing.close = row['close']
                    existing.volume = row.get('volume', 0)
                    existing.source = source
                else:
                    # Create new price data
                    price = Price(
                        asset_id=asset.id,
                        timestamp=row['timestamp'],
                        open=row['open'],
                        high=row['high'],
                        low=row['low'],
                        close=row['close'],
                        volume=row.get('volume', 0),
                        interval=interval,
                        source=source
                    )
                    session.add(price)
                
                count += 1
                
                # Commit in batches of 1000
                if count % 1000 == 0:
                    session.commit()
            
            # Final commit for any remaining records
            session.commit()
            logger.info(f"Added/updated {count} price records for {symbol}")
            return count
            
        except Exception as e:
            session.rollback()
            logger.error(f"Error adding prices for {symbol}: {str(e)}")
            raise
        finally:
            if close_session:
                self.close_session()
    
    def get_historical_prices(
        self,
        symbol: str,
        start_date: datetime = None,
        end_date: datetime = None,
        interval: str = '1d',
        limit: int = None,
        session=None
    ) -> pd.DataFrame:
        """Get historical price data for an asset.
        
        Args:
            symbol: Asset symbol
            start_date: Start date (inclusive)
            end_date: End date (inclusive)
            interval: Time interval (e.g., '1m', '1h', '1d')
            limit: Maximum number of records to return
            session: Existing database session (optional)
            
        Returns:
            DataFrame with historical price data
        """
        close_session = False
        if session is None:
            session = self.get_session()
            close_session = True
            
        try:
            # Get the asset
            asset = session.query(Asset).filter_by(symbol=symbol).first()
            if not asset:
                return pd.DataFrame()
            
            # Build the query
            query = session.query(Price).filter(
                Price.asset_id == asset.id,
                Price.interval == interval
            )
            
            # Apply date filters
            if start_date:
                query = query.filter(Price.timestamp >= start_date)
            if end_date:
                query = query.filter(Price.timestamp <= end_date)
            
            # Order by timestamp
            query = query.order_by(Price.timestamp)
            
            # Apply limit
            if limit:
                query = query.limit(limit)
            
            # Execute the query
            prices = query.all()
            
            # Convert to DataFrame
            data = [{
                'timestamp': p.timestamp,
                'open': p.open,
                'high': p.high,
                'low': p.low,
                'close': p.close,
                'volume': p.volume,
                'interval': p.interval,
                'source': p.source
            } for p in prices]
            
            if not data:
                return pd.DataFrame()
                
            df = pd.DataFrame(data)
            df.set_index('timestamp', inplace=True)
            return df
            
        except Exception as e:
            logger.error(f"Error getting historical prices for {symbol}: {str(e)}")
            return pd.DataFrame()
        finally:
            if close_session:
                self.close_session()
    
    def update_market_data(
        self,
        symbol: str,
        price: float,
        price_change_24h: float = None,
        price_change_percent_24h: float = None,
        market_cap: float = None,
        volume_24h: float = None,
        high_24h: float = None,
        low_24h: float = None,
        source: str = 'unknown',
        session=None
    ) -> MarketData:
        """Update market data for an asset.
        
        Args:
            symbol: Asset symbol
            price: Current price
            price_change_24h: 24-hour price change
            price_change_percent_24h: 24-hour price change percentage
            market_cap: Market capitalization
            volume_24h: 24-hour trading volume
            high_24h: 24-hour high price
            low_24h: 24-hour low price
            source: Data source (e.g., 'binance', 'coingecko', 'yfinance')
            session: Existing database session (optional)
            
        Returns:
            The created or updated MarketData object
        """
        close_session = False
        if session is None:
            session = self.get_session()
            close_session = True
            
        try:
            # Get or create the asset
            asset = self.add_asset(symbol, session=session)
            
            # Get existing market data or create new
            market_data = session.query(MarketData).filter_by(asset_id=asset.id).first()
            
            if market_data is None:
                market_data = MarketData(asset_id=asset.id)
                session.add(market_data)
            
            # Update fields
            market_data.price = price
            
            if price_change_24h is not None:
                market_data.price_change_24h = price_change_24h
            if price_change_percent_24h is not None:
                market_data.price_change_percent_24h = price_change_percent_24h
            if market_cap is not None:
                market_data.market_cap = market_cap
            if volume_24h is not None:
                market_data.volume_24h = volume_24h
            if high_24h is not None:
                market_data.high_24h = high_24h
            if low_24h is not None:
                market_data.low_24h = low_24h
                
            market_data.last_updated = datetime.utcnow()
            market_data.source = source
            
            session.commit()
            return market_data
            
        except Exception as e:
            session.rollback()
            logger.error(f"Error updating market data for {symbol}: {str(e)}")
            raise
        finally:
            if close_session:
                self.close_session()
    
    def get_market_data(self, symbol: str, session=None) -> Dict[str, Any]:
        """Get the latest market data for an asset.
        
        Args:
            symbol: Asset symbol
            session: Existing database session (optional)
            
        Returns:
            Dictionary with market data, or None if not found
        """
        close_session = False
        if session is None:
            session = self.get_session()
            close_session = True
            
        try:
            # Get the asset
            asset = session.query(Asset).filter_by(symbol=symbol).first()
            if not asset:
                return None
            
            # Get the market data
            market_data = session.query(MarketData).filter_by(asset_id=asset.id).first()
            if not market_data:
                return None
            
            return {
                'symbol': asset.symbol,
                'name': asset.name,
                'price': market_data.price,
                'price_change_24h': market_data.price_change_24h,
                'price_change_percent_24h': market_data.price_change_percent_24h,
                'market_cap': market_data.market_cap,
                'volume_24h': market_data.volume_24h,
                'high_24h': market_data.high_24h,
                'low_24h': market_data.low_24h,
                'last_updated': market_data.last_updated,
                'source': market_data.source
            }
            
        except Exception as e:
            logger.error(f"Error getting market data for {symbol}: {str(e)}")
            return None
        finally:
            if close_session:
                self.close_session()
    
    def get_all_market_data(self, session=None) -> List[Dict[str, Any]]:
        """Get market data for all assets.
        
        Args:
            session: Existing database session (optional)
            
        Returns:
            List of dictionaries with market data
        """
        close_session = False
        if session is None:
            session = self.get_session()
            close_session = True
            
        try:
            # Get all assets with market data
            results = session.query(Asset, MarketData).join(
                MarketData, Asset.id == MarketData.asset_id, isouter=True
            ).all()
            
            market_data_list = []
            for asset, market_data in results:
                if market_data:
                    market_data_list.append({
                        'symbol': asset.symbol,
                        'name': asset.name,
                        'price': market_data.price,
                        'price_change_24h': market_data.price_change_24h,
                        'price_change_percent_24h': market_data.price_change_percent_24h,
                        'market_cap': market_data.market_cap,
                        'volume_24h': market_data.volume_24h,
                        'high_24h': market_data.high_24h,
                        'low_24h': market_data.low_24h,
                        'last_updated': market_data.last_updated,
                        'source': market_data.source
                    })
            
            return market_data_list
            
        except Exception as e:
            logger.error(f"Error getting all market data: {str(e)}")
            return []
        finally:
            if close_session:
                self.close_session()
    
    def close(self):
        """Close the database connection."""
        self.Session.remove()
        self.engine.dispose()
        logger.info("Database connection closed")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


# Singleton instance
db_manager = None

def get_db_manager(database_url: str = None) -> DatabaseManager:
    """Get or create a database manager instance.
    
    Args:
        database_url: SQLAlchemy database URL. If not provided, uses DATABASE_URL from .env
        
    Returns:
        DatabaseManager instance
    """
    global db_manager
    if db_manager is None:
        db_manager = DatabaseManager(database_url)
    return db_manager
