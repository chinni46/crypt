from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship, sessionmaker, scoped_session
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Create a base class for declarative models
Base = declarative_base()

class Asset(Base):
    """Represents a cryptocurrency or other tradable asset."""
    __tablename__ = 'assets'
    
    id = Column(Integer, primary_key=True)
    symbol = Column(String(20), unique=True, nullable=False, index=True)
    name = Column(String(100))
    asset_type = Column(String(20))  # 'crypto', 'stock', 'forex', etc.
    is_active = Column(Integer, default=1)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    prices = relationship('Price', back_populates='asset')
    market_data = relationship('MarketData', back_populates='asset', uselist=False)
    
    def __repr__(self):
        return f"<Asset(symbol='{self.symbol}', name='{self.name}')>"


class Price(Base):
    """Stores historical price data for assets."""
    __tablename__ = 'prices'
    
    id = Column(Integer, primary_key=True)
    asset_id = Column(Integer, ForeignKey('assets.id'), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    open = Column(Float)
    high = Column(Float)
    low = Column(Float)
    close = Column(Float)
    volume = Column(Float)
    interval = Column(String(10))  # '1m', '5m', '1h', '1d', etc.
    source = Column(String(20))    # 'binance', 'coingecko', 'yfinance'
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    asset = relationship('Asset', back_populates='prices')
    
    __table_args__ = (
        # Ensure we don't have duplicate price data for the same asset and timestamp
        {'sqlite_autoincrement': True},
    )
    
    def __repr__(self):
        return f"<Price(asset_id={self.asset_id}, timestamp={self.timestamp}, close={self.close})>"


class MarketData(Base):
    """Stores the latest market data for quick access."""
    __tablename__ = 'market_data'
    
    id = Column(Integer, primary_key=True)
    asset_id = Column(Integer, ForeignKey('assets.id'), unique=True, nullable=False, index=True)
    price = Column(Float)
    price_change_24h = Column(Float)
    price_change_percent_24h = Column(Float)
    market_cap = Column(Float)
    volume_24h = Column(Float)
    high_24h = Column(Float)
    low_24h = Column(Float)
    last_updated = Column(DateTime)
    source = Column(String(20))  # 'binance', 'coingecko', 'yfinance'
    
    # Relationships
    asset = relationship('Asset', back_populates='market_data')
    
    def __repr__(self):
        return f"<MarketData(asset_id={self.asset_id}, price={self.price})>"


class Portfolio(Base):
    """Represents a portfolio of assets."""
    __tablename__ = 'portfolios'
    
    id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False)
    description = Column(String(500))
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    holdings = relationship('PortfolioHolding', back_populates='portfolio')
    
    def __repr__(self):
        return f"<Portfolio(name='{self.name}')>"


class PortfolioHolding(Base):
    """Represents a holding within a portfolio."""
    __tablename__ = 'portfolio_holdings'
    
    id = Column(Integer, primary_key=True)
    portfolio_id = Column(Integer, ForeignKey('portfolios.id'), nullable=False, index=True)
    asset_id = Column(Integer, ForeignKey('assets.id'), nullable=False, index=True)
    quantity = Column(Float, nullable=False)
    average_cost = Column(Float)
    notes = Column(String(500))
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    portfolio = relationship('Portfolio', back_populates='holdings')
    asset = relationship('Asset')
    
    __table_args__ = (
        # Ensure we don't have duplicate holdings for the same asset in a portfolio
        {'sqlite_autoincrement': True},
    )
    
    def __repr__(self):
        return f"<PortfolioHolding(portfolio_id={self.portfolio_id}, asset_id={self.asset_id}, quantity={self.quantity})>"


class Trade(Base):
    """Represents a trade (buy/sell) of an asset."""
    __tablename__ = 'trades'
    
    id = Column(Integer, primary_key=True)
    portfolio_id = Column(Integer, ForeignKey('portfolios.id'), nullable=False, index=True)
    asset_id = Column(Integer, ForeignKey('assets.id'), nullable=False, index=True)
    trade_type = Column(String(4))  # 'BUY' or 'SELL'
    quantity = Column(Float, nullable=False)
    price = Column(Float, nullable=False)
    fee = Column(Float, default=0.0)
    fee_currency = Column(String(10), default='USD')
    notes = Column(String(500))
    trade_date = Column(DateTime, nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    portfolio = relationship('Portfolio')
    asset = relationship('Asset')
    
    def __repr__(self):
        return f"<Trade(portfolio_id={self.portfolio_id}, asset_id={self.asset_id}, type={self.trade_type}, quantity={self.quantity}, price={self.price})>"


class Alert(Base):
    """Price alerts for assets."""
    __tablename__ = 'alerts'
    
    id = Column(Integer, primary_key=True)
    asset_id = Column(Integer, ForeignKey('assets.id'), nullable=False, index=True)
    condition = Column(String(10))  # 'ABOVE', 'BELOW', 'CROSS_ABOVE', 'CROSS_BELOW'
    price = Column(Float, nullable=False)
    is_active = Column(Integer, default=1)
    created_at = Column(DateTime, default=datetime.utcnow)
    triggered_at = Column(DateTime)
    
    # Relationships
    asset = relationship('Asset')
    
    def __repr__(self):
        return f"<Alert(asset_id={self.asset_id}, condition='{self.condition}', price={self.price})>"


class NewsArticle(Base):
    """News articles related to assets."""
    __tablename__ = 'news_articles'
    
    id = Column(Integer, primary_key=True)
    source = Column(String(50))  # 'cryptopanic', 'reddit', 'twitter', etc.
    source_id = Column(String(100), unique=True, index=True)  # Original ID from the source
    title = Column(String(500))
    content = Column(String)  # Full content or summary
    url = Column(String(500))
    published_at = Column(DateTime, index=True)
    sentiment_score = Column(Float)  # -1.0 to 1.0
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    asset_mentions = relationship('NewsAssetMention', back_populates='article')
    
    def __repr__(self):
        return f"<NewsArticle(title='{self.title[:50]}...', source='{self.source}')>"


class NewsAssetMention(Base):
    """Maps news articles to mentioned assets."""
    __tablename__ = 'news_asset_mentions'
    
    id = Column(Integer, primary_key=True)
    article_id = Column(Integer, ForeignKey('news_articles.id'), nullable=False, index=True)
    asset_id = Column(Integer, ForeignKey('assets.id'), nullable=False, index=True)
    sentiment_score = Column(Float)  # -1.0 to 1.0
    relevance_score = Column(Float)  # 0.0 to 1.0
    
    # Relationships
    article = relationship('NewsArticle', back_populates='asset_mentions')
    asset = relationship('Asset')
    
    __table_args__ = (
        # Ensure we don't have duplicate mentions for the same article and asset
        {'sqlite_autoincrement': True},
    )
    
    def __repr__(self):
        return f"<NewsAssetMention(article_id={self.article_id}, asset_id={self.asset_id})>"


# Create all tables in the database
def create_tables(engine):
    """Create all tables in the database."""
    Base.metadata.create_all(engine)
