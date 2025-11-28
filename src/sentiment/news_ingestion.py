import logging
from datetime import datetime
from typing import List, Dict, Any, Optional

from sqlalchemy.orm import Session

from src.database.database_manager import DatabaseManager
from src.database.models import Asset, NewsArticle, NewsAssetMention
from src.sentiment.sentiment_analyzer import SentimentAnalyzer

logger = logging.getLogger(__name__)


def _ensure_asset(session: Session, symbol: str) -> Optional[Asset]:
    asset = session.query(Asset).filter(Asset.symbol == symbol).first()
    return asset


def ingest_cryptopanic_results(
    db: DatabaseManager,
    results: List[Dict[str, Any]],
    default_asset_symbol: Optional[str] = None,
) -> int:
    """Ingest CryptoPanic-style results into NewsArticle/NewsAssetMention with sentiment.

    This function is generic enough to work with the CryptoPanic client or any
    similar structure that yields dicts with keys: id, title, url, published_at, currencies.
    """
    if not results:
        return 0

    analyzer = SentimentAnalyzer()
    session = db.get_session()
    added = 0
    try:
        for item in results:
            source_id = str(item.get("id"))
            if not source_id:
                continue

            # Skip duplicates
            existing = session.query(NewsArticle).filter(NewsArticle.source_id == source_id).first()
            if existing:
                continue

            title = item.get("title") or ""
            content = item.get("body") or ""
            text_for_sentiment = f"{title}\n{content}".strip()
            if not text_for_sentiment:
                continue

            # Sentiment
            sent = analyzer.analyze_text(text_for_sentiment)
            sentiment_score = float(sent.get("sentiment_score", 0.0))

            # Parse time
            published_str = item.get("published_at") or item.get("created_at")
            try:
                published_at = datetime.fromisoformat(published_str.replace("Z", "+00:00")) if published_str else None
            except Exception:
                published_at = None

            article = NewsArticle(
                source="cryptopanic",
                source_id=source_id,
                title=title,
                content=content or None,
                url=item.get("url") or item.get("source_url"),
                published_at=published_at,
                sentiment_score=sentiment_score,
            )
            session.add(article)
            session.flush()  # get article.id

            # Map to assets
            currencies = item.get("currencies") or []
            if not currencies and default_asset_symbol:
                currencies = [{"code": default_asset_symbol}]

            for cur in currencies:
                symbol = (cur.get("code") or "").upper()
                if not symbol:
                    continue
                asset = _ensure_asset(session, symbol)
                if asset is None:
                    continue

                mention = NewsAssetMention(
                    article_id=article.id,
                    asset_id=asset.id,
                    sentiment_score=sentiment_score,
                    relevance_score=1.0,
                )
                session.add(mention)

            added += 1

        session.commit()
        logger.info("Ingested %s news articles with sentiment", added)
        return added
    except Exception as exc:
        session.rollback()
        logger.error("Error during news ingestion: %s", exc)
        raise
    finally:
        session.close()
