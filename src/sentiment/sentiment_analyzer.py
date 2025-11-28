import logging
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

import pandas as pd

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

logger = logging.getLogger(__name__)


@dataclass
class SentimentConfig:
    use_vader: bool = True
    use_transformer: bool = True
    transformer_model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    max_batch_size: int = 16
    device: int = -1  # -1 = CPU, >=0 = GPU id


class SentimentAnalyzer:
    """Unified sentiment analysis interface (VADER + RoBERTa)."""

    def __init__(self, config: Optional[SentimentConfig] = None) -> None:
        self.config = config or SentimentConfig()

        self.vader = None
        self.transformer_pipeline = None

        if self.config.use_vader:
            self.vader = SentimentIntensityAnalyzer()

        if self.config.use_transformer:
            try:
                tokenizer = AutoTokenizer.from_pretrained(self.config.transformer_model_name)
                model = AutoModelForSequenceClassification.from_pretrained(self.config.transformer_model_name)
                self.transformer_pipeline = pipeline(
                    "sentiment-analysis",
                    model=model,
                    tokenizer=tokenizer,
                    device=self.config.device,
                    truncation=True
                )
            except Exception as exc:
                logger.error("Failed to load transformer sentiment model: %s", exc)
                self.transformer_pipeline = None

    def analyze_text(self, text: str) -> Dict[str, Any]:
        """Run sentiment on a single text and return combined scores."""
        results: Dict[str, Any] = {"text": text}

        if self.vader is not None:
            vader_scores = self.vader.polarity_scores(text)
            results.update({f"vader_{k}": v for k, v in vader_scores.items()})

        if self.transformer_pipeline is not None:
            try:
                out = self.transformer_pipeline(text)[0]
                label = out.get("label", "")
                score = float(out.get("score", 0.0))
                # Map labels to numeric score in [-1, 1]
                if "NEG" in label.upper():
                    t_score = -score
                elif "POS" in label.upper():
                    t_score = score
                else:
                    t_score = 0.0
                results.update({
                    "transformer_label": label,
                    "transformer_score_raw": score,
                    "transformer_score": t_score,
                })
            except Exception as exc:
                logger.error("Transformer sentiment failed: %s", exc)

        # Aggregate overall sentiment score if both present
        vader_compound = results.get("vader_compound")
        t_score = results.get("transformer_score")

        scores = [s for s in [vader_compound, t_score] if isinstance(s, (int, float))]
        results["sentiment_score"] = float(sum(scores) / len(scores)) if scores else 0.0

        return results

    def analyze_texts(self, texts: List[str]) -> pd.DataFrame:
        """Run sentiment on a list of texts and return a DataFrame."""
        records = [self.analyze_text(t) for t in texts]
        return pd.DataFrame(records)

    def aggregate_over_time(
        self,
        df: pd.DataFrame,
        time_col: str = "created_at",
        score_col: str = "sentiment_score",
        freq: str = "1H",
    ) -> pd.DataFrame:
        """Aggregate sentiment scores over time (for joining with price series).

        Expects a DataFrame with at least a datetime column and sentiment_score.
        """
        if time_col not in df.columns or score_col not in df.columns:
            raise ValueError("Input DataFrame must contain time_col and score_col")

        data = df[[time_col, score_col]].copy()
        data[time_col] = pd.to_datetime(data[time_col])
        data.set_index(time_col, inplace=True)

        agg = data.resample(freq).agg(["mean", "count"])
        agg.columns = ["_".join(col).strip("_") for col in agg.columns.values]
        return agg.reset_index()
