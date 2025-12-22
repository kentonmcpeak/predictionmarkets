"""
AI Model Strategy for Polymarket.

Uses machine learning models to estimate true probabilities and
trades when the model disagrees with market prices.

Example:
- Market price for "Event X": 50%
- AI model predicts: 65%
- Edge: 15% -> BUY signal
"""

import logging
import pickle
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, brier_score_loss

from polymarket_trader.api.clob_client import ClobClientWrapper
from polymarket_trader.api.gamma_client import GammaClient
from polymarket_trader.config.settings import Settings
from polymarket_trader.models import (
    Market,
    OrderResponse,
    OrderSide,
    OrderType,
    StrategySignal,
)
from polymarket_trader.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)


class AIModelStrategy(BaseStrategy):
    """
    AI-powered probability estimation strategy.
    
    This strategy:
    1. Trains ML models on historical market data
    2. Estimates true probabilities for active markets
    3. Compares model predictions to market prices
    4. Trades when there's significant edge
    
    Key concepts:
    - Edge: model_probability - market_price
    - Kelly Criterion: Optimal bet sizing based on edge
    - Ensemble: Combining multiple models for robustness
    
    Configuration:
        settings.ai_model.min_edge: Minimum edge to trade (default: 0.10)
        settings.ai_model.retrain_days: Days between retraining (default: 7)
    
    Usage:
        strategy = AIModelStrategy(settings)
        strategy.train_models(training_data)
        strategy.start()
    """
    
    name = "ai_model"
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        clob_client: Optional[ClobClientWrapper] = None,
        gamma_client: Optional[GammaClient] = None,
        dry_run: bool = False,
        model_dir: Optional[Path] = None,
    ):
        """
        Initialize AI model strategy.
        
        Args:
            settings: Configuration settings
            clob_client: CLOB API client
            gamma_client: Gamma API client
            dry_run: If True, log trades without executing
            model_dir: Directory to save/load models
        """
        super().__init__(
            settings=settings,
            clob_client=clob_client,
            gamma_client=gamma_client,
            dry_run=dry_run,
        )
        
        # Configuration
        self.min_edge = self.settings.ai_model.min_edge
        self.retrain_days = self.settings.ai_model.retrain_days
        self.model_dir = model_dir or Path("models")
        
        # Models (ensemble)
        self._models: List[Any] = []
        self._model_weights: List[float] = []
        self._last_train_time: Optional[datetime] = None
        self._feature_names: List[str] = []
        
        # Track predictions
        self._predictions_cache: Dict[str, Tuple[float, datetime]] = {}
        self._cache_ttl = timedelta(minutes=5)
        
        logger.info(
            f"AI Model strategy configured: "
            f"min_edge={self.min_edge}, retrain_days={self.retrain_days}"
        )
    
    # -------------------------------------------------------------------------
    # Feature engineering
    # -------------------------------------------------------------------------
    
    def extract_features(self, market: Market) -> Optional[Dict[str, float]]:
        """
        Extract features from a market for prediction.
        
        Args:
            market: Market to extract features from
            
        Returns:
            Dictionary of feature names to values
        """
        features = {}
        
        try:
            # Basic price features
            yes_price = market.yes_price or 0.5
            no_price = market.no_price or 0.5
            
            features["yes_price"] = yes_price
            features["no_price"] = no_price
            features["price_imbalance"] = yes_price - no_price
            features["price_uncertainty"] = 1 - abs(yes_price - 0.5) * 2
            
            # Volume and liquidity
            features["log_volume"] = np.log1p(market.volume)
            features["log_liquidity"] = np.log1p(market.liquidity)
            features["volume_to_liquidity"] = (
                market.volume / market.liquidity if market.liquidity > 0 else 0
            )
            
            # Time features
            if market.end_date:
                days_to_end = (market.end_date - datetime.utcnow()).days
                features["days_to_end"] = max(0, days_to_end)
                features["log_days_to_end"] = np.log1p(max(0, days_to_end))
                features["near_expiry"] = 1 if days_to_end < 7 else 0
            else:
                features["days_to_end"] = 365
                features["log_days_to_end"] = np.log1p(365)
                features["near_expiry"] = 0
            
            # Category features (one-hot encoded)
            category = market.category or "unknown"
            common_categories = ["politics", "crypto", "sports", "entertainment", "science"]
            for cat in common_categories:
                features[f"category_{cat}"] = 1 if category.lower() == cat else 0
            
            # Price momentum (would need historical data)
            features["total_price"] = market.total_outcome_price
            features["price_efficiency"] = abs(market.total_outcome_price - 1.0)
            
            return features
            
        except Exception as e:
            logger.warning(f"Error extracting features for {market.id}: {e}")
            return None
    
    def _prepare_feature_vector(
        self,
        features: Dict[str, float],
    ) -> Optional[np.ndarray]:
        """Convert feature dict to numpy array."""
        if not self._feature_names:
            return None
        
        try:
            vector = [features.get(name, 0.0) for name in self._feature_names]
            return np.array(vector).reshape(1, -1)
        except Exception as e:
            logger.warning(f"Error preparing feature vector: {e}")
            return None
    
    # -------------------------------------------------------------------------
    # Model training
    # -------------------------------------------------------------------------
    
    def train_models(
        self,
        training_data: pd.DataFrame,
        target_column: str = "outcome",
    ) -> Dict[str, float]:
        """
        Train the ensemble of models.
        
        Args:
            training_data: DataFrame with features and outcomes
            target_column: Name of the target column (0 or 1)
            
        Returns:
            Dictionary with training metrics
        """
        logger.info(f"Training models on {len(training_data)} samples")
        
        # Separate features and target
        self._feature_names = [
            col for col in training_data.columns
            if col != target_column
        ]
        
        X = training_data[self._feature_names].values
        y = training_data[target_column].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train ensemble
        self._models = []
        self._model_weights = []
        
        # Model 1: Random Forest
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        rf.fit(X_train, y_train)
        rf_accuracy = accuracy_score(y_test, rf.predict(X_test))
        self._models.append(rf)
        self._model_weights.append(rf_accuracy)
        
        # Model 2: Gradient Boosting
        gb = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42
        )
        gb.fit(X_train, y_train)
        gb_accuracy = accuracy_score(y_test, gb.predict(X_test))
        self._models.append(gb)
        self._model_weights.append(gb_accuracy)
        
        # Normalize weights
        total_weight = sum(self._model_weights)
        self._model_weights = [w / total_weight for w in self._model_weights]
        
        self._last_train_time = datetime.utcnow()
        
        # Evaluate ensemble
        ensemble_probs = self._ensemble_predict_proba(X_test)
        ensemble_preds = (ensemble_probs > 0.5).astype(int)
        ensemble_accuracy = accuracy_score(y_test, ensemble_preds)
        brier = brier_score_loss(y_test, ensemble_probs)
        
        metrics = {
            "rf_accuracy": rf_accuracy,
            "gb_accuracy": gb_accuracy,
            "ensemble_accuracy": ensemble_accuracy,
            "brier_score": brier,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        }
        
        logger.info(f"Training complete: {metrics}")
        return metrics
    
    def _ensemble_predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get weighted ensemble probability predictions."""
        if not self._models:
            return np.full(len(X), 0.5)
        
        probs = np.zeros(len(X))
        
        for model, weight in zip(self._models, self._model_weights):
            try:
                model_probs = model.predict_proba(X)[:, 1]
                probs += weight * model_probs
            except Exception as e:
                logger.warning(f"Model prediction failed: {e}")
        
        return probs
    
    def predict_probability(self, market: Market) -> Optional[float]:
        """
        Predict the probability of YES outcome using ensemble.
        
        Args:
            market: Market to predict
            
        Returns:
            Predicted probability (0 to 1) or None if prediction fails
        """
        # Check cache
        cached = self._predictions_cache.get(market.id)
        if cached:
            prob, timestamp = cached
            if datetime.utcnow() - timestamp < self._cache_ttl:
                return prob
        
        if not self._models:
            logger.warning("No trained models available")
            return None
        
        # Extract features
        features = self.extract_features(market)
        if not features:
            return None
        
        # Prepare feature vector
        X = self._prepare_feature_vector(features)
        if X is None:
            return None
        
        # Predict
        try:
            prob = float(self._ensemble_predict_proba(X)[0])
            
            # Cache result
            self._predictions_cache[market.id] = (prob, datetime.utcnow())
            
            return prob
            
        except Exception as e:
            logger.warning(f"Prediction failed for {market.id}: {e}")
            return None
    
    def calculate_edge(self, market: Market) -> Optional[Tuple[float, str]]:
        """
        Calculate the edge for a market.
        
        Args:
            market: Market to analyze
            
        Returns:
            Tuple of (edge, direction) where direction is "BUY" or "SELL"
            Edge is positive when model sees opportunity
        """
        model_prob = self.predict_probability(market)
        if model_prob is None:
            return None
        
        market_price = market.yes_price
        if market_price is None:
            return None
        
        edge = model_prob - market_price
        
        if edge > 0:
            # Model thinks YES is underpriced
            return (edge, "BUY")
        else:
            # Model thinks YES is overpriced (NO is underpriced)
            return (-edge, "SELL")
    
    def kelly_criterion(
        self,
        edge: float,
        odds: float,
        fraction: float = 0.25,
    ) -> float:
        """
        Calculate optimal bet size using Kelly Criterion.
        
        Args:
            edge: Probability edge (model_prob - market_prob)
            odds: Decimal odds (1 / price)
            fraction: Kelly fraction (default 0.25 for safety)
            
        Returns:
            Fraction of bankroll to bet
        """
        if odds <= 1:
            return 0.0
        
        # Kelly formula: f = edge / (odds - 1)
        # But we need to be careful with interpretation
        kelly = edge / (odds - 1) if odds > 1 else 0
        
        # Apply fractional Kelly for safety
        return max(0, min(kelly * fraction, 0.2))  # Cap at 20%
    
    # -------------------------------------------------------------------------
    # Strategy implementation
    # -------------------------------------------------------------------------
    
    def scan_opportunities(self) -> List[StrategySignal]:
        """
        Scan markets for AI-detected opportunities.
        
        Returns:
            List of StrategySignal objects
        """
        signals: List[StrategySignal] = []
        
        if not self._models:
            logger.warning("No trained models - cannot scan for opportunities")
            return signals
        
        # Check if retraining is needed
        if self._last_train_time:
            days_since_train = (datetime.utcnow() - self._last_train_time).days
            if days_since_train >= self.retrain_days:
                logger.warning(
                    f"Models are {days_since_train} days old, "
                    f"consider retraining (threshold: {self.retrain_days} days)"
                )
        
        try:
            # Fetch active markets
            markets = self.gamma.get_markets(
                limit=100,
                closed=False,
                active=True,
                liquidity_min=100.0,
                order="volume",
            )
            
            logger.debug(f"Scanning {len(markets)} markets for AI signals")
            
            for market in markets:
                # Skip non-binary markets (more complex)
                if not market.is_binary:
                    continue
                
                # Calculate edge
                edge_result = self.calculate_edge(market)
                if edge_result is None:
                    continue
                
                edge, direction = edge_result
                
                # Check if edge exceeds threshold
                if edge >= self.min_edge:
                    model_prob = self.predict_probability(market)
                    market_price = market.yes_price or 0.5
                    
                    # Calculate confidence (inverse of uncertainty)
                    confidence = min(edge / 0.3, 1.0)  # Normalize to 0-1
                    
                    # Calculate suggested size using Kelly
                    if direction == "BUY":
                        odds = 1 / market_price if market_price > 0 else 1
                    else:
                        odds = 1 / (1 - market_price) if market_price < 1 else 1
                    
                    kelly_size = self.kelly_criterion(edge, odds)
                    suggested_size = kelly_size * self.settings.risk.max_position_size
                    
                    signal = StrategySignal(
                        strategy_name=self.name,
                        market=market,
                        action=direction,
                        outcome="Yes" if direction == "BUY" else "No",
                        confidence=confidence,
                        suggested_size=suggested_size,
                        suggested_price=market_price if direction == "BUY" else (1 - market_price),
                        reason=(
                            f"AI model predicts {model_prob:.2%} vs market {market_price:.2%}. "
                            f"Edge: {edge:.2%}"
                        ),
                        model_probability=model_prob,
                        edge=edge,
                    )
                    
                    signals.append(signal)
                    logger.info(
                        f"AI signal: {direction} '{market.question[:40]}...' "
                        f"Edge: {edge:.2%}, Confidence: {confidence:.2f}"
                    )
            
            return signals
            
        except Exception as e:
            logger.error(f"Error scanning for AI signals: {e}")
            return []
    
    def execute_trade(
        self,
        opportunity: StrategySignal,
    ) -> Optional[OrderResponse]:
        """
        Execute trade based on AI signal.
        
        Args:
            opportunity: StrategySignal to execute
            
        Returns:
            OrderResponse if successful
        """
        market = opportunity.market
        
        # Determine which token to trade
        if opportunity.action == "BUY":
            token_id = market.yes_token_id
            side = "BUY"
        else:
            token_id = market.no_token_id
            side = "BUY"  # Buying NO is equivalent to selling YES
        
        if not token_id:
            logger.warning(f"No token ID for {opportunity.outcome}")
            return None
        
        # Calculate size
        size = opportunity.suggested_size or (
            self.settings.risk.max_position_size * 0.1
        )
        size = min(size, self.settings.risk.max_position_size)
        
        logger.info(
            f"{'[DRY RUN] ' if self.dry_run else ''}"
            f"Executing AI trade: {side} ${size:.2f} on '{market.question[:40]}...' "
            f"Reason: {opportunity.reason}"
        )
        
        if self.dry_run:
            return OrderResponse(
                order_id=f"dry_run_ai_{market.id}",
                status="FILLED",
                filled_size=size,
                message=f"Dry run - {opportunity.reason}",
            )
        
        try:
            # Get current price
            price = self.clob.get_price(token_id, side)
            
            # Place limit order slightly above current price
            limit_price = min(price + 0.01, 0.99)
            
            response = self.clob.place_limit_order(
                token_id=token_id,
                side=side,
                price=limit_price,
                size=size / limit_price,  # Convert dollars to shares
                order_type=OrderType.GTC,
            )
            
            return response
            
        except Exception as e:
            logger.error(f"Failed to execute AI trade: {e}")
            return None
    
    # -------------------------------------------------------------------------
    # Model persistence
    # -------------------------------------------------------------------------
    
    def save_models(self, path: Optional[Path] = None) -> None:
        """Save trained models to disk."""
        path = path or self.model_dir / "ai_models.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "models": self._models,
            "weights": self._model_weights,
            "feature_names": self._feature_names,
            "train_time": self._last_train_time,
        }
        
        with open(path, "wb") as f:
            pickle.dump(data, f)
        
        logger.info(f"Models saved to {path}")
    
    def load_models(self, path: Optional[Path] = None) -> bool:
        """Load trained models from disk."""
        path = path or self.model_dir / "ai_models.pkl"
        
        if not path.exists():
            logger.warning(f"Model file not found: {path}")
            return False
        
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            
            self._models = data["models"]
            self._model_weights = data["weights"]
            self._feature_names = data["feature_names"]
            self._last_train_time = data.get("train_time")
            
            logger.info(f"Models loaded from {path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            return False
    
    # -------------------------------------------------------------------------
    # Utilities
    # -------------------------------------------------------------------------
    
    def get_model_status(self) -> Dict[str, Any]:
        """Get status of the AI models."""
        return {
            "models_loaded": len(self._models) > 0,
            "num_models": len(self._models),
            "model_weights": self._model_weights,
            "feature_count": len(self._feature_names),
            "last_train_time": (
                self._last_train_time.isoformat() if self._last_train_time else None
            ),
            "days_since_train": (
                (datetime.utcnow() - self._last_train_time).days
                if self._last_train_time else None
            ),
            "predictions_cached": len(self._predictions_cache),
        }
    
    def create_training_data_from_resolved(
        self,
        days_back: int = 90,
    ) -> pd.DataFrame:
        """
        Create training data from resolved markets.
        
        This fetches resolved markets and creates a training dataset.
        Note: Requires historical price data which may not be available
        from the API directly.
        
        Args:
            days_back: Days of historical data to use
            
        Returns:
            DataFrame suitable for training
        """
        logger.info(f"Creating training data from last {days_back} days")
        
        # Fetch resolved markets
        markets = self.gamma.get_markets(
            limit=500,
            closed=True,
            order="volume",
        )
        
        training_records = []
        
        for market in markets:
            if not market.is_binary:
                continue
            
            if market.winning_outcome is None:
                continue
            
            # Extract features
            features = self.extract_features(market)
            if not features:
                continue
            
            # Add outcome
            outcome = 1 if market.winning_outcome.lower() == "yes" else 0
            features["outcome"] = outcome
            
            training_records.append(features)
        
        df = pd.DataFrame(training_records)
        logger.info(f"Created training dataset with {len(df)} samples")
        
        return df
