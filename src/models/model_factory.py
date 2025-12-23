"""
Model factory module.

This module provides a factory class for creating different types of models
for stock price prediction.
"""

import logging
import os
from pathlib import Path

# Set up paths
root_dir = Path(__file__).resolve().parent.parent.parent
import sys
sys.path.append(str(root_dir))

try:
    from src.utils.logger import get_logger
    from src.models.linear_model import LinearModel
    from src.models.random_forest_model import RandomForestModel
    from src.models.xgboost_model import XGBoostModel
    from src.models.lstm_model import LSTMModel
    from src.models.ensemble_model import EnsembleModel
    from src.models.garch_model import GARCHModel
    from src.models.prophet_model import ProphetModel
    from src.models.gradient_boosting_model import GradientBoostingModel
except ImportError as e:
    print(f"Error importing model modules: {e}")


logger = get_logger(__name__)


class ModelFactory:
    """Factory class for creating prediction models."""
    
    def __init__(self):
        """Initialize the ModelFactory."""
        self.models_dir = os.path.join(root_dir, 'models')
        os.makedirs(self.models_dir, exist_ok=True)
    
    def create_model(self, model_type):
        """
        Create a model of the specified type.
        
        Args:
            model_type (str): Type of model to create
                ('linear', 'random_forest', 'xgboost', 'lstm', 'ensemble')
        
        Returns:
            object: Model instance
        """
        logger.info(f"Creating model of type: {model_type}")
        
        if model_type == 'linear':
            return LinearModel(self.models_dir)
        elif model_type == 'random_forest':
            return RandomForestModel(self.models_dir)
        elif model_type == 'xgboost':
            return XGBoostModel(self.models_dir)
        elif model_type == 'lstm':
            return LSTMModel(self.models_dir)
        elif model_type == 'ensemble':
            return EnsembleModel(self.models_dir)
        elif model_type == 'garch':
            return GARCHModel(self.models_dir)
        elif model_type == 'prophet':
            return ProphetModel(self.models_dir)
        elif model_type == 'gradient_boosting':
            return GradientBoostingModel(self.models_dir)
        else:
            error_msg = f"Unsupported model type: {model_type}"
            logger.error(error_msg)
            raise ValueError(error_msg)