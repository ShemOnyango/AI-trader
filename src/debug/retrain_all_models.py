"""
Retrain all ML models defined in ModelFactory for a list of symbols.
"""

from src.utils.logger import get_logger
from src.models.model_factory import ModelFactory
import os
import json

logger = get_logger(__name__)

def validate_metadata(model_dir, symbol):
    """Check if metadata.json has feature_columns"""
    metadata_path = os.path.join(model_dir, symbol, "metadata.json")
    if not os.path.exists(metadata_path):
        logger.error(f"[{symbol}] ❌ Missing metadata.json in {model_dir}")
        return False
    try:
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        if "target_column" not in metadata:
            logger.error(f"[{symbol}] ❌ 'target_columns' missing in metadata.json")
            return False
        logger.info(f"[{symbol}] ✅ Metadata validated")
        return True
    except Exception as e:
        logger.error(f"[{symbol}] ❌ Error reading metadata.json: {e}")
        return False

def retrain_model(model_type, symbols):
    logger.info(f"🚀 Retraining model: {model_type}")
    factory = ModelFactory()
    model = factory.create_model(model_type)
    
    try:
        results = model.train(symbols=symbols, period="10y", interval="1d", data_type="stock")
    except Exception as e:
        logger.error(f"❌ Training failed for {model_type}: {e}")
        return

    model_dir = os.path.join("models", f"{model_type}_model")
    for symbol in symbols:
        validate_metadata(model_dir, symbol)

def main():
    # List of symbols to train
    symbols = ["AAPL", "MSFT", "GOOG"]

    # List of model types registered in your ModelFactory
    model_types = [
        #"random_forest",
        #"gradient_boosting",
        #"lstm",
        "xgboost",  # Uncomment if implemented
        #"ensemble",
        #"garch",
        #"prophet", 
        #"linear",  # Uncomment if implemented
        
    ]

    for model_type in model_types:
        retrain_model(model_type, symbols)

if __name__ == "__main__":
    main()
