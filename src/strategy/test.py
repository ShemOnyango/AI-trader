import unittest
from unittest.mock import MagicMock, patch, call
import pandas as pd
import numpy as np
from datetime import datetime
from src.strategy.ml_strategy import MLStrategy

class TestMLStrategy(unittest.TestCase):
    def setUp(self):
        # Mock the base logger to prevent actual logging during tests
        self.logger_mock = MagicMock()
        self.logger_patch = patch('ml_strategy.logger', self.logger_mock)
        self.logger_patch.start()

        # Mock the ModelFactory
        self.model_factory_mock = MagicMock()
        self.model_factory_patch = patch('ml_strategy.ModelFactory', return_value=self.model_factory_mock)
        self.model_factory_patch.start()

        # Initialize strategy with default parameters
        self.strategy = MLStrategy()

    def tearDown(self):
        self.model_factory_patch.stop()
        self.logger_patch.stop()

    def test_initialization(self):
        self.assertEqual(self.strategy.name, "ML_Random_forest")
        self.assertEqual(self.strategy.model_type, 'random_forest')
        self.assertEqual(self.strategy.threshold, 0.01)
        self.assertEqual(self.strategy.stop_loss_pct, 0.02)
        self.assertEqual(self.strategy.take_profit_pct, 0.04)
        self.assertEqual(self.strategy.models, {})

    def test_load_model_success(self):
        # Setup mock model
        mock_model = MagicMock()
        mock_model.load.return_value = True
        self.model_factory_mock.create_model.return_value = mock_model

        # Test model loading
        result = self.strategy._load_model('AAPL')
        self.assertTrue(result)
        self.assertIn('AAPL', self.strategy.models)
        self.model_factory_mock.create_model.assert_called_with('random_forest')
        mock_model.load.assert_called_with('AAPL')

    def test_load_model_failure(self):
        # Setup mock model that fails to load
        mock_model = MagicMock()
        mock_model.load.return_value = False
        self.model_factory_mock.create_model.return_value = mock_model

        # Test model loading failure
        result = self.strategy._load_model('AAPL')
        self.assertFalse(result)
        self.assertNotIn('AAPL', self.strategy.models)
        self.logger_mock.error.assert_called_with("Failed to load random_forest model for AAPL")

    def test_generate_signals_no_data(self):
        # Test with no data for a symbol
        signals = self.strategy.generate_signals({'AAPL': None})
        self.assertEqual(signals['AAPL'].empty, True)
        self.logger_mock.warning.assert_called_with("No data available for AAPL")

    def test_generate_signals_model_load_failure(self):
        # Setup model load failure
        self.strategy._load_model = MagicMock(return_value=False)
        
        # Test signal generation with model load failure
        data = {'AAPL': pd.DataFrame({'close': [100]})}
        signals = self.strategy.generate_signals(data)
        self.assertEqual(signals['AAPL'].empty, True)
        self.strategy._load_model.assert_called_with('AAPL')

    @patch('ml_strategy.TechnicalAnalyzer')
    def test_generate_signals_success(self, mock_tech_analyzer):
        # Setup mock data and model
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.015, -0.005, 0.03])
        self.strategy.models['AAPL'] = mock_model
        self.strategy._load_model = MagicMock(return_value=True)
        
        # Create test data
        dates = pd.date_range(end=datetime.today(), periods=5)
        data = {'AAPL': pd.DataFrame({
            'close': [100, 101, 102, 103, 104],
            'open': [99, 100, 101, 102, 103],
            'high': [101, 102, 103, 104, 105],
            'low': [98, 99, 100, 101, 102],
            'volume': [10000, 11000, 12000, 13000, 14000]
        }, index=dates)}
        
        # Setup technical analyzer mock
        mock_tech_analyzer.return_value.calculate_indicators.return_value = data['AAPL'].iloc[2:]
        
        # Generate signals
        signals = self.strategy.generate_signals(data)
        signal_df = signals['AAPL']
        
        # Verify signals
        expected_signals = ['buy', 'hold', 'buy']
        self.assertListEqual(signal_df['signal'].tolist(), expected_signals)
        
        # Verify stop loss and take profit for buy signals
        self.assertEqual(signal_df['stop_loss'].iloc[0], 102 * 0.98)
        self.assertEqual(signal_df['take_profit'].iloc[0], 102 * 1.04)
        self.assertTrue(pd.isna(signal_df['stop_loss'].iloc[1]))  # hold signal
        self.assertEqual(signal_df['stop_loss'].iloc[2], 104 * 0.98)

    @patch('ml_strategy.TechnicalAnalyzer')
    def test_generate_signals_lstm_model(self, mock_tech_analyzer):
        # Configure as LSTM model
        self.strategy.model_type = 'lstm'
        
        # Setup mock data and model
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([105, 103, 108])  # predicted prices
        self.strategy.models['AAPL'] = mock_model
        self.strategy._load_model = MagicMock(return_value=True)
        
        # Create test data
        dates = pd.date_range(end=datetime.today(), periods=5)
        data = {'AAPL': pd.DataFrame({
            'close': [100, 101, 102, 103, 104],
        }, index=dates)}
        
        # Setup technical analyzer mock
        mock_tech_analyzer.return_value.calculate_indicators.return_value = data['AAPL'].iloc[2:]
        
        # Generate signals
        signals = self.strategy.generate_signals(data)
        signal_df = signals['AAPL']
        
        # Verify predicted returns
        expected_returns = [(105-102)/102, (103-103)/103, (108-104)/104]
        np.testing.assert_array_almost_equal(
            signal_df['predicted_return'].values, 
            expected_returns,
            decimal=5
        )

    def test_train_models(self):
        # Setup mock model
        mock_model = MagicMock()
        mock_model.train.return_value = {'GOOG': 'success', 'MSFT': 'success'}
        self.model_factory_mock.create_model.return_value = mock_model
        
        # Train models
        results = self.strategy.train_models(['GOOG', 'MSFT'], period='1y', interval='1h')
        
        # Verify training
        mock_model.train.assert_called_with(['GOOG', 'MSFT'], period='1y', interval='1h')
        self.assertEqual(self.strategy.models['GOOG'], mock_model)
        self.assertEqual(self.strategy.models['MSFT'], mock_model)
        self.assertEqual(results, {'GOOG': 'success', 'MSFT': 'success'})

if __name__ == '__main__':
    unittest.main()