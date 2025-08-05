"""
Basic Tests for mfGARCH Package

This module contains basic unit tests for the mfgarch package functionality.
"""

import unittest
import numpy as np
import pandas as pd
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mfgarch.data.loader import create_sample_data, load_sample_data
from mfgarch.utils.weighting import calculate_phi, calculate_tau
from mfgarch.utils.validation import validate_data, validate_parameters
from mfgarch.utils.helpers import prepare_data, calculate_variance_ratio
from mfgarch.simulation.simulate import simulate_mfgarch, simulate_simple_garch


class TestDataLoader(unittest.TestCase):
    """Test data loading functionality"""
    
    def test_create_sample_data_basic(self):
        """Test basic sample data creation"""
        data = create_sample_data('basic', n_obs=100, seed=42)
        
        self.assertIsInstance(data, pd.DataFrame)
        self.assertEqual(len(data), 100)
        self.assertIn('date', data.columns)
        self.assertIn('return', data.columns)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(data['date']))
        self.assertTrue(pd.api.types.is_numeric_dtype(data['return']))
    
    def test_create_sample_data_with_covariate(self):
        """Test sample data creation with covariate"""
        data = create_sample_data('with_covariate', n_obs=100, seed=42)
        
        self.assertIsInstance(data, pd.DataFrame)
        self.assertEqual(len(data), 100)
        self.assertIn('covariate', data.columns)
        self.assertIn('week', data.columns)
    
    def test_load_sample_data(self):
        """Test loading predefined sample data"""
        data = load_sample_data('financial')
        
        self.assertIsInstance(data, pd.DataFrame)
        self.assertGreater(len(data), 1000)  # Should have substantial data
        self.assertIn('return', data.columns)
        self.assertIn('nfci', data.columns)


class TestWeightingFunctions(unittest.TestCase):
    """Test weighting scheme functions"""
    
    def test_calculate_phi_basic(self):
        """Test basic phi calculation"""
        phi = calculate_phi(w1=1.0, w2=2.0, K=5)
        
        self.assertEqual(len(phi), 5)
        self.assertAlmostEqual(np.sum(phi), 1.0, places=10)
        self.assertTrue(np.all(phi >= 0))
    
    def test_calculate_phi_parameters(self):
        """Test phi calculation with different parameters"""
        # Test different w2 values
        phi1 = calculate_phi(1.0, 1.0, 10)
        phi2 = calculate_phi(1.0, 5.0, 10)
        
        # Higher w2 should give more weight to recent lags
        self.assertGreater(phi2[0], phi1[0])
    
    def test_calculate_phi_edge_cases(self):
        """Test edge cases for phi calculation"""
        with self.assertRaises(ValueError):
            calculate_phi(0, 2.0, 5)  # w1 <= 0
        
        with self.assertRaises(ValueError):
            calculate_phi(1.0, 0, 5)  # w2 <= 0
        
        with self.assertRaises(ValueError):
            calculate_phi(1.0, 2.0, 0)  # K <= 0
    
    def test_calculate_tau(self):
        """Test tau calculation"""
        covariate = np.random.normal(0, 1, 100)
        tau = calculate_tau(covariate, m=0.0, theta=0.1, w1=1.0, w2=2.0, K=5)
        
        self.assertEqual(len(tau), len(covariate))
        self.assertTrue(np.all(tau > 0))  # Tau should be positive
    
    def test_calculate_tau_no_covariate(self):
        """Test tau calculation with K=0"""
        covariate = np.random.normal(0, 1, 100)
        tau = calculate_tau(covariate, m=1.0, theta=0.1, w1=1.0, w2=2.0, K=0)
        
        expected = np.exp(1.0)
        self.assertTrue(np.allclose(tau, expected))


class TestValidation(unittest.TestCase):
    """Test validation functions"""
    
    def setUp(self):
        """Set up test data"""
        dates = pd.date_range('2020-01-01', periods=100, freq='B')
        self.valid_data = pd.DataFrame({
            'date': dates,
            'return': np.random.normal(0, 1, 100),
            'covariate': np.random.normal(0, 1, 100)
        })
    
    def test_validate_data_valid(self):
        """Test validation with valid data"""
        # Should not raise any exceptions
        validate_data(self.valid_data, 'return', 'covariate')
    
    def test_validate_data_missing_columns(self):
        """Test validation with missing columns"""
        invalid_data = self.valid_data.drop('date', axis=1)
        
        with self.assertRaises(ValueError):
            validate_data(invalid_data, 'return', 'covariate')
    
    def test_validate_data_wrong_types(self):
        """Test validation with wrong data types"""
        invalid_data = self.valid_data.copy()
        invalid_data['date'] = invalid_data['date'].astype(str)
        
        with self.assertRaises(ValueError):
            validate_data(invalid_data, 'return', 'covariate')
    
    def test_validate_parameters(self):
        """Test parameter validation"""
        valid_params = {'alpha': 0.05, 'beta': 0.90, 'gamma': 0.05}
        
        # Should not raise exceptions
        validate_parameters(valid_params, gamma=True)
        
        # Test stationarity violation
        invalid_params = {'alpha': 0.5, 'beta': 0.6, 'gamma': 0.1}
        with self.assertRaises(ValueError):
            validate_parameters(invalid_params, gamma=True)


class TestHelperFunctions(unittest.TestCase):
    """Test helper functions"""
    
    def setUp(self):
        """Set up test data"""
        dates = pd.date_range('2020-01-01', periods=100, freq='B')
        self.data = pd.DataFrame({
            'date': dates,
            'return': np.random.normal(0, 1, 100),
            'covariate': np.random.normal(0, 1, 100),
            'week': dates
        })
    
    def test_prepare_data(self):
        """Test data preparation"""
        prepared = prepare_data(self.data, 'return', 'covariate', 'week', K=5)
        
        self.assertIsInstance(prepared, pd.DataFrame)
        self.assertEqual(len(prepared), len(self.data))
        self.assertTrue(prepared['date'].is_monotonic_increasing)
    
    def test_calculate_variance_ratio(self):
        """Test variance ratio calculation"""
        # Create mock fitted data
        fitted_data = pd.DataFrame({
            'tau': np.random.uniform(0.5, 2.0, 100),
            'g': np.random.uniform(0.5, 2.0, 100),
            'week': np.repeat(range(20), 5)
        })
        
        var_ratio = calculate_variance_ratio(fitted_data, 'week')
        
        self.assertIsInstance(var_ratio, (int, float))
        if not np.isnan(var_ratio):
            self.assertGreaterEqual(var_ratio, 0)
            self.assertLessEqual(var_ratio, 100)


class TestSimulation(unittest.TestCase):
    """Test simulation functions"""
    
    def test_simulate_simple_garch(self):
        """Test simple GARCH simulation"""
        data = simulate_simple_garch(n_obs=100, seed=42)
        
        self.assertIsInstance(data, pd.DataFrame)
        self.assertEqual(len(data), 100)
        self.assertIn('return', data.columns)
        self.assertIn('g', data.columns)
        self.assertTrue(np.all(data['g'] > 0))  # Variance should be positive
    
    def test_simulate_mfgarch(self):
        """Test GARCH-MIDAS simulation"""
        data = simulate_mfgarch(
            n_days=100,
            alpha=0.05,
            beta=0.90,
            gamma=0.05,
            K=5,
            seed=42
        )
        
        self.assertIsInstance(data, pd.DataFrame)
        self.assertEqual(len(data), 100)
        self.assertIn('return', data.columns)
        self.assertIn('tau', data.columns)
        self.assertIn('g', data.columns)
        self.assertTrue(np.all(data['tau'] > 0))
        self.assertTrue(np.all(data['g'] > 0))
    
    def test_simulation_parameters(self):
        """Test simulation with different parameters"""
        # Test with different parameter values
        data1 = simulate_mfgarch(n_days=50, theta=0.1, K=3, seed=42)
        data2 = simulate_mfgarch(n_days=50, theta=0.5, K=3, seed=42)
        
        # Different theta should produce different results
        self.assertFalse(np.allclose(data1['tau'], data2['tau']))


class TestIntegration(unittest.TestCase):
    """Integration tests"""
    
    def test_full_workflow(self):
        """Test complete workflow from data to estimation"""
        # This is a simplified integration test
        # Full estimation testing would require the complete optimizer
        
        # 1. Create data
        data = create_sample_data('with_covariate', n_obs=200, seed=42)
        
        # 2. Validate data
        validate_data(data, 'return', 'covariate', 'week')
        
        # 3. Prepare data
        prepared = prepare_data(data, 'return', 'covariate', 'week', K=5)
        
        # 4. Calculate weighting scheme
        phi = calculate_phi(1.0, 2.0, 5)
        
        # 5. Calculate tau (simplified)
        tau = calculate_tau(prepared['covariate'], 0.0, 0.1, 1.0, 2.0, 5)
        
        # All steps should complete without errors
        self.assertIsInstance(prepared, pd.DataFrame)
        self.assertEqual(len(phi), 5)
        self.assertEqual(len(tau), len(prepared))


def run_tests():
    """Run all tests"""
    # Create test suite
    test_classes = [
        TestDataLoader,
        TestWeightingFunctions,
        TestValidation,
        TestHelperFunctions,
        TestSimulation,
        TestIntegration
    ]
    
    suite = unittest.TestSuite()
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    if success:
        print("\nAll tests passed!")
    else:
        print("\nSome tests failed!")
        exit(1) 