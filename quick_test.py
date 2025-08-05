#!/usr/bin/env python3
"""
Quick Test Script for mfGARCH Package

This script performs a quick test of the basic functionality
to ensure the package is working correctly.
"""

import sys
import os
import numpy as np
import pandas as pd

# Add the package to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test that basic imports work"""
    print("Testing imports...")
    
    try:
        from mfgarch.data.loader import create_sample_data, load_sample_data
        print("✓ Data loader import successful")
    except ImportError as e:
        print(f"✗ Data loader import failed: {e}")
        return False
    
    try:
        from mfgarch.utils.weighting import calculate_phi, calculate_tau
        print("✓ Weighting functions import successful")
    except ImportError as e:
        print(f"✗ Weighting functions import failed: {e}")
        return False
    
    try:
        from mfgarch.simulation.simulate import simulate_mfgarch, simulate_simple_garch
        print("✓ Simulation functions import successful")
    except ImportError as e:
        print(f"✗ Simulation functions import failed: {e}")
        return False
    
    try:
        from mfgarch.utils.validation import validate_data
        print("✓ Validation functions import successful")
    except ImportError as e:
        print(f"✗ Validation functions import failed: {e}")
        return False
    
    return True


def test_data_creation():
    """Test data creation functionality"""
    print("\nTesting data creation...")
    
    try:
        from mfgarch.data.loader import create_sample_data
        
        # Test basic data creation
        data = create_sample_data('basic', n_obs=100, seed=42)
        assert isinstance(data, pd.DataFrame), "Data should be a DataFrame"
        assert len(data) == 100, "Data should have 100 observations"
        assert 'date' in data.columns, "Data should have date column"
        assert 'return' in data.columns, "Data should have return column"
        print("✓ Basic data creation successful")
        
        # Test data with covariate
        data_cov = create_sample_data('with_covariate', n_obs=100, seed=42)
        assert 'covariate' in data_cov.columns, "Data should have covariate column"
        print("✓ Data with covariate creation successful")
        
        return True
        
    except Exception as e:
        print(f"✗ Data creation failed: {e}")
        return False


def test_weighting_functions():
    """Test weighting scheme calculations"""
    print("\nTesting weighting functions...")
    
    try:
        from mfgarch.utils.weighting import calculate_phi, calculate_tau
        
        # Test phi calculation
        phi = calculate_phi(w1=1.0, w2=2.0, K=5)
        assert len(phi) == 5, "Phi should have 5 elements"
        assert abs(np.sum(phi) - 1.0) < 1e-10, "Phi should sum to 1"
        assert np.all(phi >= 0), "All phi values should be non-negative"
        print("✓ Phi calculation successful")
        
        # Test tau calculation
        covariate = np.random.normal(0, 1, 100)
        tau = calculate_tau(covariate, m=0.0, theta=0.1, w1=1.0, w2=2.0, K=5)
        assert len(tau) == len(covariate), "Tau should have same length as covariate"
        assert np.all(tau > 0), "All tau values should be positive"
        print("✓ Tau calculation successful")
        
        return True
        
    except Exception as e:
        print(f"✗ Weighting functions failed: {e}")
        return False


def test_simulation():
    """Test simulation functionality"""
    print("\nTesting simulation functions...")
    
    try:
        from mfgarch.simulation.simulate import simulate_simple_garch, simulate_mfgarch
        
        # Test simple GARCH simulation
        garch_data = simulate_simple_garch(n_obs=100, seed=42)
        assert isinstance(garch_data, pd.DataFrame), "Should return DataFrame"
        assert len(garch_data) == 100, "Should have 100 observations"
        assert 'return' in garch_data.columns, "Should have return column"
        assert 'g' in garch_data.columns, "Should have g column"
        assert np.all(garch_data['g'] > 0), "All g values should be positive"
        print("✓ Simple GARCH simulation successful")
        
        # Test GARCH-MIDAS simulation
        midas_data = simulate_mfgarch(
            n_days=100,
            alpha=0.05,
            beta=0.90,
            gamma=0.05,
            K=5,
            seed=42
        )
        assert isinstance(midas_data, pd.DataFrame), "Should return DataFrame"
        assert len(midas_data) == 100, "Should have 100 observations"
        assert 'tau' in midas_data.columns, "Should have tau column"
        assert np.all(midas_data['tau'] > 0), "All tau values should be positive"
        print("✓ GARCH-MIDAS simulation successful")
        
        return True
        
    except Exception as e:
        print(f"✗ Simulation failed: {e}")
        return False


def test_validation():
    """Test data validation"""
    print("\nTesting validation functions...")
    
    try:
        from mfgarch.utils.validation import validate_data, validate_parameters
        from mfgarch.data.loader import create_sample_data
        
        # Test data validation
        data = create_sample_data('with_covariate', n_obs=100, seed=42)
        validate_data(data, 'return', 'covariate', 'week')  # Should not raise
        print("✓ Data validation successful")
        
        # Test parameter validation
        valid_params = {'alpha': 0.05, 'beta': 0.90, 'gamma': 0.05}
        validate_parameters(valid_params, gamma=True)  # Should not raise
        print("✓ Parameter validation successful")
        
        return True
        
    except Exception as e:
        print(f"✗ Validation failed: {e}")
        return False


def test_package_structure():
    """Test that package structure is correct"""
    print("\nTesting package structure...")
    
    # Check that main package can be imported
    try:
        import mfgarch
        print(f"✓ Package version: {mfgarch.__version__}")
        print(f"✓ Available functions: {len(mfgarch.__all__)}")
        return True
    except Exception as e:
        print(f"✗ Package import failed: {e}")
        return False


def run_quick_test():
    """Run all quick tests"""
    print("mfGARCH Python Package - Quick Test")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_package_structure,
        test_data_creation,
        test_weighting_functions,
        test_simulation,
        test_validation
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"✗ Test failed with exception: {e}")
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The package is working correctly.")
        return True
    else:
        print("⚠️  Some tests failed. Check the output above for details.")
        return False


if __name__ == "__main__":
    success = run_quick_test()
    sys.exit(0 if success else 1) 