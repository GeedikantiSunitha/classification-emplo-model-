#!/usr/bin/env python3
"""
Simple test runner for employment model tests
"""

import sys
import traceback
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from test_employment_model import (
    create_sample_data,
    test_successful_model_training,
    test_prediction_with_valid_input,
    test_handling_unseen_category,
    test_training_with_missing_data
)

def create_pipeline():
    """Create and return a trained pipeline"""
    df = create_sample_data()
    X = df[['freq', 'nace_r2', 'indic_sb', 'unit', 'geo', 'year']]
    y = df['label']

    preprocessor = ColumnTransformer(transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['freq', 'nace_r2', 'indic_sb', 'unit', 'geo']),
        ('num', 'passthrough', ['year'])
    ])

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(random_state=42))
    ])

    pipeline.fit(X, y)
    return pipeline

def run_test(test_name, test_func, *args):
    """Run a single test and report results"""
    print(f"\n{'='*50}")
    print(f"Running: {test_name}")
    print(f"{'='*50}")
    
    try:
        test_func(*args)
        print(f"✅ PASSED: {test_name}")
        return True
    except Exception as e:
        print(f"❌ FAILED: {test_name}")
        print(f"Error: {str(e)}")
        print("Traceback:")
        traceback.print_exc()
        return False

def main():
    """Run all employment model tests"""
    print("🧪 Employment Model Test Suite")
    print("=" * 50)
    
    # Create sample data
    print("\n📊 Creating sample data...")
    try:
        df = create_sample_data()
        print(f"✅ Sample data created with {len(df)} rows")
        print(f"   Columns: {list(df.columns)}")
    except Exception as e:
        print(f"❌ Failed to create sample data: {e}")
        return
    
    # Create pipeline
    print("\n🔧 Creating pipeline...")
    try:
        pipeline = create_pipeline()
        print("✅ Pipeline created successfully")
    except Exception as e:
        print(f"❌ Failed to create pipeline: {e}")
        return
    
    # Run tests
    tests = [
        ("Model Training", test_successful_model_training, pipeline),
        ("Valid Input Prediction", test_prediction_with_valid_input, pipeline),
        ("Unseen Category Handling", test_handling_unseen_category, pipeline),
        ("Missing Data Training", test_training_with_missing_data),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func, *args in tests:
        if run_test(test_name, test_func, *args):
            passed += 1
    
    # Summary
    print(f"\n{'='*50}")
    print(f"📋 TEST SUMMARY")
    print(f"{'='*50}")
    print(f"Passed: {passed}/{total}")
    print(f"Failed: {total - passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed!")
        return 0
    else:
        print("⚠️  Some tests failed!")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 