#!/usr/bin/env python3
"""
Quick demo script to show the employment model in action
"""

from employment_model import EmploymentModel
import pandas as pd

def main():
    print("🏢 Employment Model Demo")
    print("=" * 50)
    
    # Create and train model
    print("\n1. Creating and training the model...")
    model = EmploymentModel()
    results = model.train()
    
    print(f"✅ Model trained with {len(results['X_train'])} training samples")
    print(f"📊 Test accuracy: {results['classification_report']}")
    
    # Show model info
    print("\n2. Model Information:")
    model_info = model.get_model_info()
    print(f"   Model Type: {model_info['model_type']}")
    print(f"   Number of Trees: {model_info['n_estimators']}")
    print(f"   Number of Features: {model_info['n_features']}")
    
    # Show top features
    print("\n3. Top 5 Most Important Features:")
    top_features = model_info['feature_importance'].head(5)
    for _, row in top_features.iterrows():
        print(f"   {row['feature']}: {row['importance']:.4f}")
    
    # Make some predictions
    print("\n4. Sample Predictions:")
    
    test_cases = [
        {
            'name': 'German Manufacturing (2023)',
            'data': {'freq': 'A', 'nace_r2': 'C', 'indic_sb': 'V16110', 'unit': 'PC_TOT', 'geo': 'DE', 'year': 2023}
        },
        {
            'name': 'French Services (2023)',
            'data': {'freq': 'Q', 'nace_r2': 'G', 'indic_sb': 'V16120', 'unit': 'PC_SERV', 'geo': 'FR', 'year': 2023}
        },
        {
            'name': 'Italian Construction (2022)',
            'data': {'freq': 'A', 'nace_r2': 'F', 'indic_sb': 'V16130', 'unit': 'PC_IND', 'geo': 'IT', 'year': 2022}
        }
    ]
    
    for case in test_cases:
        result = model.predict(case['data'])
        prediction = "📈 Positive" if result['predictions'][0] == 1 else "📉 Negative"
        confidence = result['positive_probability'][0]
        
        print(f"\n   {case['name']}:")
        print(f"   Prediction: {prediction}")
        print(f"   Confidence: {confidence:.1%}")
    
    print("\n5. Model Files Created:")
    print("   - employment_model.py: Main model implementation")
    print("   - model_dashboard.py: Web interface (run with: streamlit run model_dashboard.py)")
    print("   - test_employment_model.py: Test suite")
    print("   - run_tests.py: Test runner")
    
    print("\n🎉 Demo completed! You can now:")
    print("   - Run 'python employment_model.py' for a detailed demo")
    print("   - Run 'streamlit run model_dashboard.py' for the web interface")
    print("   - Run 'python run_tests.py' to run all tests")

if __name__ == "__main__":
    main() 