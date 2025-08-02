#!/usr/bin/env python3
"""
Employment Model Command Line Interface
A simple CLI to interact with the employment change prediction model.
"""

import pandas as pd
from employment_model import EmploymentModel
import os

def clear_screen():
    """Clear the terminal screen"""
    os.system('cls' if os.name == 'nt' else 'clear')

def print_header():
    """Print the application header"""
    print("=" * 60)
    print("🏢 EMPLOYMENT CHANGE PREDICTION MODEL")
    print("=" * 60)

def print_menu():
    """Print the main menu"""
    print("\n📋 MAIN MENU:")
    print("1. 🚀 Train Model")
    print("2. 🎯 Make Prediction")
    print("3. 📊 View Model Performance")
    print("4. 🏆 View Feature Importance")
    print("5. 📈 View Sample Predictions")
    print("6. 🔍 Model Information")
    print("7. 🧪 Run All Tests")
    print("8. ❌ Exit")
    print("-" * 60)

def train_model(model):
    """Train the model"""
    print("\n🔄 Training model...")
    try:
        results = model.train()
        print("✅ Model trained successfully!")
        print(f"📊 Training samples: {len(results['X_train'])}")
        print(f"📊 Test samples: {len(results['X_test'])}")
        return results
    except Exception as e:
        print(f"❌ Error training model: {e}")
        return None

def make_prediction(model):
    """Make a prediction with user input"""
    print("\n🎯 MAKE PREDICTION")
    print("-" * 40)
    
    # Get user input
    print("\nSelect parameters:")
    
    freq = input("Frequency (A/Q/M) [A]: ").strip().upper() or 'A'
    print("Industry codes: B-S_X_O, C, D, E, F, G, H, I, J, K")
    nace_r2 = input("Industry (NACE) [C]: ").strip() or 'C'
    print("Indicators: V16110, V16120, V16130, V16140")
    indic_sb = input("Indicator [V16110]: ").strip() or 'V16110'
    print("Units: PC_TOT, PC_IND, PC_SERV")
    unit = input("Unit [PC_TOT]: ").strip() or 'PC_TOT'
    print("Countries: AT, BE, CY, CZ, DE, DK, EE, ES, FI, FR, GR, HR, HU, IE, IT, LT, LU, LV, MT, NL, PL, PT, RO, SE, SI, SK")
    geo = input("Country [DE]: ").strip().upper() or 'DE'
    
    try:
        year = int(input("Year (2010-2024) [2023]: ").strip() or '2023')
    except ValueError:
        year = 2023
    
    input_data = {
        'freq': freq,
        'nace_r2': nace_r2,
        'indic_sb': indic_sb,
        'unit': unit,
        'geo': geo,
        'year': year
    }
    
    try:
        result = model.predict(input_data)
        prediction = "📈 POSITIVE" if result['predictions'][0] == 1 else "📉 NEGATIVE"
        confidence = result['positive_probability'][0]
        
        print(f"\n🎯 PREDICTION RESULT:")
        print(f"   Prediction: {prediction} employment change")
        print(f"   Confidence: {confidence:.1%}")
        print(f"\n📋 Input Summary:")
        for key, value in input_data.items():
            print(f"   {key}: {value}")
            
    except Exception as e:
        print(f"❌ Error making prediction: {e}")

def view_performance(results):
    """View model performance"""
    if not results:
        print("❌ Model not trained yet. Please train the model first.")
        return
    
    print("\n📊 MODEL PERFORMANCE")
    print("-" * 40)
    print("Classification Report:")
    print(results['classification_report'])
    
    print("\nConfusion Matrix:")
    cm = results['confusion_matrix']
    print("          Predicted")
    print("Actual    Negative  Positive")
    print(f"Negative  {cm[0][0]:>8}  {cm[0][1]:>8}")
    print(f"Positive  {cm[1][0]:>8}  {cm[1][1]:>8}")

def view_feature_importance(model):
    """View feature importance"""
    try:
        model_info = model.get_model_info()
        importance_df = model_info['feature_importance']
        
        print("\n🏆 FEATURE IMPORTANCE")
        print("-" * 40)
        print("Top 15 Most Important Features:")
        print("-" * 50)
        
        for i, (_, row) in enumerate(importance_df.head(15).iterrows(), 1):
            print(f"{i:2d}. {row['feature']:<30} {row['importance']:.4f}")
            
    except Exception as e:
        print(f"❌ Error viewing feature importance: {e}")

def view_sample_predictions(model):
    """View sample predictions"""
    print("\n📈 SAMPLE PREDICTIONS")
    print("-" * 40)
    
    sample_inputs = [
        {'name': 'German Manufacturing (2023)', 'data': {'freq': 'A', 'nace_r2': 'C', 'indic_sb': 'V16110', 'unit': 'PC_TOT', 'geo': 'DE', 'year': 2023}},
        {'name': 'French Services (2023)', 'data': {'freq': 'Q', 'nace_r2': 'G', 'indic_sb': 'V16120', 'unit': 'PC_SERV', 'geo': 'FR', 'year': 2023}},
        {'name': 'Italian Construction (2022)', 'data': {'freq': 'A', 'nace_r2': 'F', 'indic_sb': 'V16130', 'unit': 'PC_IND', 'geo': 'IT', 'year': 2022}},
        {'name': 'Spanish Transport (2023)', 'data': {'freq': 'M', 'nace_r2': 'H', 'indic_sb': 'V16140', 'unit': 'PC_TOT', 'geo': 'ES', 'year': 2023}},
    ]
    
    for sample in sample_inputs:
        try:
            result = model.predict(sample['data'])
            prediction = "📈 Positive" if result['predictions'][0] == 1 else "📉 Negative"
            confidence = result['positive_probability'][0]
            
            print(f"\n{sample['name']}:")
            print(f"   Prediction: {prediction}")
            print(f"   Confidence: {confidence:.1%}")
            
        except Exception as e:
            print(f"\n{sample['name']}: ❌ Error - {e}")

def view_model_info(model):
    """View model information"""
    try:
        model_info = model.get_model_info()
        
        print("\n🔍 MODEL INFORMATION")
        print("-" * 40)
        print(f"Model Type: {model_info['model_type']}")
        print(f"Number of Trees: {model_info['n_estimators']}")
        print(f"Max Depth: {model_info['max_depth']}")
        print(f"Number of Features: {model_info['n_features']}")
        
    except Exception as e:
        print(f"❌ Error viewing model info: {e}")

def run_tests():
    """Run all tests"""
    print("\n🧪 RUNNING TESTS")
    print("-" * 40)
    
    try:
        from run_tests import main as run_test_main
        run_test_main()
    except Exception as e:
        print(f"❌ Error running tests: {e}")

def main():
    """Main application loop"""
    model = EmploymentModel()
    results = None
    
    while True:
        clear_screen()
        print_header()
        print_menu()
        
        choice = input("\nEnter your choice (1-8): ").strip()
        
        if choice == '1':
            results = train_model(model)
            input("\nPress Enter to continue...")
            
        elif choice == '2':
            if model.pipeline is None:
                print("❌ Model not trained yet. Please train the model first.")
                input("\nPress Enter to continue...")
            else:
                make_prediction(model)
                input("\nPress Enter to continue...")
                
        elif choice == '3':
            view_performance(results)
            input("\nPress Enter to continue...")
            
        elif choice == '4':
            if model.pipeline is None:
                print("❌ Model not trained yet. Please train the model first.")
                input("\nPress Enter to continue...")
            else:
                view_feature_importance(model)
                input("\nPress Enter to continue...")
                
        elif choice == '5':
            if model.pipeline is None:
                print("❌ Model not trained yet. Please train the model first.")
                input("\nPress Enter to continue...")
            else:
                view_sample_predictions(model)
                input("\nPress Enter to continue...")
                
        elif choice == '6':
            if model.pipeline is None:
                print("❌ Model not trained yet. Please train the model first.")
                input("\nPress Enter to continue...")
            else:
                view_model_info(model)
                input("\nPress Enter to continue...")
                
        elif choice == '7':
            run_tests()
            input("\nPress Enter to continue...")
            
        elif choice == '8':
            print("\n👋 Thank you for using the Employment Model!")
            break
            
        else:
            print("❌ Invalid choice. Please enter a number between 1-8.")
            input("\nPress Enter to continue...")

if __name__ == "__main__":
    main() 