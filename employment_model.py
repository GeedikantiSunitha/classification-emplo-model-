#!/usr/bin/env python3
"""
Employment Change Prediction Model
A machine learning model to predict employment change (positive/negative) based on various economic indicators.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

class EmploymentModel:
    """Employment Change Prediction Model"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.pipeline = None
        self.feature_names = ['freq', 'nace_r2', 'indic_sb', 'unit', 'geo', 'year']
        self.categorical_features = ['freq', 'nace_r2', 'indic_sb', 'unit', 'geo']
        self.numerical_features = ['year']
        
    def create_sample_data(self, n_samples=100):
        """Create sample employment data for demonstration"""
        np.random.seed(self.random_state)
        
        # Sample values for each feature
        freqs = ['A', 'Q', 'M']
        nace_codes = ['B-S_X_O', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K']
        indicators = ['V16110', 'V16120', 'V16130', 'V16140']
        units = ['PC_TOT', 'PC_IND', 'PC_SERV']
        countries = ['AT', 'BE', 'CY', 'CZ', 'DE', 'DK', 'EE', 'ES', 'FI', 'FR', 
                    'GR', 'HR', 'HU', 'IE', 'IT', 'LT', 'LU', 'LV', 'MT', 'NL', 
                    'PL', 'PT', 'RO', 'SE', 'SI', 'SK']
        
        data = {
            'freq': np.random.choice(freqs, n_samples),
            'nace_r2': np.random.choice(nace_codes, n_samples),
            'indic_sb': np.random.choice(indicators, n_samples),
            'unit': np.random.choice(units, n_samples),
            'geo': np.random.choice(countries, n_samples),
            'year': np.random.randint(2010, 2024, n_samples),
            'employment_change': np.random.normal(0, 5, n_samples)  # Random employment changes
        }
        
        df = pd.DataFrame(data)
        # Create binary labels: 1 for positive change, 0 for negative
        df['label'] = (df['employment_change'] >= 0).astype(int)
        
        return df
    
    def build_pipeline(self):
        """Build the machine learning pipeline"""
        preprocessor = ColumnTransformer(transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), self.categorical_features),
            ('num', 'passthrough', self.numerical_features)
        ])
        
        self.pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                max_depth=10
            ))
        ])
        
        return self.pipeline
    
    def train(self, data=None):
        """Train the employment model"""
        if data is None:
            data = self.create_sample_data(1000)  # Create more data for training
        
        X = data[self.feature_names]
        y = data['label']
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        
        # Build and train pipeline
        self.build_pipeline()
        self.pipeline.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.pipeline.predict(X_test)
        
        # Store results
        self.training_results = {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'y_pred': y_pred,
            'classification_report': classification_report(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        return self.training_results
    
    def predict(self, input_data):
        """Make predictions on new data"""
        if self.pipeline is None:
            raise ValueError("Model not trained. Call train() first.")
        
        if isinstance(input_data, dict):
            input_data = pd.DataFrame([input_data])
        
        predictions = self.pipeline.predict(input_data)
        probabilities = self.pipeline.predict_proba(input_data)
        
        return {
            'predictions': predictions,
            'probabilities': probabilities,
            'positive_probability': probabilities[:, 1]
        }
    
    def get_model_info(self):
        """Get information about the trained model"""
        if self.pipeline is None:
            return "Model not trained yet."
        
        classifier = self.pipeline.named_steps['classifier']
        feature_importance = classifier.feature_importances_
        
        # Get feature names after preprocessing
        preprocessor = self.pipeline.named_steps['preprocessor']
        feature_names = []
        
        # Add categorical feature names
        cat_encoder = preprocessor.named_transformers_['cat']
        for i, feature in enumerate(self.categorical_features):
            categories = cat_encoder.categories_[i]
            for category in categories:
                feature_names.append(f"{feature}_{category}")
        
        # Add numerical feature names
        feature_names.extend(self.numerical_features)
        
        # Create feature importance DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        return {
            'model_type': 'RandomForestClassifier',
            'n_estimators': classifier.n_estimators,
            'max_depth': classifier.max_depth,
            'feature_importance': importance_df,
            'n_features': len(feature_names)
        }
    
    def save_model(self, filepath='employment_model.pkl'):
        """Save the trained model to disk"""
        if self.pipeline is None:
            raise ValueError("No trained model to save.")
        
        joblib.dump(self.pipeline, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='employment_model.pkl'):
        """Load a trained model from disk"""
        if os.path.exists(filepath):
            self.pipeline = joblib.load(filepath)
            print(f"Model loaded from {filepath}")
        else:
            print(f"Model file {filepath} not found.")

def main():
    """Demo function to show how to use the employment model"""
    print("🏢 Employment Change Prediction Model")
    print("=" * 50)
    
    # Create and train model
    model = EmploymentModel()
    print("\n📊 Training model...")
    results = model.train()
    
    print("\n✅ Model trained successfully!")
    print(f"Training samples: {len(results['X_train'])}")
    print(f"Test samples: {len(results['X_test'])}")
    
    # Show model performance
    print("\n📈 Model Performance:")
    print(results['classification_report'])
    
    # Show model information
    print("\n🔍 Model Information:")
    model_info = model.get_model_info()
    print(f"Model Type: {model_info['model_type']}")
    print(f"Number of Trees: {model_info['n_estimators']}")
    print(f"Max Depth: {model_info['max_depth']}")
    print(f"Number of Features: {model_info['n_features']}")
    
    # Show top features
    print("\n🏆 Top 10 Most Important Features:")
    print(model_info['feature_importance'].head(10))
    
    # Demo predictions
    print("\n🎯 Sample Predictions:")
    sample_inputs = [
        {
            'freq': 'A',
            'nace_r2': 'C',
            'indic_sb': 'V16110',
            'unit': 'PC_TOT',
            'geo': 'DE',
            'year': 2023
        },
        {
            'freq': 'Q',
            'nace_r2': 'F',
            'indic_sb': 'V16120',
            'unit': 'PC_IND',
            'geo': 'FR',
            'year': 2023
        }
    ]
    
    for i, sample in enumerate(sample_inputs, 1):
        result = model.predict(sample)
        prediction = "Positive" if result['predictions'][0] == 1 else "Negative"
        confidence = result['positive_probability'][0]
        
        print(f"\nSample {i}:")
        print(f"  Input: {sample}")
        print(f"  Prediction: {prediction} employment change")
        print(f"  Confidence: {confidence:.2%}")
    
    # Save model
    model.save_model()
    
    print("\n💾 Model saved! You can now use it for predictions.")

if __name__ == "__main__":
    main() 