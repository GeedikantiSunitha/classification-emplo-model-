#!/usr/bin/env python3
"""
Employment Model Dashboard
Better visual display of confusion matrix and metrics.
"""

import streamlit as st
import pandas as pd
import numpy as np
from employment_model import EmploymentModel
from sklearn.metrics import classification_report, confusion_matrix
import random

def calculate_dynamic_metrics(predictions_history):
    """Calculate metrics based on prediction history"""
    if not predictions_history:
        return None, None, None
    
    # Convert to arrays
    actual = [p['actual'] for p in predictions_history]
    predicted = [p['predicted'] for p in predictions_history]
    
    # Calculate metrics
    report = classification_report(actual, predicted, output_dict=True)
    cm = confusion_matrix(actual, predicted)
    
    return report, cm, len(predictions_history)

def safe_get_metric(report, class_key, metric):
    """Safely get metric from classification report"""
    try:
        return report[class_key][metric]
    except KeyError:
        return 0.0

def safe_get_confusion_matrix(cm):
    """Safely get confusion matrix values"""
    try:
        # Ensure we have a 2x2 matrix
        if cm.shape == (1, 1):
            # Only one class present
            if 0 in cm:
                return cm[0][0], 0, 0, 0  # Only negatives
            else:
                return 0, 0, 0, cm[0][0]  # Only positives
        elif cm.shape == (2, 2):
            return cm[0][0], cm[0][1], cm[1][0], cm[1][1]
        else:
            return 0, 0, 0, 0
    except:
        return 0, 0, 0, 0

def create_confusion_matrix_df(tn, fp, fn, tp):
    """Create a DataFrame for better confusion matrix display"""
    cm_df = pd.DataFrame({
        'Predicted': ['Negative', 'Positive'],
        'Actual Negative': [tn, fp],
        'Actual Positive': [fn, tp]
    })
    cm_df.set_index('Predicted', inplace=True)
    return cm_df

def generate_realistic_actual_result(input_data):
    """Generate realistic actual employment change based on input parameters"""
    
    # Base probabilities for different scenarios
    base_positive_prob = 0.5  # 50% base chance of positive
    
    # Adjust based on year (more recent years might have different trends)
    year_factor = 1.0
    if input_data['year'] >= 2020:
        year_factor = 0.8  # Slightly lower positive probability for recent years
    
    # Adjust based on industry
    industry_factors = {
        'C': 0.6,    # Manufacturing - moderate positive
        'G': 0.7,    # Services - higher positive
        'F': 0.4,    # Construction - lower positive
        'H': 0.5,    # Transport - neutral
        'I': 0.6,    # Accommodation - moderate positive
        'J': 0.7,    # Information - higher positive
        'K': 0.6,    # Financial - moderate positive
        'D': 0.3,    # Energy - lower positive
        'E': 0.4,    # Water - lower positive
        'B-S_X_O': 0.5  # Mining - neutral
    }
    
    industry_factor = industry_factors.get(input_data['nace_r2'], 0.5)
    
    # Adjust based on country (some countries have different economic trends)
    country_factors = {
        'DE': 0.6,   # Germany - moderate positive
        'FR': 0.5,   # France - neutral
        'IT': 0.4,   # Italy - lower positive
        'ES': 0.5,   # Spain - neutral
        'NL': 0.6,   # Netherlands - moderate positive
        'BE': 0.5,   # Belgium - neutral
        'AT': 0.5,   # Austria - neutral
        'FI': 0.6,   # Finland - moderate positive
        'SE': 0.6,   # Sweden - moderate positive
        'DK': 0.6,   # Denmark - moderate positive
    }
    
    country_factor = country_factors.get(input_data['geo'], 0.5)
    
    # Adjust based on frequency
    freq_factors = {
        'A': 0.5,    # Annual - neutral
        'Q': 0.6,    # Quarterly - slightly higher positive
        'M': 0.4     # Monthly - slightly lower positive
    }
    
    freq_factor = freq_factors.get(input_data['freq'], 0.5)
    
    # Calculate final probability
    final_prob = base_positive_prob * year_factor * industry_factor * country_factor * freq_factor
    
    # Add some randomness
    final_prob += random.uniform(-0.1, 0.1)
    final_prob = max(0.1, min(0.9, final_prob))  # Clamp between 0.1 and 0.9
    
    # Generate result
    actual_result = "Positive" if random.random() < final_prob else "Negative"
    
    return actual_result, final_prob

def main():
    st.set_page_config(
        page_title="Employment Predictor",
        page_icon="🏢",
        layout="wide"
    )
    
    st.title("🏢 Employment Change Prediction Model")
    st.markdown("---")
    
    # Initialize session state
    if 'model' not in st.session_state:
        st.session_state.model = EmploymentModel()
    if 'predictions_history' not in st.session_state:
        st.session_state.predictions_history = []
    if 'results' not in st.session_state:
        st.session_state.results = None
    
    # Sidebar for model controls
    st.sidebar.header("Model Controls")
    
    # Train model button
    if st.sidebar.button("🔄 Train Model"):
        with st.spinner("Training model..."):
            results = st.session_state.model.train()
            st.session_state.results = results
            st.session_state.model_info = st.session_state.model.get_model_info()
        st.sidebar.success("Model trained successfully!")
    
    # Clear history button
    if st.sidebar.button("🗑️ Clear Prediction History"):
        st.session_state.predictions_history = []
        st.sidebar.success("History cleared!")
    
    # Main content
    if st.session_state.results is None:
        st.info("👈 Click 'Train Model' in the sidebar to get started!")
        return
    
    # Prediction Interface (at the top)
    st.header("🎯 Make Predictions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Input Parameters")
        
        freq = st.selectbox("Frequency", ['A', 'Q', 'M'], help="A=Annual, Q=Quarterly, M=Monthly")
        
        # Industry options with full names
        industry_options = {
            'B-S_X_O': 'Mining and Quarrying',
            'C': 'Manufacturing',
            'D': 'Energy Supply',
            'E': 'Water Supply',
            'F': 'Construction',
            'G': 'Services',
            'H': 'Transport',
            'I': 'Accommodation',
            'J': 'Information Technology',
            'K': 'Financial Services'
        }
        nace_r2 = st.selectbox("Industry (NACE)", list(industry_options.keys()), 
                              format_func=lambda x: f"{x} - {industry_options[x]}")
        
        indic_sb = st.selectbox("Indicator", ['V16110', 'V16120', 'V16130', 'V16140'])
        unit = st.selectbox("Unit", ['PC_TOT', 'PC_IND', 'PC_SERV'])
        
        # Country options with full names
        country_options = {
            'AT': 'Austria',
            'BE': 'Belgium', 
            'CY': 'Cyprus',
            'CZ': 'Czech Republic',
            'DE': 'Germany',
            'DK': 'Denmark',
            'EE': 'Estonia',
            'ES': 'Spain',
            'FI': 'Finland',
            'FR': 'France',
            'GR': 'Greece',
            'HR': 'Croatia',
            'HU': 'Hungary',
            'IE': 'Ireland',
            'IT': 'Italy',
            'LT': 'Lithuania',
            'LU': 'Luxembourg',
            'LV': 'Latvia',
            'MT': 'Malta',
            'NL': 'Netherlands',
            'PL': 'Poland',
            'PT': 'Portugal',
            'RO': 'Romania',
            'SE': 'Sweden',
            'SI': 'Slovenia',
            'SK': 'Slovakia'
        }
        geo = st.selectbox("Country", list(country_options.keys()), 
                          format_func=lambda x: f"{x} - {country_options[x]}")
        
        year = st.slider("Year", 2010, 2024, 2023)
        
        if st.button("🔮 Predict"):
            input_data = {
                'freq': freq,
                'nace_r2': nace_r2,
                'indic_sb': indic_sb,
                'unit': unit,
                'geo': geo,
                'year': year
            }
            
            # Generate realistic actual result
            actual_result, probability = generate_realistic_actual_result(input_data)
            
            # Get model prediction
            result = st.session_state.model.predict(input_data)
            prediction = "Positive" if result['predictions'][0] == 1 else "Negative"
            confidence = result['positive_probability'][0]
            
            # Convert to numeric for metrics
            predicted_num = 1 if prediction == "Positive" else 0
            actual_num = 1 if actual_result == "Positive" else 0
            
            # Store prediction in history
            prediction_record = {
                'input_data': input_data,
                'prediction': prediction,
                'predicted': predicted_num,
                'actual': actual_num,
                'actual_result': actual_result,
                'confidence': confidence,
                'actual_probability': probability,
                'timestamp': pd.Timestamp.now()
            }
            
            st.session_state.predictions_history.append(prediction_record)
            st.session_state.latest_prediction = prediction_record
    
    with col2:
        st.subheader("Prediction Result")
        
        if 'latest_prediction' in st.session_state:
            result = st.session_state.latest_prediction
            
            # Display prediction
            if result['prediction'] == "Positive":
                st.success(f"📈 {result['prediction']} Employment Change")
            else:
                st.error(f"📉 {result['prediction']} Employment Change")
            
            # Confidence meter
            st.write(f"Model Confidence: {result['confidence']:.1%}")
            st.progress(result['confidence'])
            
            # Input summary
            st.subheader("Input Summary")
            for key, value in result['input_data'].items():
                st.write(f"**{key}**: {value}")
            
            # Show actual result
            st.subheader("Actual Result")
            if result['actual_result'] == "Positive":
                st.success(f"📈 {result['actual_result']} Employment Change")
            else:
                st.error(f"📉 {result['actual_result']} Employment Change")
            
            st.write(f"*Generated based on economic factors*")
            
            # Show if prediction was correct
            if result['predicted'] == result['actual']:
                st.success("✅ Prediction was correct!")
            else:
                st.error("❌ Prediction was incorrect!")
    
    # Model Information (middle)
    st.header("🔍 Model Information")
    
    model_info = st.session_state.model_info
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Model Type", model_info['model_type'])
    with col2:
        st.metric("Number of Trees", model_info['n_estimators'])
    with col3:
        st.metric("Max Depth", model_info['max_depth'])
    with col4:
        st.metric("Features", model_info['n_features'])
    

    
    # Dynamic Performance Metrics (bottom)
    if st.session_state.predictions_history:
        st.markdown("---")
        st.header("📊 Dynamic Performance Metrics")
        st.write(f"*Based on {len(st.session_state.predictions_history)} predictions*")
        
        # Calculate dynamic metrics
        report, cm, total_predictions = calculate_dynamic_metrics(st.session_state.predictions_history)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Dynamic Classification Report")
            
            if report:
                # Create a formatted report with safe access
                st.write("**Class 0 (Negative):**")
                st.write(f"  Precision: {safe_get_metric(report, '0', 'precision'):.3f}")
                st.write(f"  Recall: {safe_get_metric(report, '0', 'recall'):.3f}")
                st.write(f"  F1-Score: {safe_get_metric(report, '0', 'f1-score'):.3f}")
                st.write(f"  Support: {safe_get_metric(report, '0', 'support'):.0f}")
                
                st.write("\n**Class 1 (Positive):**")
                st.write(f"  Precision: {safe_get_metric(report, '1', 'precision'):.3f}")
                st.write(f"  Recall: {safe_get_metric(report, '1', 'recall'):.3f}")
                st.write(f"  F1-Score: {safe_get_metric(report, '1', 'f1-score'):.3f}")
                st.write(f"  Support: {safe_get_metric(report, '1', 'support'):.0f}")
                
                st.write(f"\n**Overall Accuracy: {report.get('accuracy', 0.0):.3f}**")
        
        with col2:
            st.subheader("Dynamic Confusion Matrix")
            
            if cm is not None:
                # Safely get confusion matrix values
                tn, fp, fn, tp = safe_get_confusion_matrix(cm)
                
                # Create visual confusion matrix
                cm_df = create_confusion_matrix_df(tn, fp, fn, tp)
                
                # Display as a styled table
                st.dataframe(cm_df, use_container_width=True)
                
                # Add color-coded metrics
                col_a, col_b, col_c, col_d = st.columns(4)
                
                with col_a:
                    st.metric("True Negatives", tn, delta=None)
                with col_b:
                    st.metric("False Positives", fp, delta=None)
                with col_c:
                    st.metric("False Negatives", fn, delta=None)
                with col_d:
                    st.metric("True Positives", tp, delta=None)
                
                # Add interpretation
                st.write("**Interpretation:**")
                st.write(f"• **True Negatives**: {tn} (correctly predicted negative)")
                st.write(f"• **False Positives**: {fp} (incorrectly predicted positive)")
                st.write(f"• **False Negatives**: {fn} (incorrectly predicted negative)")
                st.write(f"• **True Positives**: {tp} (correctly predicted positive)")
        
        # Prediction History Table
        st.subheader("📋 Prediction History")
        
        if st.session_state.predictions_history:
            history_df = pd.DataFrame([
                {
                    'Country': p['input_data']['geo'],
                    'Industry': p['input_data']['nace_r2'],
                    'Year': p['input_data']['year'],
                    'Prediction': p['prediction'],
                    'Actual': p['actual_result'],
                    'Confidence': f"{p['confidence']:.1%}",
                    'Correct': "✅" if p['predicted'] == p['actual'] else "❌"
                }
                for p in st.session_state.predictions_history
            ])
            
            st.dataframe(history_df, use_container_width=True)
            
            # Summary statistics
            correct_predictions = sum(1 for p in st.session_state.predictions_history if p['predicted'] == p['actual'])
            accuracy = correct_predictions / len(st.session_state.predictions_history)
            
            st.write(f"**Current Accuracy: {accuracy:.1%} ({correct_predictions}/{len(st.session_state.predictions_history)} correct)**")
    
    else:
        st.markdown("---")
        st.header("📊 Dynamic Performance Metrics")
        st.info("Make your first prediction to see dynamic performance metrics!")

if __name__ == "__main__":
    main() 