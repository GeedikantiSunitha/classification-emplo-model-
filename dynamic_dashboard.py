#!/usr/bin/env python3
"""
Dynamic Employment Model Dashboard
Shows changing performance metrics based on prediction history.
"""

import streamlit as st
import pandas as pd
import numpy as np
from employment_model import EmploymentModel
from sklearn.metrics import classification_report, confusion_matrix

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

def main():
    st.set_page_config(
        page_title="Dynamic Employment Predictor",
        page_icon="🏢",
        layout="wide"
    )
    
    st.title("🏢 Dynamic Employment Change Prediction Model")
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
        nace_r2 = st.selectbox("Industry (NACE)", ['B-S_X_O', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K'])
        indic_sb = st.selectbox("Indicator", ['V16110', 'V16120', 'V16130', 'V16140'])
        unit = st.selectbox("Unit", ['PC_TOT', 'PC_IND', 'PC_SERV'])
        geo = st.selectbox("Country", ['AT', 'BE', 'CY', 'CZ', 'DE', 'DK', 'EE', 'ES', 'FI', 'FR', 
                                      'GR', 'HR', 'HU', 'IE', 'IT', 'LT', 'LU', 'LV', 'MT', 'NL', 
                                      'PL', 'PT', 'RO', 'SE', 'SI', 'SK'])
        year = st.slider("Year", 2010, 2024, 2023)
        
        # Add actual result input for simulation
        st.subheader("Simulate Actual Result")
        actual_result = st.selectbox("What was the actual result?", 
                                   ["Select...", "Positive", "Negative"], 
                                   help="For demonstration - simulate the actual employment change")
        
        if st.button("🔮 Predict"):
            if actual_result == "Select...":
                st.error("Please select an actual result!")
            else:
                input_data = {
                    'freq': freq,
                    'nace_r2': nace_r2,
                    'indic_sb': indic_sb,
                    'unit': unit,
                    'geo': geo,
                    'year': year
                }
                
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
                    'confidence': confidence,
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
            st.write(f"Confidence: {result['confidence']:.1%}")
            st.progress(result['confidence'])
            
            # Input summary
            st.subheader("Input Summary")
            for key, value in result['input_data'].items():
                st.write(f"**{key}**: {value}")
            
            # Show if prediction was correct
            if len(st.session_state.predictions_history) > 0:
                latest = st.session_state.predictions_history[-1]
                if latest['predicted'] == latest['actual']:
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
                st.write("Confusion Matrix:")
                st.write("```")
                st.write("          Predicted")
                st.write("Actual    Negative  Positive")
                st.write(f"Negative  {cm[0][0]:>8}  {cm[0][1]:>8}")
                st.write(f"Positive  {cm[1][0]:>8}  {cm[1][1]:>8}")
                st.write("```")
                
                # Add interpretation
                st.write("**Interpretation:**")
                st.write(f"• **True Negatives**: {cm[0][0]} (correctly predicted negative)")
                st.write(f"• **False Positives**: {cm[0][1]} (incorrectly predicted positive)")
                st.write(f"• **False Negatives**: {cm[1][0]} (incorrectly predicted negative)")
                st.write(f"• **True Positives**: {cm[1][1]} (correctly predicted positive)")
        
        # Prediction History Table
        st.subheader("📋 Prediction History")
        
        if st.session_state.predictions_history:
            history_df = pd.DataFrame([
                {
                    'Country': p['input_data']['geo'],
                    'Industry': p['input_data']['nace_r2'],
                    'Year': p['input_data']['year'],
                    'Prediction': p['prediction'],
                    'Actual': "Positive" if p['actual'] == 1 else "Negative",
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