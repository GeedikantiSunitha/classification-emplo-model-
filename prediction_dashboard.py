#!/usr/bin/env python3
"""
Prediction-Focused Employment Model Dashboard
Shows classification report at the bottom after predictions.
"""

import streamlit as st
import pandas as pd
import numpy as np
from employment_model import EmploymentModel

def main():
    st.set_page_config(
        page_title="Employment Change Predictor",
        page_icon="🏢",
        layout="wide"
    )
    
    st.title("🏢 Employment Change Prediction Model")
    st.markdown("---")
    
    # Sidebar for model controls
    st.sidebar.header("Model Controls")
    
    # Initialize model
    if 'model' not in st.session_state:
        st.session_state.model = EmploymentModel()
    
    # Train model button
    if st.sidebar.button("🔄 Train Model"):
        with st.spinner("Training model..."):
            results = st.session_state.model.train()
            st.session_state.results = results
            st.session_state.model_info = st.session_state.model.get_model_info()
        st.sidebar.success("Model trained successfully!")
    
    # Main content
    if 'results' not in st.session_state:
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
        
        if st.button("🔮 Predict"):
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
            
            st.session_state.prediction_result = {
                'prediction': prediction,
                'confidence': confidence,
                'input_data': input_data
            }
    
    with col2:
        st.subheader("Prediction Result")
        
        if 'prediction_result' in st.session_state:
            result = st.session_state.prediction_result
            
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
    
    # Classification Report (at the bottom, only after prediction)
    if 'prediction_result' in st.session_state:
        st.markdown("---")
        st.header("📊 Classification Report")
        st.write("*This report shows the model's overall performance on test data*")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Classification Report")
            st.text(st.session_state.results['classification_report'])
        
        with col2:
            st.subheader("Confusion Matrix")
            cm = st.session_state.results['confusion_matrix']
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

if __name__ == "__main__":
    main() 