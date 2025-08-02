#!/usr/bin/env python3
"""
Simple Employment Model Dashboard
A web interface to interact with the employment change prediction model.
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
    
    # Model Performance Section
    st.header("📊 Model Performance")
    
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
    
    # Feature Importance
    st.header("🏆 Feature Importance")
    
    importance_df = st.session_state.model_info['feature_importance']
    top_features = importance_df.head(15)
    
    st.write("Top 15 Most Important Features:")
    st.dataframe(top_features, use_container_width=True)
    
    # Prediction Interface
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
    
    # Data Distribution
    st.header("📈 Data Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Employment change distribution
        test_data = st.session_state.results['X_test'].copy()
        test_data['actual'] = st.session_state.results['y_test']
        test_data['predicted'] = st.session_state.results['y_pred']
        
        st.write("Employment Change by Year:")
        year_dist = test_data.groupby(['year', 'actual']).size().unstack(fill_value=0)
        st.dataframe(year_dist, use_container_width=True)
    
    with col2:
        # Geographic distribution
        geo_counts = test_data['geo'].value_counts().head(10)
        st.write("Top 10 Countries by Sample Count:")
        st.dataframe(geo_counts, use_container_width=True)
    
    # Model Information
    st.header("🔍 Model Information")
    
    model_info = st.session_state.model_info
    st.write(f"**Model Type:** {model_info['model_type']}")
    st.write(f"**Number of Trees:** {model_info['n_estimators']}")
    st.write(f"**Max Depth:** {model_info['max_depth']}")
    st.write(f"**Number of Features:** {model_info['n_features']}")
    
    # Sample predictions table
    st.header("📋 Sample Predictions")
    
    sample_inputs = [
        {'freq': 'A', 'nace_r2': 'C', 'indic_sb': 'V16110', 'unit': 'PC_TOT', 'geo': 'DE', 'year': 2023},
        {'freq': 'Q', 'nace_r2': 'G', 'indic_sb': 'V16120', 'unit': 'PC_SERV', 'geo': 'FR', 'year': 2023},
        {'freq': 'A', 'nace_r2': 'F', 'indic_sb': 'V16130', 'unit': 'PC_IND', 'geo': 'IT', 'year': 2022},
        {'freq': 'M', 'nace_r2': 'H', 'indic_sb': 'V16140', 'unit': 'PC_TOT', 'geo': 'ES', 'year': 2023},
    ]
    
    sample_results = []
    for i, sample in enumerate(sample_inputs, 1):
        result = st.session_state.model.predict(sample)
        prediction = "Positive" if result['predictions'][0] == 1 else "Negative"
        confidence = result['positive_probability'][0]
        
        sample_results.append({
            'Sample': f"Sample {i}",
            'Country': sample['geo'],
            'Industry': sample['nace_r2'],
            'Year': sample['year'],
            'Prediction': prediction,
            'Confidence': f"{confidence:.1%}"
        })
    
    sample_df = pd.DataFrame(sample_results)
    st.dataframe(sample_df, use_container_width=True)

if __name__ == "__main__":
    main() 