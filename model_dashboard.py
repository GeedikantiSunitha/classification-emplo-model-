#!/usr/bin/env python3
"""
Employment Model Dashboard
A web interface to interact with the employment change prediction model.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from employment_model import EmploymentModel
import numpy as np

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
        fig = px.imshow(
            cm,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["Negative", "Positive"],
            y=["Negative", "Positive"],
            text_auto=True,
            color_continuous_scale="Blues"
        )
        fig.update_layout(title="Confusion Matrix")
        st.plotly_chart(fig, use_container_width=True)
    
    # Feature Importance
    st.header("🏆 Feature Importance")
    
    importance_df = st.session_state.model_info['feature_importance']
    top_features = importance_df.head(15)
    
    fig = px.bar(
        top_features,
        x='importance',
        y='feature',
        orientation='h',
        title="Top 15 Most Important Features"
    )
    fig.update_layout(yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig, use_container_width=True)
    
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
            
            # Confidence gauge
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = result['confidence'] * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Confidence (%)"},
                delta = {'reference': 50},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 100], 'color': "gray"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))
            st.plotly_chart(fig, use_container_width=True)
            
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
        
        fig = px.histogram(
            test_data,
            x='year',
            color='actual',
            title="Employment Change by Year",
            labels={'actual': 'Employment Change', 'year': 'Year'},
            color_discrete_map={0: 'red', 1: 'green'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Geographic distribution
        geo_counts = test_data['geo'].value_counts().head(10)
        fig = px.bar(
            x=geo_counts.index,
            y=geo_counts.values,
            title="Top 10 Countries by Sample Count",
            labels={'x': 'Country', 'y': 'Count'}
        )
        st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main() 