import pytest
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

# Mock sample dataset
def create_sample_data():
    data = pd.DataFrame({
        'freq': ['A', 'A', 'A'],
        'nace_r2': ['B-S_X_O'] * 3,
        'indic_sb': ['V16110'] * 3,
        'unit': ['PC_TOT'] * 3,
        'geo': ['AT', 'BE', 'CY'],
        'year': [2010, 2011, 2012],
        'employment_change': [1.5, -2.0, 3.2]
    })
    data['label'] = data['employment_change'].apply(lambda x: 1 if x >= 0 else 0)
    return data

@pytest.fixture
def sample_pipeline():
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

def test_successful_model_training(sample_pipeline):
    assert sample_pipeline is not None

def test_prediction_with_valid_input(sample_pipeline):
    sample_input = pd.DataFrame([{
        'freq': 'A',
        'nace_r2': 'B-S_X_O',
        'indic_sb': 'V16110',
        'unit': 'PC_TOT',
        'geo': 'AT',
        'year': 2013
    }])
    pred = sample_pipeline.predict(sample_input)
    assert pred[0] in [0, 1]

def test_handling_unseen_category(sample_pipeline):
    unseen_input = pd.DataFrame([{
        'freq': 'A',
        'nace_r2': 'B-S_X_O',
        'indic_sb': 'V16110',
        'unit': 'PC_TOT',
        'geo': 'ZZ',  # unseen geo code
        'year': 2014
    }])
    try:
        sample_pipeline.predict(unseen_input)
    except Exception:
        pytest.fail("Pipeline failed to handle unseen category")

def test_training_with_missing_data():
    df = create_sample_data()
    df.loc[0, 'geo'] = None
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

    try:
        pipeline.fit(X.fillna('MISSING'), y)
    except Exception:
        pytest.fail("Pipeline failed to handle missing data") 