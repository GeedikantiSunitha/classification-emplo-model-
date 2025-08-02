# Employment Change Classification Model

A machine learning model for predicting employment changes across European countries using Random Forest classification.

## 🌟 Features

- **Multi-country Analysis**: Supports 26 European countries with full country names
- **Industry Classification**: 10 different industry sectors (NACE codes)
- **Interactive Dashboard**: Streamlit-based visualization with real-time metrics
- **Dynamic Performance Tracking**: Real-time confusion matrix and classification reports
- **Economic Factor Integration**: Country-specific economic adjustment factors

## 🏗️ Project Structure

```
classification-emplo-model/
├── employment_model.py          # Core ML model implementation
├── visual_dashboard.py          # Interactive Streamlit dashboard
├── model_cli.py                 # Command-line interface
├── run_model_demo.py           # Demo script
├── test_employment_model.py    # Unit tests
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/GeedikantiSunitha/classification-emplo-model-.git
   cd classification-emplo-model-
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the interactive dashboard**
   ```bash
   streamlit run visual_dashboard.py
   ```

4. **Access the dashboard**
   - Open your browser and go to `http://localhost:8501`
   - Click "Train Model" to start making predictions

## 📊 Model Features

### Supported Countries
- **Germany (DE)** - Moderate positive economic trend
- **France (FR)** - Neutral economic trend
- **Italy (IT)** - Lower positive economic trend
- **Spain (ES)** - Neutral economic trend
- **Netherlands (NL)** - Moderate positive economic trend
- And 21 other European countries...

### Industry Sectors (NACE Codes)
- **B-S_X_O** - Mining and Quarrying
- **C** - Manufacturing
- **D** - Energy Supply
- **E** - Water Supply
- **F** - Construction
- **G** - Services
- **H** - Transport
- **I** - Accommodation
- **J** - Information Technology
- **K** - Financial Services

### Performance Metrics
The dashboard provides real-time:
- **Confusion Matrix**: True/False Positives and Negatives
- **Classification Report**: Precision, Recall, F1-Score for each class
- **Overall Accuracy**: Model performance tracking
- **Prediction History**: Complete record of all predictions

## 🎯 How to Use

1. **Train the Model**
   - Click "🔄 Train Model" in the sidebar
   - Wait for training to complete

2. **Make Predictions**
   - Select your parameters:
     - **Frequency**: Annual (A), Quarterly (Q), Monthly (M)
     - **Industry**: Choose from 10 NACE sectors
     - **Country**: Select from 26 European countries
     - **Year**: 2010-2024
   - Click "🔮 Predict"

3. **View Results**
   - See prediction (Positive/Negative employment change)
   - View confidence level
   - Compare with generated actual result
   - Track performance metrics

## 🔧 Technical Details

### Model Architecture
- **Algorithm**: Random Forest Classifier
- **Features**: Country, Industry, Year, Frequency, Indicator, Unit
- **Output**: Binary classification (Positive/Negative employment change)

### Economic Factors
The model incorporates country-specific economic factors:
- **Factor > 0.5**: Higher probability of positive employment change
- **Factor = 0.5**: Neutral probability (baseline)
- **Factor < 0.5**: Lower probability of positive employment change

### Performance Calculation
- **Precision**: TP / (TP + FP) - Accuracy of positive predictions
- **Recall**: TP / (TP + FN) - Ability to find all positive cases
- **F1-Score**: Harmonic mean of precision and recall
- **Accuracy**: (TP + TN) / (TP + TN + FP + FN)

## 📈 Dashboard Features

### Interactive Elements
- **Real-time Metrics**: Updates with each prediction
- **Visual Confusion Matrix**: Color-coded performance display
- **Prediction History**: Complete tracking of all predictions
- **Country Factors**: Economic trend information for each country

### User-Friendly Interface
- **Full Country Names**: Displayed in dropdowns (e.g., "DE - Germany")
- **Industry Descriptions**: Clear sector names (e.g., "C - Manufacturing")
- **Progress Indicators**: Visual feedback for model training
- **Success/Error Messages**: Clear status updates

## 🧪 Testing

Run the test suite:
```bash
python test_employment_model.py
```

## 📝 API Usage

### Command Line Interface
```bash
python model_cli.py --country DE --industry C --year 2023
```

### Programmatic Usage
```python
from employment_model import EmploymentModel

# Initialize model
model = EmploymentModel()

# Train model
results = model.train()

# Make prediction
input_data = {
    'freq': 'A',
    'nace_r2': 'C',
    'indic_sb': 'V16110',
    'unit': 'PC_TOT',
    'geo': 'DE',
    'year': 2023
}

prediction = model.predict(input_data)
print(f"Prediction: {prediction['predictions']}")
print(f"Confidence: {prediction['positive_probability']}")
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Author

**Geedikanti Sunitha**
- GitHub: [@GeedikantiSunitha](https://github.com/GeedikantiSunitha)

## 🙏 Acknowledgments

- European employment data sources
- Scikit-learn for machine learning algorithms
- Streamlit for interactive dashboard framework
- European Union statistical standards (NACE codes)

## 📞 Support

If you have any questions or need support, please open an issue on GitHub.

---

**Note**: This model is for educational and research purposes. Always validate predictions with real-world data and expert analysis. 