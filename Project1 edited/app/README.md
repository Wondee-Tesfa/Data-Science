# Heart Disease Predictor App

## Overview
This Streamlit web application provides an interactive interface for predicting heart disease risk based on clinical features.

## How to Run
1. Install requirements:
```bash
pip install -r requirements.txt
```
2. Start the app from the repository root:
```bash
cd app
streamlit run streamlit_app.py
```
3. Open the browser at `http://localhost:8501`.

## Features
- User input for clinical features such as age, sex, chest pain type, cholesterol, blood pressure, BMI, and more.
- Real-time heart disease risk prediction.
- Model performance summary and top risk factors.
- Clear medical disclaimer stating the app is for educational and research purposes only.

## Notes
- The app loads a pre-trained Random Forest model from `../models/heart_disease_rf_model.pkl`.
- It also loads the preprocessing scaler from `../models/preprocessing.pkl`.
- Ensure the `models/` directory is present and contains both files before launching.
