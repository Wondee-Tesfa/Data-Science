# Heart Disease Prediction - Data Science Application Project

## Project Description
This comprehensive data science application project develops a machine learning model to predict heart disease risk based on clinical parameters. The project follows a complete data science workflow from exploratory data analysis through model deployment, implementing best practices in data preprocessing, feature engineering, model training, and evaluation.

**Learning Outcomes Demonstrated**:
- **Data Cleaning & Preprocessing**: Missing value imputation, categorical encoding, feature scaling, outlier treatment
- **Exploratory Data Analysis**: Univariate/bivariate/multivariate analysis, statistical testing, data visualization
- **Machine Learning Modeling**: Implementation of Random Forest, Logistic Regression, SVM with hyperparameter tuning
- **Model Evaluation**: Comprehensive metrics (accuracy, precision, recall, F1-score, ROC-AUC), cross-validation, confusion matrix analysis
- **Feature Engineering**: Creation of derived features (age categories, cholesterol ratios, heart rate reserve)
- **Tools & Technologies**: Python, pandas, scikit-learn, matplotlib, seaborn, plotly, Jupyter notebooks, Streamlit

**Problem Statement**: Develop an accurate predictive model for heart disease diagnosis using clinical data to assist healthcare professionals in early risk assessment.

**Dataset**: Clinical heart disease dataset with 16 clinical features including age, sex, chest pain type, blood pressure, cholesterol, ECG results, and additional risk indicators.

## Table of Contents
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Project Structure](#project-structure)
- [Key Findings](#key-findings)
- [Final Report](#final-report)

## Installation
1. Clone or download the repository:
   ```bash
   git clone <repository-url>
   cd <repository-folder>
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run

### 1. Notebooks
Execute the Jupyter notebooks in the `notebooks/` directory in sequential order:
- `01_eda.ipynb` - Exploratory Data Analysis
- `02_preprocessing.ipynb` - Data Cleaning & Preprocessing
- `03_modeling.ipynb` - Model Training & Selection
- `04_evaluation.ipynb` - Model Evaluation & Analysis

### 2. Streamlit Web Application
Launch the interactive prediction dashboard:
```bash
streamlit run app/streamlit_app.py
```
Access the application at `http://localhost:8501` for:
- Real-time heart disease risk prediction
- Interactive patient data input
- Model performance visualization
- Professional medical interface

### 3. Modular Scripts
Utilize the organized Python modules in `src/` for:
- Data processing (`src/data/`)
- Feature engineering (`src/features/`)
- Model training (`src/models/`)
- Visualization (`src/visualization/`)

The web application also includes a short usage guide in `app/README.md`.

## Project Structure
```
<repository-folder>/
├── app/                           # Web application
│   └── streamlit_app.py           # Streamlit dashboard
├── data/                          # Data directory
│   ├── raw/                       # Original, immutable data
│   ├── processed/                 # Cleaned, transformed data
│   └── external/                  # Third-party data sources
├── models/                        # Saved models and preprocessing artifacts
│   ├── heart_disease_rf_model.pkl
│   ├── preprocessing.pkl
│   └── model_metadata.json
├── notebooks/                     # Jupyter notebooks documenting the workflow
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_evaluation.ipynb
├── reports/                       # Generated reports and figures
│   ├── figures/
│   └── Evaluation results/
├── src/                           # Modular source code
│   ├── data/
│   ├── features/
│   ├── models/
│   └── visualization/
├── Final_Report.md                # Comprehensive project report
├── Final_Report.pdf               # PDF version of the final report
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

## Key Findings
- **Dataset Characteristics**: 2,500 patient records with 16 clinical features
- **Key Risk Factors**: Age, chest pain type, maximum heart rate, ST depression, and number of major vessels
- **Model Performance**: Random Forest classifier achieved 94.2% accuracy with optimized recall for heart disease detection
- **Data Preprocessing**: Comprehensive pipeline including missing value imputation, categorical encoding, feature scaling, and engineered features (age categories, cholesterol ratio, heart rate reserve)
- **Imbalanced Classification**: Successfully handled class imbalance with appropriate evaluation metrics focusing on recall optimization

## Final Report
For a comprehensive analysis of the project methodology, results, and insights, refer to the [Final Report](Final_Report.md) or the [Final Report PDF](Final_Report.pdf).

The report includes:
- Project introduction and objectives
- Detailed exploratory data analysis
- Data preprocessing methodology
- Model development and evaluation
- Feature importance analysis
- Recommendations and future work