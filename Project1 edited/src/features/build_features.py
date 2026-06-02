import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Centralized feature list to ensure consistency between training, metadata, and UI
FEATURE_COLS = [
    'age', 'sex', 'chest_pain_type', 'resting_blood_pressure', 'cholesterol',
    'fasting_blood_sugar', 'rest_ecg', 'max_heart_rate', 'exercise_induced_angina',
    'st_depression', 'st_slope', 'num_major_vessels', 'thalassemia_type',
    'bmi', 'smoking_status', 'age_category', 'chol_age_ratio', 'hr_reserve'
]

def _sanitize_clinical_data(df):
    """
    Strictly enforces clinical logic on raw data before any processing.
    Fixes unlogical values like negative age or impossible blood pressure.
    """
    df_clean = df.copy()

    # Sanitize all numerical columns according to clinical logic
    constraints = {
        'age': (0, 120),
        'resting_blood_pressure': (40, 250),
        'cholesterol': (50, 600),
        'max_heart_rate': (30, 250),
        'bmi': (10, 70),
        'st_depression': (0, 10),
        'num_major_vessels': (0, 4)
    }

    for col, (min_val, max_val) in constraints.items():
        if col in df_clean.columns:
            df_clean[col] = np.where((df_clean[col] >= min_val) & (df_clean[col] <= max_val), df_clean[col], np.nan)

    return df_clean

def _map_categorical_values(df):
    """
    Helper function to apply consistent categorical mappings.
    """
    df_copy = df.copy()

    # Sex encoding: F/0/Female -> 0, M/Male/1 -> 1
    def encode_sex_internal(x):
        x_str = str(x).strip().lower()
        if x_str in ['f', 'female', '0']:
            return 0
        elif x_str in ['m', 'male', '1']:
            return 1
        else:
            return pd.NA
    if 'sex' in df_copy.columns:
        df_copy['sex'] = df_copy['sex'].apply(encode_sex_internal)

    # Mappings from streamlit_app.py for consistency
    cp_map = {"Typical Angina": 0, "Atypical Angina": 1, "Non-anginal Pain": 2, "Asymptomatic": 3}
    if 'chest_pain_type' in df_copy.columns:
        # If value not in map, set to NaN so it can be handled by handle_missing_values
        df_copy['chest_pain_type'] = df_copy['chest_pain_type'].map(cp_map).fillna(df_copy['chest_pain_type'])

    if 'fasting_blood_sugar' in df_copy.columns:
        df_copy['fasting_blood_sugar'] = df_copy['fasting_blood_sugar'].replace({'Yes': 1, 'No': 0}).fillna(df_copy['fasting_blood_sugar'])

    restecg_map = {"Normal": 0, "ST-T wave abnormality": 1, "Left ventricular hypertrophy": 2}
    if 'rest_ecg' in df_copy.columns:
        df_copy['rest_ecg'] = df_copy['rest_ecg'].map(restecg_map).fillna(df_copy['rest_ecg'])

    if 'exercise_induced_angina' in df_copy.columns:
        df_copy['exercise_induced_angina'] = df_copy['exercise_induced_angina'].replace({'Yes': 1, 'No': 0}).fillna(df_copy['exercise_induced_angina'])

    slope_map = {"Upsloping": 0, "Flat": 1, "Downsloping": 2}
    if 'st_slope' in df_copy.columns:
        df_copy['st_slope'] = df_copy['st_slope'].map(slope_map).fillna(df_copy['st_slope'])

    thal_map = {"Normal": 1, "Fixed Defect": 2, "Reversible Defect": 3}
    if 'thalassemia_type' in df_copy.columns:
        df_copy['thalassemia_type'] = df_copy['thalassemia_type'].map(thal_map).fillna(df_copy['thalassemia_type'])

    if 'smoking_status' in df_copy.columns:
        df_copy['smoking_status'] = df_copy['smoking_status'].replace({'Non-smoker': 0, 'Smoker': 1}).fillna(df_copy['smoking_status'])

    return df_copy

def encode_categorical_features(df):
    """
    Encode categorical features in the dataset using predefined mappings.

    Parameters:
    df (pd.DataFrame): Input dataframe

    Returns:
    pd.DataFrame: Dataframe with encoded categorical features
    """
    return _map_categorical_values(df)

def handle_missing_values(df, stats=None, for_training=True):
    """
    Handle missing values in the dataset.
    Uses provided stats (medians/modes) if available, otherwise calculates from df.
    """
    df = df.copy()
    computed_stats = {'medians': {}, 'modes': {}}

    # Fill missing values with median for numerical columns
    numerical_cols = ['age', 'resting_blood_pressure', 'cholesterol', 'max_heart_rate', 'st_depression', 'bmi']
    for col in numerical_cols:
        if col not in df.columns:
            df[col] = np.nan
        fill_val = stats['medians'].get(col) if (not for_training and stats and 'medians' in stats) else None
        if fill_val is None:
            fill_val = float(df[col].median()) if not df[col].empty else 0.0
        computed_stats['medians'][col] = fill_val
        df[col] = df[col].fillna(fill_val)

    # Fill missing categorical with mode
    categorical_cols = ['sex', 'chest_pain_type', 'fasting_blood_sugar', 'rest_ecg', 'exercise_induced_angina', 'st_slope', 'num_major_vessels', 'thalassemia_type', 'smoking_status']
    for col in categorical_cols:
        if col not in df.columns:
            df[col] = np.nan
        fill_val = stats['modes'].get(col) if (not for_training and stats and 'modes' in stats) else None
        if fill_val is None:
            mode_res = df[col].mode()
            fill_val = int(mode_res[0]) if not mode_res.empty else 0
        computed_stats['modes'][col] = fill_val
        df[col] = df[col].fillna(fill_val)

    return df, computed_stats

def scale_features(X):
    """
    Scale numerical features using MinMaxScaler to keep data 'logical' (0 to 1).

    Parameters:
    X (pd.DataFrame): Feature dataframe

    Returns:
    pd.DataFrame: Scaled features
    """
    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    return X_scaled, scaler

def create_new_features(df):
    """
    Create new features from existing ones.

    Parameters:
    df (pd.DataFrame): Input dataframe

    Returns:
    pd.DataFrame: Dataframe with new features
    """
    df = df.copy()

    # Initialize engineered columns so they always exist in the index
    df['age_category'] = 2
    df['chol_age_ratio'] = 0.0
    df['hr_reserve'] = 0.0

    # Age categories
    # Using integer labels to match streamlit_app.py's direct mapping
    if 'age' in df.columns:
        df['age_category'] = pd.cut(df['age'], bins=[0, 40, 50, 60, 70, 150], labels=[0, 1, 2, 3, 4]).fillna(2).astype(int)

    # Cholesterol to age ratio
    if 'cholesterol' in df.columns and 'age' in df.columns:
        df['chol_age_ratio'] = df['cholesterol'] / (df['age'].replace(0, np.nan).fillna(1))

    # Heart rate reserve (assuming max possible HR = 220 - age)
    if 'max_heart_rate' in df.columns and 'age' in df.columns:
        df['hr_reserve'] = df['max_heart_rate'] - (220 - df['age'])

    return df

def treat_outliers(df, columns, bounds=None, for_training=True):
    """
    Caps outliers using the IQR method as per project instructions.
    If bounds are provided, uses those (for inference).
    """
    df_copy = df.copy()
    computed_bounds = {}
    for col in columns:
        if col in df_copy.columns:
            # Use persistent bounds if available, otherwise calculate from data
            if not for_training and bounds and col in bounds:
                lower_bound, upper_bound = bounds[col]
            else:
                Q1 = df_copy[col].quantile(0.25)
                Q3 = df_copy[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
            computed_bounds[col] = [float(lower_bound), float(upper_bound)]
            df_copy[col] = np.clip(df_copy[col], lower_bound, upper_bound)
            
    return df_copy, computed_bounds

def process_features(df, scaler=None, stats=None, for_training=True):
    """
    Complete feature processing pipeline.

    Parameters:
    df (pd.DataFrame): Input dataframe
    scaler (StandardScaler, optional): Pre-fitted scaler for transformation. Required if for_training is False.
    stats (dict, optional): Pre-calculated medians, modes, and outlier bounds.
    for_training (bool): Whether this is for training (includes target) or prediction
    """
    df = df.copy()

    # Step 1: Fix unlogical values (Clinical Sanitization)
    df = _sanitize_clinical_data(df)

    # Step 2: Handle missing values (now includes values turned to NaN by sanitization)
    # Handle missing values using persistent stats
    df, computed_stats = handle_missing_values(df, stats=stats, for_training=for_training)

    # Step 3: Treat Outliers using persistent bounds
    numerical_cols = ['resting_blood_pressure', 'cholesterol', 'bmi']
    outlier_bounds = stats.get('outlier_bounds') if stats else None
    df, computed_outliers = treat_outliers(df, numerical_cols, bounds=outlier_bounds, for_training=for_training)
    computed_stats['outlier_bounds'] = computed_outliers

    # Data Transformation (Log transform skewed features)
    if 'cholesterol' in df.columns:
        df['cholesterol'] = np.log1p(df['cholesterol'])

    # Encode categorical features
    df = encode_categorical_features(df)

    # Create new features
    df = create_new_features(df)

    # Select features using the centralized list
    X = df[FEATURE_COLS]

    if for_training:
        if 'target' not in df.columns:
            raise ValueError("Target column 'target' not found in DataFrame for training.")
        y = df['target']
        # Scale features
        X_scaled, scaler = scale_features(X)
        return X_scaled, y, scaler, computed_stats
    else:
        if scaler is None:
            raise ValueError("Scaler must be provided for prediction (for_training=False).")

        # Scale features. If there's a mismatch in feature count (e.g. 15 vs 18), 
        # subset for scaling but preserve all columns in the result to prevent indexing errors.
        if hasattr(scaler, 'n_features_in_') and X.shape[1] != scaler.n_features_in_:
            X_to_scale = X.iloc[:, :scaler.n_features_in_]
            scaled_values = scaler.transform(X_to_scale)
            X_scaled = X.copy().astype(float)
            for i, col in enumerate(X_to_scale.columns):
                X_scaled[col] = scaled_values[:, i]
        else:
            # በሁሉም ሁኔታዎች የዳታ አይነቶች እንዳይጋጩ ወደ float መቀየር
            scaled_values = scaler.transform(X)
            X_scaled = X.copy().astype(float)
            for i, col in enumerate(X.columns):
                X_scaled[col] = scaled_values[:, i]

        return X_scaled
    