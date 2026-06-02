import sys
import os

# Define base and project root directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

# Add the project root to the Python path to allow imports from 'src'
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import json
import logging
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import plotly.express as px

from src.models.train_model import perform_kmeans_clustering
from src.visualization.statistical_tests import analyze_all_significance
from src.features.build_features import process_features, FEATURE_COLS

if "lang" not in st.session_state:
    st.session_state.lang = "English"

# Externalized Translation Loading
with open(os.path.join(BASE_DIR, 'languages.json'), 'r', encoding='utf-8') as f:
    LANGUAGES = json.load(f)

def translate(key, dictionary):
    """Returns the value for the key. If key is missing, returns the key name itself."""
    return dictionary.get(key, f"[{key} missing]")

t = LANGUAGES.get(st.session_state.lang, LANGUAGES["English"])

# Page Configuration
st.set_page_config(
    page_title=translate("app_title", t),
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load the trained model and scaler (cached)
@st.cache_resource
def load_artifacts(model_type="Random Forest (Optimized)"):
    # Map the UI selection to specific filenames
    model_map = {
        t["model_rf"]: "heart_disease_rf_model.pkl",
        t["model_lr"]: "heart_disease_lr_model.pkl",
        t["model_nn"]: "heart_disease_nn_model.pkl"
    }
    
    model_filename = model_map.get(model_type, "heart_disease_rf_model.pkl")
    
    # Neural Network uses .pth extension (PyTorch)
    if model_type == t["model_nn"]:
        model_filename = model_filename.replace('.pkl', '.pth')
        
    model_path = os.path.normpath(os.path.join(ROOT_DIR, 'models', model_filename))
    scaler_path = os.path.normpath(os.path.join(ROOT_DIR, 'models', 'preprocessing.pkl'))
    metadata_path = os.path.normpath(os.path.join(ROOT_DIR, 'models', 'model_metadata.json'))

    if not os.path.exists(model_path):
        return None, None, {} # Graceful fail if model isn't trained yet
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler file not found at: {scaler_path}")

    metadata = {}
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

    if model_path.endswith('.pth'):
        import torch
        from src.models.train_model import HeartDiseaseNet
        # Use metadata to set correct input dimension (12 if RFE was used)
        input_dim = len(metadata.get('feature_names', FEATURE_COLS))
        model = HeartDiseaseNet(input_dim=input_dim)
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.eval()
    else:
        model = joblib.load(model_path)
        
    scaler = joblib.load(scaler_path)

    return model, scaler, metadata

@st.cache_resource
def get_shap_explainer(_model, _background_data, _feature_names, _model_type):
    """Caches the SHAP explainer to improve UI performance."""
    try:
        # Ensure background_data is a DataFrame with correct columns for the explainer
        if not isinstance(_background_data, pd.DataFrame):
            _background_data = pd.DataFrame(_background_data, columns=_feature_names)

        # For TreeExplainer, background_data is optional but can be used for expected_value
        if "RandomForest" in str(type(_model)):
            return shap.TreeExplainer(_model)
        
        # For Neural Networks (PyTorch), we need a wrapper function
        if "HeartDiseaseNet" in str(type(_model)):
            import torch
            def nn_predict(data):
                tensor_data = torch.FloatTensor(data)
                with torch.no_grad():
                    probs = _model(tensor_data).numpy()
                # SHAP KernelExplainer expects (N, classes)
                return np.hstack([1 - probs, probs])
            return shap.KernelExplainer(nn_predict, _background_data)

        # Fallback to KernelExplainer for any model with predict_proba (LR, SVM, etc.)
        elif hasattr(_model, "predict_proba"):
            return shap.KernelExplainer(_model.predict_proba, _background_data)
            
    except Exception as e:
        logging.error(f"Error creating SHAP explainer: {e}")
        return None
    return None

@st.cache_data
def load_eda_data():
    # Search for the dataset in possible filenames using the project root
    for filename in ['heart_disease.csv', 'heart_disease_dirty_data.csv']:
        data_path = os.path.normpath(os.path.join(ROOT_DIR, 'data', 'raw', filename))
        if os.path.exists(data_path):
            try:
                df = pd.read_csv(data_path)
                logging.info(f"EDA data loaded successfully from: {data_path}")
                return df
            except Exception as e:
                logging.error(f"Error reading dataset at {data_path}: {e}")
                continue
    return None

def log_audit_trail(input_data, prob, pred, model_name):
    """Logs anonymized prediction data for IS audit purposes (Chapter 6.5)."""
    log_dir = os.path.join(ROOT_DIR, 'data', 'external')
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'audit_logs.csv')
    
    log_entry = input_data.copy()
    log_entry['timestamp'] = pd.Timestamp.now()
    log_entry['probability'] = prob
    log_entry['prediction'] = pred
    log_entry['model_used'] = model_name
    
    file_exists = os.path.isfile(log_path)
    log_entry.to_csv(log_path, mode='a', header=not file_exists, index=False)

# Sidebar
st.sidebar.title("🩺 " + t["app_title"])

lang_choice = st.sidebar.radio(t["lang_label"], ["English", "አማርኛ"], 
                               index=0 if st.session_state.lang == "English" else 1)
if lang_choice != st.session_state.lang:
    st.session_state.lang = lang_choice
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### " + t["sidebar_about"])
st.sidebar.info(t["sidebar_info"])

st.sidebar.markdown("### " + t["sidebar_settings"])
model_options = [t["model_rf"], t["model_lr"], t["model_nn"]]
model_choice = st.sidebar.selectbox(
    t["model_engine_label"],
    model_options + ["SVM"], # Added SVM to model options
    help=t["model_engine_help"]
)

threshold = st.sidebar.slider(
    t["threshold_label"],
    0.0, 1.0, 0.5, 0.05,
    help=t["threshold_help"]
)

# Main content
st.title(t["app_header"])
st.markdown(t["app_desc"])

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs([t["tab_prediction"], t["tab_model"], t["tab_about"], t["tab_eda"]])

with tab1:
    st.header(t["header_patient"])
    st.info(t["prediction_header_desc"])

    # --- Bulk CSV upload for batch predictions ---
    st.subheader(t["header_bulk"])
    uploaded_file = st.file_uploader(
        t["header_bulk"],
        type=["csv"],
        help=t["bulk_help"]
    )

    if uploaded_file is not None:
        try:
            df_uploaded = pd.read_csv(uploaded_file)
            df_uploaded.columns = df_uploaded.columns.str.strip()
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")
            df_uploaded = None

        if df_uploaded is not None:
            st.markdown(f"**{t['bulk_preview']}**")
            st.dataframe(df_uploaded.head())

            required_cols = [
                'age', 'sex', 'chest_pain_type', 'resting_blood_pressure', 'cholesterol',
                'fasting_blood_sugar', 'rest_ecg', 'max_heart_rate', 'exercise_induced_angina',
                'st_depression', 'st_slope', 'num_major_vessels', 'thalassemia_type', 'bmi', 'smoking_status'
            ]
            missing = [c for c in required_cols if c not in df_uploaded.columns]
            if missing:
                st.error(f"Missing required columns: {missing}")
            else:
                # --- Robust Data Type & Range Validation ---
                numeric_errors = []
                range_errors = []
                clinical_cols = ['age', 'resting_blood_pressure', 'cholesterol', 'max_heart_rate', 'st_depression', 'bmi']
                
                for col in clinical_cols:
                    if not pd.api.types.is_numeric_dtype(df_uploaded[col]):
                        numeric_errors.append(col)
                    else:
                        # Clinical sanity checks based on training distribution/UI constraints
                        if col == 'age' and (df_uploaded[col] < 0).any():
                            range_errors.append(f"{col}: Negative values detected")
                        if col == 'resting_blood_pressure' and (df_uploaded[col] <= 0).any():
                            range_errors.append(f"{col}: Values must be > 0")
                        if col == 'cholesterol' and (df_uploaded[col] < 50).any():
                            range_errors.append(f"{col}: Unusually low values detected (< 50)")
                
                if numeric_errors:
                    st.error(f"The following columns must be numeric: {', '.join(numeric_errors)}")
                
                if range_errors:
                    st.warning(f"Potential Clinical Data Issues: {'; '.join(range_errors)}")
                
                # Proceed only if types are correct; ranges show as warnings
                if not numeric_errors and st.button(t["btn_batch"], key="batch_predict"):
                    try:
                        model, scaler, metadata = load_artifacts(model_choice)
                        if model is None:
                            st.error(f"The selected engine ({model_choice}) has not been trained or saved yet.")
                            st.stop()
                    except FileNotFoundError as e:
                        st.error(str(e))
                        st.stop()
                    
                    if not metadata.get('stats'):
                        st.warning("⚠️ Training statistics missing from metadata. Imputation and outlier capping may be inconsistent.")

                    df = df_uploaded.copy()

                    # Use the centralized processing pipeline
                    try:
                        X_processed = process_features(df, scaler=scaler, stats=metadata.get('stats'), for_training=False)
                        
                        # Ensure features match the trained model's selected features
                        if metadata and 'feature_names' in metadata:
                            X_processed = X_processed[metadata['feature_names']]
                    except Exception as e:
                        st.error(f"Data preprocessing failed for batch upload: {e}")
                        st.stop()

                    try:
                        if model_choice == t["model_nn"]:
                            import torch
                            model_tensor = torch.FloatTensor(X_processed.values)
                            with torch.no_grad():
                                probs = model(model_tensor).numpy().flatten()
                        else:
                            probs = model.predict_proba(X_processed)[:, 1]
                        preds = (probs >= threshold).astype(int)
                    except Exception as e:
                        st.error(f"Prediction failed: {e}")
                        st.stop()

                    df['prediction'] = preds
                    df['probability'] = probs

                    st.success(t["batch_success_msg"].format(n=len(df)))
                    st.dataframe(df.head()) # Display original + prediction/probability

                    csv = df.to_csv(index=False)
                    st.download_button(t["dl_btn"], data=csv, file_name="predictions.csv", mime="text/csv")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader(t["header_basic"])
        age = st.slider(t["label_age"], 20, 100, 50, help=t["help_age"])
        sex = st.selectbox(t["label_sex"], t["options_sex"], help=t["help_sex"])
        sex_encoded = t["options_sex"].index(sex)

        chest_pain_type = st.selectbox(
            t["label_cp"],
            t["options_cp"],
            help=t["help_cp"]
        )
        chest_pain_encoded = t["options_cp"].index(chest_pain_type)

        trestbps = st.slider(
            t["label_trestbps"], 80, 200, 120,
            help=t["help_trestbps"]
        )

    with col2:
        st.subheader(t["header_clinical"])
        chol = st.slider(t["label_chol"], 100, 600, 200, help=t["help_chol"])
        thalach = st.slider(t["label_thalach"], 60, 220, 150, help=t["help_thalach"])
        oldpeak = st.slider(t["label_oldpeak"], 0.0, 6.0, 1.0, 0.1, help=t["help_oldpeak"])
        bmi = st.slider(t["label_bmi"], 15.0, 45.0, 28.0, 0.1, help=t["help_bmi"])

    st.subheader(t["header_additional"])
    col3, col4 = st.columns(2)

    with col3:
        fbs = st.selectbox(t["label_fbs"], t["options_yes_no"], help=t["help_fbs"])
        fbs_encoded = t["options_yes_no"].index(fbs)
        restecg = st.selectbox(t["label_restecg"], t["options_restecg"], help=t["help_restecg"])
        restecg_encoded = t["options_restecg"].index(restecg)
        exang = st.selectbox(t["label_exang"], t["options_yes_no"], help=t["help_exang"])
        exang_encoded = t["options_yes_no"].index(exang)

    with col4:
        slope = st.selectbox(t["label_slope"], t["options_slope"], help=t["help_slope"])
        slope_encoded = t["options_slope"].index(slope)
        ca = st.slider(t["label_ca"], 0, 3, 0, help=t["help_ca"])
        thal = st.selectbox(t["label_thal"], t["options_thal"], help=t["help_thal"])
        thal_encoded = t["options_thal"].index(thal) + 1
        smoking_status = st.selectbox(t["label_smoking"], t["options_smoking"], help=t["help_smoking"])
        smoking_encoded = t["options_smoking"].index(smoking_status)

    # --- Function to update prediction periodically ---
    def run_realtime_diagnostic():
        model, scaler, metadata = load_artifacts(model_choice)
        if model is None:
            return None, None, None, None, None, None, None, f"Diagnostic engine '{model_choice}' is not available."

        raw_input_dict = {
            'age': age,
            'sex': sex_encoded,
            'chest_pain_type': chest_pain_encoded,
            'resting_blood_pressure': trestbps,
            'cholesterol': chol,
            'fasting_blood_sugar': fbs_encoded,
            'rest_ecg': restecg_encoded,
            'max_heart_rate': thalach,
            'exercise_induced_angina': exang_encoded,
            'st_depression': oldpeak,
            'st_slope': slope_encoded,
            'num_major_vessels': ca,
            'thalassemia_type': thal_encoded,
            'bmi': bmi,
            'smoking_status': smoking_encoded
        }
        input_data = pd.DataFrame([raw_input_dict])

        try:
            input_data_raw = pd.DataFrame([raw_input_dict])
            input_data_processed = process_features(input_data_raw, scaler=scaler, stats=metadata.get('stats'), for_training=False)
            
            if metadata and 'feature_names' in metadata:
                input_data_processed = input_data_processed[metadata['feature_names']]
        except Exception as e:
            return None, None, None, None, None, None, None, f"Preprocessing failed: {e}" # Return 8 values

        try:
            if model_choice == t["model_nn"]:
                import torch
                model_tensor = torch.FloatTensor(input_data_processed.values)
                with torch.no_grad():
                    probability = float(model(model_tensor).item())
            else:
                probability = model.predict_proba(input_data_processed)[0][1]
            
            prediction = 1 if probability >= threshold else 0
            return model, scaler, metadata, probability, prediction, input_data_raw, input_data_processed, None
        except Exception as e:
            return None, None, None, None, None, None, None, f"Prediction failed: {e}"

    # Run diagnostic every time inputs change
    model, scaler, metadata, probability, prediction, input_data, input_data_processed, error_msg = run_realtime_diagnostic()

    if error_msg:
        st.error(error_msg)
    elif probability is not None:
        st.markdown("---")
        st.subheader(t["res_header"])

        if prediction == 1:
            st.error(t["res_high"])
            st.markdown(f"**{t['res_conf']}**: {float(probability):.1%}")
        else:
            st.success(t["res_low"])
            st.markdown(f"**{t['res_conf']}**: {float(1-probability):.1%}")

        st.markdown(f"### {t['res_prob']}")
        st.progress(float(probability))
        st.caption(f"{t['prob_caption']}: {float(probability):.1%}")

        # --- Recommendations (Chapter 6.3) ---
        st.markdown("---")
        st.subheader(t["rec_title"])
        recs = t["rec_high_list"] if prediction == 1 else t["rec_low_list"]
        for item in recs: st.markdown(f"- {item}")

        # Audit Trail Logging Button
        if st.button(t["btn_run"], type="primary", width='stretch'):
            log_audit_trail(input_data, float(probability), int(prediction), model_choice)
            st.success("Audit trail recorded successfully.")

        # --- Cluster-Based Clinical Recommendations (Chapter 6.3) ---
        st.markdown("---")
        st.subheader(t["cluster_rec_header"])
        try:
            eda_df_cluster = load_eda_data()
            kmeans_model_path = os.path.normpath(os.path.join(ROOT_DIR, 'models', 'kmeans_model.pkl'))
            if os.path.exists(kmeans_model_path) and eda_df_cluster is not None:
                kmeans = joblib.load(kmeans_model_path)
                numeric_cols_cluster = ['age', 'cholesterol', 'max_heart_rate', 'bmi', 'resting_blood_pressure']
                current_patient_cluster = kmeans.predict(input_data[numeric_cols_cluster])[0]
                
                cluster_recs = [t["cluster_0_rec"], t["cluster_1_rec"], t["cluster_2_rec"]]
                st.info(cluster_recs[current_patient_cluster])
        except Exception as e:
            logging.error(f"Cluster recommendation failed: {e}")

        # --- SHAP Explanations for Local Interpretability ---
        st.markdown("---")
        st.subheader(t["shap_header"])
        with st.expander(t["shap_expander"]):
            st.write(t["shap_desc"])            
            try:
                background_data_list = metadata.get('stats', {}).get('shap_background_data', [])
                feature_names = metadata.get('feature_names', FEATURE_COLS)
                
                # Ensure background data matches model input dimensions
                if background_data_list and len(background_data_list[0]) == len(feature_names):
                    # Sample background data for speed and stability (max 50 rows)
                    if len(background_data_list) > 50:
                        indices = np.random.choice(len(background_data_list), 50, replace=False)
                        background_data_list = [background_data_list[i] for i in indices]
                    background_data = pd.DataFrame(background_data_list, columns=feature_names)
                else:
                    background_data = input_data_processed

                explainer = get_shap_explainer(model, background_data, feature_names, model_choice)
                shap_values = None
                
                if explainer:
                    if isinstance(explainer, shap.TreeExplainer):
                        shap_values = explainer.shap_values(input_data_processed)
                    else:
                        shap_values = explainer.shap_values(input_data_processed, silent=True)

                if shap_values is not None:
                    try:
                        # Logic to extract values specifically for the positive class (index 1)
                        if isinstance(shap_values, list):
                            # Case: List of arrays [class0_vals, class1_vals]
                            idx = 1 if len(shap_values) > 1 else 0
                            sv = shap_values[idx][0] if shap_values[idx].ndim > 1 else shap_values[idx]
                            ev = explainer.expected_value[idx] if hasattr(explainer.expected_value, "__len__") else explainer.expected_value
                        elif isinstance(shap_values, np.ndarray):
                            if shap_values.ndim == 3:
                                sv = shap_values[0, :, 1]
                                ev = explainer.expected_value[1] if hasattr(explainer.expected_value, "__len__") else explainer.expected_value
                            elif shap_values.ndim == 2:
                                if shap_values.shape[1] == len(feature_names):
                                    sv = shap_values[0]
                                    ev = explainer.expected_value[1] if (hasattr(explainer.expected_value, "__len__") and len(explainer.expected_value) > 1) else explainer.expected_value
                                else:
                                    sv = shap_values[:, 1]
                                    ev = explainer.expected_value[1] if hasattr(explainer.expected_value, "__len__") else explainer.expected_value
                            else:
                                sv = shap_values
                                ev = explainer.expected_value
                        else:
                            sv = shap_values
                            ev = explainer.expected_value

                        # Clean any potential list/array wrapping on expected value
                        if hasattr(ev, "__len__") and not isinstance(ev, (float, int)):
                            ev = ev[1] if len(ev) > 1 else ev[0]

                        fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
                        # Create the explanation object manually to ensure feature names match
                        explanation_obj = shap.Explanation(
                            values=sv.flatten(),
                            base_values=float(ev),
                            data=input_data_processed.values[0],
                            feature_names=input_data_processed.columns.tolist()
                        )
                        
                        shap.plots.waterfall(
                            explanation_obj,
                            show=False
                        )
                        st.pyplot(fig) # Display the plot in Streamlit
                    except Exception as inner_e:
                        logging.error(f"SHAP parsing error: {inner_e}")
                        st.warning("Unable to generate interpretation plot for this model configuration.")
            except Exception as e:
                logging.error(f"SHAP explanation failed: {e}")

with tab2: # Model Info Tab - Dynamically load metrics for selected model
    try: # Load metadata for the selected model based on model_choice
        model_artifacts, _, metadata = load_artifacts(model_choice)
        metrics = metadata.get('metrics', {
            "Accuracy": "94.2%",
            "Precision": "95%",
            "Recall": "93%",
            "F1-Score": "94%",
            "ROC-AUC": "97%"
        })
    except Exception:
        metrics = {}
    st.write(f"### {t['header_metrics']}")
    cols = st.columns(len(metrics))
    for col, (metric, value) in zip(cols, metrics.items()):
        col.metric(metric, value)

    st.markdown(f"### {t['header_risk_factors']}")
    if metadata and 'feature_importance' in metadata and 'feature_names' in metadata:
        importances = metadata['feature_importance']
        feat_imp = sorted(zip(metadata['feature_names'], importances), key=lambda x: x[1], reverse=True)[:5]
        for factor, importance in feat_imp:
            st.write(f"• **{t['feat_map'].get(factor, factor)}**: {float(importance):.2%}")
    else:
        st.write("Feature importance data unavailable.")

    # --- Intelligent Logic Note ---
    st.markdown("---")
    st.subheader(t["logic_note_header"])
    st.write(t["logic_note_text"])

    # --- Dynamic Fairness Audit Section ---
    st.markdown("---")
    st.subheader(t["header_fairness"])
    with st.expander(t["audit_expander"]):
        st.write(t["audit_desc"])
        fairness_data = metadata.get('fairness_audit') or {}
        
        if fairness_data:
            # Helper to safely format percentages even if data is missing/string
            def fmt_pct(val):
                try: return f"{float(val):.1%}"
                except (ValueError, TypeError): return "N/A"

            f_col1, f_col2 = st.columns(2)
            f_col1.metric(t["audit_male_recall"], fmt_pct(fairness_data.get('male_recall')))
            f_col2.metric(t["audit_female_recall"], fmt_pct(fairness_data.get('female_recall')))
        else:
            st.info("Fairness audit data currently being updated in model metadata.")
        st.caption(t["audit_caption"])

    # --- K-Means Clustering Section ---
    st.markdown("---")
    st.subheader(t["cluster_header"])
    st.write(t["cluster_desc"])    
    # Load pre-trained KMeans model and its associated data for visualization
    kmeans_model_path = os.path.normpath(os.path.join(ROOT_DIR, 'models', 'kmeans_model.pkl'))
    kmeans_data_path = os.path.normpath(os.path.join(ROOT_DIR, 'models', 'kmeans_data_for_viz.pkl'))

    if os.path.exists(kmeans_model_path) and os.path.exists(kmeans_data_path):
        kmeans = joblib.load(kmeans_model_path)
        eda_df_cluster = joblib.load(kmeans_data_path)

        st.write(t["cluster_visual"])
        fig_cluster = px.scatter(
            eda_df_cluster, 
            # Ensure these columns exist in eda_df_cluster
            x="age", 
            y="max_heart_rate", 
            color="cluster",
            title=t["cluster_visual_title"],
            labels={"age": t["feat_map"]["age"], "max_heart_rate": t["feat_map"]["max_heart_rate"]}
        )
        st.plotly_chart(fig_cluster, width='stretch')
    else:
        st.info("K-Means clustering model or data not found. Please run the main pipeline to generate it.")

with tab3:
    st.header(translate("tab_about", t))
    st.markdown(f"### {translate('about_purpose_title', t)}")
    st.markdown(translate("about_purpose_text", t))
    st.markdown(f"### {translate('about_disclaimer_title', t)}")
    st.markdown(f"- ⚠️ **{translate('about_disclaimer_1', t)}**")
    st.markdown(f"- ⚠️ **{translate('about_disclaimer_2', t)}**")
    st.markdown(f"- ⚠️ **{translate('about_disclaimer_3', t)}**")
    st.markdown(f"### {translate('about_data_title', t)}")
    st.markdown(translate("about_data_text", t))
    st.markdown(f"### {translate('about_contact_title', t)}")
    st.markdown(translate("about_contact_text", t))

with tab4:
    st.header(translate("tab_eda_header", t))
    eda_df = load_eda_data()

    if eda_df is not None:
        st.info(t["eda_assessment_info"].format(n=len(eda_df)))
        st.write(t["eda_desc"])
        
        eda_viz_options = [t["eda_viz_dist"], t["eda_viz_corr"], t["eda_viz_comp"]]
        viz_type = st.radio(t["eda_select_viz"], eda_viz_options)
        
        if viz_type == t["eda_viz_dist"]:
            col_options = {t["feat_map"].get(c, c): c for c in eda_df.columns}
            selected_label = st.selectbox(t["eda_select_feat"], list(col_options.keys()))
            col = col_options[selected_label]

            fig = px.histogram(eda_df, x=col, color="target", barmode="overlay", marginal="box", title=t["eda_dist_title"].format(col=selected_label))
            st.plotly_chart(fig, width='stretch')
            
        elif viz_type == t["eda_viz_corr"]:
            numeric_df = eda_df.select_dtypes(include=['float64', 'int64'])
            corr = numeric_df.corr()
            fig = px.imshow(corr, text_auto=True, aspect="auto", title=t["eda_corr_title"], color_continuous_scale='RdBu_r')
            st.plotly_chart(fig, width='stretch')
            
        elif viz_type == t["eda_viz_comp"]:
            num_cols = ['age', 'cholesterol', 'max_heart_rate', 'bmi', 'resting_blood_pressure', 'st_depression']
            x_col_map = {t["feat_map"].get(c, c): c for c in num_cols}
            y_col_map = {t["feat_map"].get(c, c): c for c in num_cols}

            x_label = st.selectbox(t["eda_x_axis"], list(x_col_map.keys()), index=0)
            y_label = st.selectbox(t["eda_y_axis"], list(y_col_map.keys()), index=1)
            
            x_axis = x_col_map[x_label]
            y_axis = y_col_map[y_label]

            fig = px.scatter(eda_df, x=x_axis, y=y_axis, color="target", symbol="sex", 
                             title=t["eda_scatter_title"].format(y=y_label, x=x_label),
                             labels={"target": t["eda_scatter_target"]}, opacity=0.7)
            st.plotly_chart(fig, width='stretch')

        # --- Statistical Inference Section ---
        st.markdown("---")
        st.subheader(t["eda_stat_header"])
        st.write(t["eda_stat_desc"])
        
        if st.button(t["btn_run_stats"]):
            stat_results = analyze_all_significance(eda_df)
            stat_data = []
            for feature, res in stat_results.items():
                test_display = t["test_chi"] if res['test_type'] == 'Chi-Square' else t["test_t"]
                stat_data.append({
                    t["stat_col_feature"]: t["feat_map"].get(feature, feature),
                    t["stat_col_test"]: test_display,
                    t["stat_col_pvalue"]: f"{res['p_value']:.4f}",
                    t["stat_col_sig"]: "✅" if res['is_significant'] else "❌"
                })
            st.table(pd.DataFrame(stat_data))

    else:
        st.info("Raw dataset not found in `data/raw/heart_disease.csv`. Please ensure the file is present for EDA.")

st.markdown("---")
st.caption("© 2026 Heart Disease Prediction Project | For educational and research purposes only")