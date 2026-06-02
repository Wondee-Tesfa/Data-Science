import os
import pandas as pd
from src.data.data_loader import load_data, split_data
from src.features.build_features import process_features
from src.models.train_model import (
    select_best_features, # Import RFE function
    train_random_forest, train_logistic_regression, train_pytorch_nn,
    train_baseline_model, handle_imbalanced_data,
    save_model, save_model_metadata
)
from src.models.train_model import train_svm # Import SVM trainer
from src.visualization.visualize import plot_confusion_matrix, plot_roc_curve
from sklearn.metrics import accuracy_score, recall_score

def run_full_pipeline():
    # 1. Load Data
    raw_data_path = "data/raw/heart_disease_dirty_data.csv"
    df = load_data(raw_data_path)
    if df is None: return

    # 2. Process Features
    # This includes clinical sanitization, missing values, engineering, and initial scaling
    # Pass all FEATURE_COLS for initial processing before RFE
    X_processed_all, y, scaler, computed_stats = process_features(df, for_training=True, selected_features=None)

    # 2b. Automated Feature Selection (RFE)
    print("Performing Recursive Feature Elimination (RFE)...")
    selected_features = select_best_features(X_processed_all, y, n_features=12)
    X_scaled = X_processed_all[selected_features] # Filter X_processed_all to only include selected features
    print(f"Selected features: {selected_features}")

    # 3. Split Data
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X_scaled, y)
    
    # 3b. Handle Imbalanced Data using SMOTE
    print("Applying SMOTE to training data...")
    X_train_res, y_train_res = handle_imbalanced_data(X_train.copy(), y_train.copy()) # Use .copy() to avoid modifying original

    # 4. Train Models
    models = {}
    all_metrics = {}

    print("Training Baseline Model...")
    base_model = train_baseline_model(X_train_res, y_train_res) # DummyClassifier doesn't need X_val
    models["Baseline"] = base_model

    print("Training Random Forest Model...")
    rf_model = train_random_forest(X_train_res, y_train_res, tune_hyperparams=True)
    models["Random Forest (Optimized)"] = rf_model
    
    print("Training Logistic Regression Model...")
    lr_model = train_logistic_regression(X_train_res, y_train_res) # Now uses GridSearchCV internally
    models["Logistic Regression"] = lr_model

    print("Training SVM Model...")
    svm_model = train_svm(X_train_res, y_train_res)
    models["SVM"] = svm_model
    
    print("Training PyTorch Neural Network...")
    # Pass validation data for early stopping
    nn_model = train_pytorch_nn(X_train_res, y_train_res, X_val, y_val, epochs=200, patience=20) # Increased epochs/patience
    models["Neural Network (PyTorch)"] = nn_model

    # 5. Evaluate all models and save the best one's metrics
    best_model_name = ""
    best_recall = -1 # Focus on recall for medical applications

    for name, model in models.items():
        print(f"\nEvaluating {name} on test set...")
        if isinstance(model, torch.nn.Module):
            y_pred_proba = model(torch.FloatTensor(X_test.values)).detach().numpy().flatten()
            y_pred = (y_pred_proba >= 0.5).astype(int)
        else:
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else (y_pred if name == "Baseline" else None)

        current_accuracy = accuracy_score(y_test, y_pred)
        current_recall = recall_score(y_test, y_pred)
        current_precision = precision_score(y_test, y_pred)
        current_f1 = f1_score(y_test, y_pred)
        current_roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None

        all_metrics[name] = {
            "Accuracy": f"{current_accuracy:.2%}",
            "Precision": f"{current_precision:.2%}",
            "Recall": f"{current_recall:.2%}",
            "F1-Score": f"{current_f1:.2%}",
            "ROC-AUC": f"{current_roc_auc:.2f}" if current_roc_auc is not None else "N/A"
        }
        print(f"  Accuracy: {current_accuracy:.2%}, Recall: {current_recall:.2%}, Precision: {current_precision:.2%}, F1-Score: {current_f1:.2%}")

        if current_recall > best_recall:
            best_recall = current_recall
            best_model_name = name

    print(f"\nBest model based on Recall: {best_model_name}")
    final_metrics = all_metrics[best_model_name]
    
    # Save comparison report to reports folder
    os.makedirs("reports/Evaluation results", exist_ok=True)
    comparison_df = pd.DataFrame(all_metrics).T
    comparison_df.to_csv("reports/Evaluation results/model_comparison.csv")
    print("Model comparison report saved to reports/Evaluation results/")

    # 6. Save Artifacts
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports/figures", exist_ok=True)
    import joblib
    
    # Generate and save figures for the best model (assuming RF for now)
    best_model = models["Random Forest (Optimized)"]
    y_pred_best = best_model.predict(X_test)
    y_prob_best = best_model.predict_proba(X_test)[:, 1]
    
    plot_confusion_matrix(y_test, y_pred_best, 
                         output_path="reports/figures/confusion_matrix.png")
    plot_roc_curve(y_test, y_prob_best, 
                  output_path="reports/figures/roc_curve.png")
    print("Evaluation figures saved to reports/figures/")

    # Save all trained models
    save_model(models["Random Forest (Optimized)"], "models/heart_disease_rf_model.pkl")
    save_model(models["Logistic Regression"], "models/heart_disease_lr_model.pkl")
    save_model(models["Neural Network (PyTorch)"], "models/heart_disease_nn_model.pkl") # Will save as .pth internally
    
    joblib.dump(scaler, "models/preprocessing.pkl")
    
    save_model_metadata(
        rf_model, 
        "models/model_metadata.json", 
        "Random Forest (Optimized)", 
        final_metrics, 
        stats=computed_stats, # This now includes shap_background_data
        feature_names=selected_features, # Pass selected features explicitly
        X_test=X_test,
        y_test=y_test
    )

    # 7. Train and Save K-Means for Streamlit (for recommendations)
    print("\nTraining K-Means for patient segmentation...")
    numeric_cols_for_kmeans = ['age', 'cholesterol', 'max_heart_rate', 'bmi', 'resting_blood_pressure']
    # Use X_processed_all before RFE for broader patient profiling
    X_kmeans_data = X_processed_all[numeric_cols_for_kmeans].fillna(X_processed_all[numeric_cols_for_kmeans].median())
    clusters, kmeans_model = perform_kmeans_clustering(X_kmeans_data, n_clusters=3)
    X_kmeans_data['cluster'] = clusters.astype(str) # Add cluster info for visualization
    joblib.dump(kmeans_model, "models/kmeans_model.pkl")
    joblib.dump(X_kmeans_data, "models/kmeans_data_for_viz.pkl") # Save data with clusters for Streamlit viz
    print("K-Means model and data for visualization saved.")

    print("Pipeline completed successfully! Models are ready for Streamlit.")

if __name__ == "__main__":
    # Add necessary imports for evaluation metrics
    from sklearn.metrics import precision_score, f1_score, roc_auc_score
    run_full_pipeline()