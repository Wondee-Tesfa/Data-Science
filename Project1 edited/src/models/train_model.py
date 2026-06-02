import torch
import pandas as pd
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.cluster import KMeans
from imblearn.over_sampling import SMOTE
from sklearn.metrics import recall_score
from sklearn.feature_selection import RFE
import joblib
import json
import os
from src.features.build_features import FEATURE_COLS

def handle_imbalanced_data(X_train, y_train):
    """
    Apply SMOTE to handle imbalanced data.

    Parameters:
    X_train (pd.DataFrame): Training features
    y_train (pd.Series): Training target

    Returns:
    tuple: Resampled X_train, y_train
    """
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return X_resampled, y_resampled

def select_best_features(X, y, n_features=12):
    """
    Automates feature selection using Recursive Feature Elimination (RFE).
    This function is moved here from build_features.py to be part of the model selection process.
    """
    # Use a simple classifier for RFE, e.g., Logistic Regression or a shallow Random Forest
    estimator = RandomForestClassifier(n_estimators=50, random_state=42)
    selector = RFE(estimator, n_features_to_select=n_features, step=1)
    selector = selector.fit(X, y)
    
    selected_features = X.columns[selector.support_].tolist()
    return selected_features


def train_baseline_model(X_train, y_train):
    """Trains a simple baseline model for comparison."""
    model = DummyClassifier(strategy="most_frequent")
    model.fit(X_train, y_train)
    return model

def train_logistic_regression(X_train, y_train):
    """
    Train Logistic Regression model.

    Parameters:
    X_train (pd.DataFrame): Training features
    y_train (pd.Series): Training target

    Returns:
    model: Trained model
    """
    # Use GridSearchCV for more robust Logistic Regression training
    param_grid = {'C': [0.01, 0.1, 1, 10, 100]}
    lr = LogisticRegression(random_state=42, max_iter=1000, solver='liblinear') # liblinear supports L1/L2
    grid_search = GridSearchCV(lr, param_grid, cv=5, scoring='recall', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    model = grid_search.best_estimator_
    print(f"Best Logistic Regression parameters: {grid_search.best_params_}")

    return model

def train_random_forest(X_train, y_train, tune_hyperparams=False):
    """
    Train Random Forest model with optional hyperparameter tuning.
    """
    if tune_hyperparams:
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10]
        }
        rf = RandomForestClassifier(random_state=42)
        model = GridSearchCV(rf, param_grid, cv=5, scoring='recall', n_jobs=-1)
        model.fit(X_train, y_train)
        print(f"Best parameters: {model.best_params_}")
        return model.best_estimator_
    else:
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        return model

def train_svm(X_train, y_train):
    """
    Train SVM model.

    Parameters:
    X_train (pd.DataFrame): Training features
    y_train (pd.Series): Training target

    Returns:
    model: Trained model
    """
    # Using GridSearchCV for SVM as well for better hyperparameter tuning
    param_grid = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
    svm = SVC(probability=True, random_state=42)
    grid_search = GridSearchCV(svm, param_grid, cv=5, scoring='recall', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    model = grid_search.best_estimator_
    print(f"Best SVM parameters: {grid_search.best_params_}")
    return model

class HeartDiseaseNet(nn.Module):
    def __init__(self, input_dim):
        super(HeartDiseaseNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

def train_pytorch_nn(X_train, y_train, X_val, y_val, epochs=100, patience=10):
    """
    Deep implementation using PyTorch to satisfy Chapter 5 requirements.
    Demonstrates manual training loop, convergence handling, and layer tuning.
    """
    X_tensor = torch.FloatTensor(X_train.values)
    y_tensor = torch.FloatTensor(y_train.values).view(-1, 1)
    
    model = HeartDiseaseNet(X_train.shape[1])
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    X_val_tensor = torch.FloatTensor(X_val.values)
    y_val_tensor = torch.FloatTensor(y_val.values).view(-1, 1)

    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_state = None

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X_tensor)
        loss = criterion(outputs, y_tensor)
        loss.backward()
        optimizer.step()

        # Evaluate on validation set for early stopping
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor)
        model.train() # Set back to train mode

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_model_state = model.state_dict() # Save best model state
        else:
            epochs_no_improve += 1

        if epochs_no_improve == patience:
            print(f"Early stopping at epoch {epoch+1} as validation loss did not improve for {patience} epochs.")
            break

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}")

    if best_model_state:
        model.load_state_dict(best_model_state) # Load the best model state
    return model

def perform_kmeans_clustering(X, n_clusters=2):
    """
    Perform K-Means clustering to satisfy Section 4.6 requirements.
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X)
    return clusters, kmeans

def save_model(model, filepath):
    """
    Saves the model to a .pkl file.

    Parameters:
    model: Trained model
    filepath (str): Path to save the model
    """
    if isinstance(model, nn.Module):
        torch.save(model.state_dict(), filepath.replace('.pkl', '.pth'))
    else:
        joblib.dump(model, filepath)

    try:
        display_path = os.path.relpath(filepath)
    except Exception:
        display_path = filepath
    print(f"Model saved to {display_path}")

def save_model_metadata(model, filepath, model_name, metrics, feature_names, stats=None, fairness_audit=None, X_test=None, y_test=None):
    """ 
    Save model metadata to JSON.

    Parameters:
    model: Trained model
    filepath (str): Path to save metadata
    model_name (str): Name of the model
    metrics (dict): Model evaluation metrics
    stats (dict): Pre-calculated medians, modes, and outlier bounds
    feature_names (list): List of feature names used by the model
    fairness_audit (dict, optional): Recall metrics split by demographic (e.g., gender)
    """
    # Ensure stats dictionary exists
    if stats is None:
        stats = {}

    # Automatically calculate fairness if test data is provided
    if fairness_audit is None and X_test is not None and y_test is not None:
        # Use feature names instead of fixed index for robustness
        gender_col = 'sex' if 'sex' in X_test.columns else None # Safely get gender column
        y_pred = model.predict(X_test) if not isinstance(model, nn.Module) else (model(torch.FloatTensor(X_test.values)) > 0.5).numpy()
        
        # Define masks based on the gender_col
        male_mask = (X_test[gender_col] == 1.0) if gender_col else pd.Series([False]*len(X_test))
        female_mask = (X_test[gender_col] == 0.0) if gender_col else pd.Series([False]*len(X_test))
        fairness_audit = {
            # Ensure masks are applied to y_test and y_pred correctly
            "male_recall": float(recall_score(y_test[male_mask], y_pred[male_mask])) if any(male_mask) else 0.0,
            "female_recall": float(recall_score(y_test[female_mask], y_pred[female_mask])) if any(female_mask) else 0.0
        }

    # Safe retrieval of feature importances
    feat_imp = getattr(model, 'feature_importances_', None)

    # Add SHAP background data to stats
    if 'shap_background_data' in stats and isinstance(stats['shap_background_data'], pd.DataFrame):
        # Convert DataFrame to list of lists for JSON serialization
        stats['shap_background_data'] = stats['shap_background_data'].values.tolist()

    metadata = {
        'model_name': model_name,
        'metrics': metrics,
        'feature_names': feature_names,
        'stats': stats,
        'fairness_audit': fairness_audit,
        'feature_importance': feat_imp.tolist() if feat_imp is not None else None
    }
    with open(filepath, 'w') as f:
        json.dump(metadata, f, indent=4)
    try:
        display_path = os.path.relpath(filepath)
    except Exception:
        display_path = filepath
    print(f"Model metadata saved to {display_path}")