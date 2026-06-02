import pandas as pd
import os
from sklearn.model_selection import train_test_split

def load_data(file_path):
    """
    Load dataset from a specified file path.

    Parameters:
    file_path (str): The path to the CSV data file.

    Returns:
    pd.DataFrame: The loaded dataset, or None if an error occurs.
    """
    try:
        # Check if the file exists before loading
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"The file {os.path.relpath(file_path)} does not exist.")

        # Load the CSV file into a Pandas DataFrame
        df = pd.read_csv(file_path)
        try:
            display_path = os.path.relpath(file_path)
        except Exception:
            display_path = file_path
        print(f"SUCCESS: Data loaded successfully from {display_path}")
        print(f"Dataset Shape: {df.shape[0]} rows and {df.shape[1]} columns.")

        return df

    except FileNotFoundError as fnf_error:
        print(f"ERROR: {fnf_error}")
        return None
    except Exception as e:
        print(f"UNEXPECTED ERROR: An error occurred while loading the data: {e}")
        return None

def save_processed_data(df, file_path):
    """
    Save processed dataset to a specified file path.

    Parameters:
    df (pd.DataFrame): The processed dataset
    file_path (str): The path to save the CSV file
    """
    try:
        # Ensure the directory exists before saving
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        df.to_csv(file_path, index=False)
        try:
            display_path = os.path.relpath(file_path)
        except Exception:
            display_path = file_path
        print(f"SUCCESS: Processed data saved to {display_path}")
    except Exception as e:
        print(f"ERROR: Failed to save data to {file_path}: {e}")

def split_data(X, y, test_size=0.2, val_size=0.2, random_state=42):
    """
    Split data into train, validation, and test sets.

    Parameters:
    X (pd.DataFrame): Features
    y (pd.Series): Target
    test_size (float): Proportion of test set
    val_size (float): Proportion of validation set from remaining data
    random_state (int): Random state for reproducibility

    Returns:
    tuple: X_train, X_val, X_test, y_train, y_val, y_test
    """
    # First split: train + val and test
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    # Second split: train and val
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=y_temp)

    print(f"Data split completed:")
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")

    return X_train, X_val, X_test, y_train, y_val, y_test

# Example usage (This will only run if you execute this specific file)
if __name__ == "__main__":
    # Use a project-relative path for example usage
    sample_path = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'raw', 'heart_disease_dirty_data.csv'))
    data = load_data(sample_path)
    if data is not None:
        print(data.head())