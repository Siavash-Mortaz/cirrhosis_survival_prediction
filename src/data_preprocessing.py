"""
Data preprocessing module for cirrhosis survival prediction.
Handles data loading, cleaning, encoding, and scaling.
"""

import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def load_data(data_path: str) -> pd.DataFrame:
    """
    Load the cirrhosis dataset from CSV file.
    
    Args:
        data_path: Path to the CSV file
        
    Returns:
        DataFrame containing the loaded data
    """
    df = pd.read_csv(data_path)
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the dataset by handling missing values and encoding categorical variables.
    
    Args:
        df: Raw DataFrame
        
    Returns:
        Preprocessed DataFrame
    """
    # Handle missing values
    df = df.dropna()
    
    # Convert categorical variables to numerical using one-hot encoding
    df = pd.get_dummies(df)
    
    # Convert float values to int numbers and round them
    df['Bilirubin'] = round(df['Bilirubin'] * 10)
    df['Albumin'] = round(df['Albumin'] * 100)
    df['SGOT'] = round(df['SGOT'] * 100)
    df['Prothrombin'] = round(df['Prothrombin'] * 10)
    df['Alk_Phos'] = round(df['Alk_Phos'] * 10)
    df['Age'] = round(df['Age'] / 365)
    
    # Remove useless columns
    columns_to_drop = ['ID', 'Status_CL', 'Status_C', 'N_Days']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
    
    return df


def split_features_target(df: pd.DataFrame) -> tuple:
    """
    Split the dataset into features (X) and target variable (y).
    
    Args:
        df: Preprocessed DataFrame
        
    Returns:
        Tuple of (X, y) where X is features and y is target
    """
    X = df.drop(columns='Status_D')
    y = df['Status_D']
    return X, y


def scale_features(X_train, X_test):
    """
    Scale features using MinMaxScaler.
    
    Args:
        X_train: Training features
        X_test: Testing features
        
    Returns:
        Tuple of (scaler, X_train_scaled, X_test_scaled)
    """
    scaler = MinMaxScaler()
    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return scaler, X_train_scaled, X_test_scaled

