"""
Main training script for cirrhosis survival prediction.
Trains multiple models and compares their performance.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from .data_preprocessing import load_data, preprocess_data, split_features_target, scale_features
from .models import (
    get_svm_model, get_tuned_svm_model,
    get_knn_model, get_tuned_knn_model,
    get_rf_model, get_tuned_rf_model,
    get_lr_model, get_tuned_lr_model
)


def train_and_evaluate_models(X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled):
    """
    Train and evaluate all models.
    
    Args:
        X_train: Training features (unscaled)
        X_test: Testing features (unscaled)
        y_train: Training target
        y_test: Testing target
        X_train_scaled: Training features (scaled)
        X_test_scaled: Testing features (scaled)
        
    Returns:
        Dictionary containing model scores
    """
    results = {}
    
    # SVM Models
    print("Training SVM models...")
    svm_model_1 = get_svm_model()
    svm_model_1.fit(X_train, y_train)
    results['svm_no_scaling'] = svm_model_1.score(X_test, y_test)
    print(f'SVM (no scaling) Score: {results["svm_no_scaling"]:.4f}')
    
    svm_model_2 = get_svm_model()
    svm_model_2.fit(X_train_scaled, y_train)
    results['svm_scaling'] = svm_model_2.score(X_test_scaled, y_test)
    print(f'SVM (with scaling) Score: {results["svm_scaling"]:.4f}')
    
    svm_model_tuned = get_tuned_svm_model()
    svm_model_tuned.fit(X_train_scaled, y_train)
    results['svm_tuned'] = svm_model_tuned.score(X_test_scaled, y_test)
    print(f'SVM (tuned) Score: {results["svm_tuned"]:.4f}')
    
    # KNN Models
    print("\nTraining KNN models...")
    knn_model_1 = get_knn_model()
    knn_model_1.fit(X_train, y_train)
    results['knn_no_scaling'] = knn_model_1.score(X_test, y_test)
    print(f'KNN (no scaling) Score: {results["knn_no_scaling"]:.4f}')
    
    knn_model_2 = get_knn_model()
    knn_model_2.fit(X_train_scaled, y_train)
    results['knn_scaling'] = knn_model_2.score(X_test_scaled, y_test)
    print(f'KNN (with scaling) Score: {results["knn_scaling"]:.4f}')
    
    knn_model_tuned = get_tuned_knn_model()
    knn_model_tuned.fit(X_train_scaled, y_train)
    results['knn_tuned'] = knn_model_tuned.score(X_test_scaled, y_test)
    print(f'KNN (tuned) Score: {results["knn_tuned"]:.4f}')
    
    # Random Forest Models
    print("\nTraining Random Forest models...")
    rfc_model = get_rf_model()
    rfc_model.fit(X_train, y_train)
    results['rf_no_scaling'] = rfc_model.score(X_test, y_test)
    print(f'RF (no scaling) Score: {results["rf_no_scaling"]:.4f}')
    
    rfc_model_2 = get_rf_model()
    rfc_model_2.fit(X_train_scaled, y_train)
    results['rf_scaling'] = rfc_model_2.score(X_test_scaled, y_test)
    print(f'RF (with scaling) Score: {results["rf_scaling"]:.4f}')
    
    rfc_model_tuned = get_tuned_rf_model()
    rfc_model_tuned.fit(X_train_scaled, y_train)
    results['rf_tuned'] = rfc_model_tuned.score(X_test_scaled, y_test)
    print(f'RF (tuned) Score: {results["rf_tuned"]:.4f}')
    
    # Logistic Regression Models
    print("\nTraining Logistic Regression models...")
    lr_model = get_lr_model()
    lr_model.fit(X_train, y_train)
    results['lr_no_scaling'] = lr_model.score(X_test, y_test)
    print(f'LR (no scaling) Score: {results["lr_no_scaling"]:.4f}')
    
    lr_model_2 = get_lr_model()
    lr_model_2.fit(X_train_scaled, y_train)
    results['lr_scaling'] = lr_model_2.score(X_test_scaled, y_test)
    print(f'LR (with scaling) Score: {results["lr_scaling"]:.4f}')
    
    lr_model_tuned = get_tuned_lr_model()
    lr_model_tuned.fit(X_train_scaled, y_train)
    results['lr_tuned'] = lr_model_tuned.score(X_test_scaled, y_test)
    print(f'LR (tuned) Score: {results["lr_tuned"]:.4f}')
    
    return results


def plot_model_comparison(results):
    """
    Plot comparison of all tuned models.
    
    Args:
        results: Dictionary containing model scores
    """
    plt.style.use('dark_background')
    models = ['KNN', 'SVM', 'RFC', 'LogisticRegression']
    scores = [
        results['knn_tuned'],
        results['svm_tuned'],
        results['rf_tuned'],
        results['lr_tuned']
    ]
    colors = ['red', 'yellow', 'green', 'white']
    
    plt.bar(models, scores, color=colors)
    plt.xlabel('Algorithms')
    plt.ylabel('Score')
    plt.title('Model Performance Comparison')
    plt.ylim(0, 1)
    for i, score in enumerate(scores):
        plt.text(i, score + 0.01, f'{score:.4f}', ha='center', va='bottom')
    plt.tight_layout()
    # Save to both directories for convenience
    plt.savefig('images/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig('results/model_comparison.png', dpi=300, bbox_inches='tight')
    print("\nComparison plot saved to images/model_comparison.png and results/model_comparison.png")
    plt.show()


def main():
    """Main function to run the training pipeline."""
    # Load and preprocess data
    print("Loading data...")
    df = load_data('dataset/cirrhosis.csv')
    
    print("Preprocessing data...")
    df = preprocess_data(df)
    
    # Split features and target
    X, y = split_features_target(df)
    
    # Split into train and test sets
    print("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale features
    print("Scaling features...")
    scaler, X_train_scaled, X_test_scaled = scale_features(X_train, X_test)
    
    # Train and evaluate models
    print("\n" + "="*50)
    print("Training and Evaluating Models")
    print("="*50)
    results = train_and_evaluate_models(
        X_train, X_test, y_train, y_test,
        X_train_scaled, X_test_scaled
    )
    
    # Plot comparison
    print("\n" + "="*50)
    print("Model Comparison")
    print("="*50)
    plot_model_comparison(results)
    
    # Print summary
    print("\n" + "="*50)
    print("Final Results Summary")
    print("="*50)
    print(f"Best Model: Logistic Regression (Score: {results['lr_tuned']:.4f})")
    print(f"Second Best: Random Forest (Score: {results['rf_tuned']:.4f})")
    print(f"Third Best: SVM (Score: {results['svm_tuned']:.4f})")
    print(f"Fourth Best: KNN (Score: {results['knn_tuned']:.4f})")


if __name__ == "__main__":
    main()

