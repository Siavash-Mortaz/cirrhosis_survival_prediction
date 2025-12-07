"""
Machine learning models for cirrhosis survival prediction.
Includes SVM, KNN, Random Forest, and Logistic Regression models.
"""

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV


def get_svm_model():
    """Get SVM model with default parameters."""
    return SVC()


def get_tuned_svm_model():
    """Get tuned SVM model with best parameters."""
    return SVC(C=10, gamma='scale', kernel='linear', probability=True)


def get_svm_grid_search():
    """Get SVM grid search parameters."""
    return {
        'C': [0.1, 1, 10],
        'kernel': ['linear', 'rbf', 'poly'],
        'gamma': ['scale', 'auto', 0.1, 1],
    }


def get_knn_model():
    """Get KNN model with default parameters."""
    return KNeighborsClassifier()


def get_tuned_knn_model():
    """Get tuned KNN model with best parameters."""
    return KNeighborsClassifier(algorithm='ball_tree', n_neighbors=5, p=5, weights='distance')


def get_knn_grid_search():
    """Get KNN grid search parameters."""
    return {
        'n_neighbors': [3, 5, 7],
        'weights': ['uniform', 'distance'],
        'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute'],
        'p': [1, 2],
    }


def get_rf_model():
    """Get Random Forest model with default parameters."""
    return RandomForestClassifier(n_estimators=100, random_state=42)


def get_tuned_rf_model():
    """Get tuned Random Forest model with best parameters."""
    return RandomForestClassifier(
        max_depth=30,
        min_samples_leaf=4,
        min_samples_split=20,
        n_estimators=200,
        random_state=42
    )


def get_rf_grid_search():
    """Get Random Forest grid search parameters."""
    return {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
    }


def get_lr_model():
    """Get Logistic Regression model with default parameters."""
    return LogisticRegression(random_state=42)


def get_tuned_lr_model():
    """Get tuned Logistic Regression model with best parameters."""
    return LogisticRegression(C=10, max_iter=100, penalty='l1', solver='liblinear', random_state=42)


def get_lr_grid_search():
    """Get Logistic Regression grid search parameters."""
    return {
        'penalty': ['l1', 'l2'],
        'C': [0.001, 0.01, 0.1, 1, 10, 100],
        'solver': ['liblinear', 'saga'],
        'max_iter': [100, 200, 300],
    }


def perform_grid_search(model, param_grid, X_train, y_train, cv=5, scoring='accuracy'):
    """
    Perform grid search for hyperparameter tuning.
    
    Args:
        model: Base model instance
        param_grid: Dictionary of parameters to search
        X_train: Training features
        y_train: Training target
        cv: Number of cross-validation folds
        scoring: Scoring metric
        
    Returns:
        Best model and best parameters
    """
    grid_search = GridSearchCV(model, param_grid, cv=cv, scoring=scoring)
    grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_, grid_search.best_params_

