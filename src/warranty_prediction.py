"""
Warranty Return Prediction Module

Train and evaluate machine learning models to predict warranty return probability.
"""

import pandas as pd
import numpy as np
from typing import Any
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    accuracy_score
)
import pickle
from pathlib import Path


class WarrantyPredictor:
    """
    Warranty return prediction model with training and evaluation.
    """
    
    def __init__(self, model_type: str = 'random_forest'):
        """
        Initialize predictor.
        
        Args:
            model_type: Type of model ('random_forest' or 'gradient_boosting')
        """
        self.model_type = model_type
        self.model = None
        self.label_encoders = {}
        self.feature_names = None
        self.categorical_cols = [
            'vendor', 'category', 'technology', 'region', 
            'country', 'site_type', 'reason_code'
        ]
        
    def _get_model(self):
        """Get model instance based on type."""
        if self.model_type == 'random_forest':
            return RandomForestClassifier(
                n_estimators=300,
                max_depth=20,
                min_samples_split=10,
                min_samples_leaf=5,
                max_features='sqrt',
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == 'gradient_boosting':
            return GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=7,
                min_samples_split=20,
                min_samples_leaf=10,
                subsample=0.8,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def encode_features(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical features.
        
        Args:
            X: Feature dataframe
            fit: Whether to fit encoders (True for train, False for test)
            
        Returns:
            Encoded feature dataframe
        """
        X_encoded = X.copy()
        
        for col in self.categorical_cols:
            if col in X_encoded.columns:
                if fit:
                    le = LabelEncoder()
                    X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    if col in self.label_encoders:
                        # Handle unseen categories
                        le = self.label_encoders[col]
                        X_encoded[col] = X_encoded[col].astype(str).apply(
                            lambda x: le.transform([x])[0] if x in le.classes_ else -1
                        )
        
        return X_encoded
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, float]:
        """
        Train the warranty prediction model.
        
        Args:
            X_train: Training features
            y_train: Training target (warranty status)
            
        Returns:
            Dictionary with training metrics
        """
        print(f"Training {self.model_type} model...")
        
        X_train_encoded = self.encode_features(X_train, fit=True)
        self.feature_names = X_train_encoded.columns.tolist()

        self.model = self._get_model()
        self.model.fit(X_train_encoded, y_train)
        
        y_train_pred = self.model.predict(X_train_encoded)
        y_train_proba = self.model.predict_proba(X_train_encoded)[:, 1]
        
        metrics = {
            'train_accuracy': accuracy_score(y_train, y_train_pred),
            'train_roc_auc': roc_auc_score(y_train, y_train_proba),
            'train_avg_precision': average_precision_score(y_train, y_train_proba)
        }
        
        return metrics
    
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
        """
        Evaluate model on test set.
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary with evaluation metrics and predictions
        """
        if self.model is None:
            raise ValueError("Model not trained.")
        
        X_test_encoded = self.encode_features(X_test, fit=False)
        
        y_pred = self.model.predict(X_test_encoded)
        y_pred_proba = self.model.predict_proba(X_test_encoded)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'avg_precision': average_precision_score(y_test, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(
                y_test, y_pred, 
                target_names=['No Warranty', 'Under Warranty'],
                output_dict=True
            ),
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        return metrics
    
    def get_feature_importance(self, top_n: int = 25) -> pd.DataFrame:
        """
        Get feature importance from trained model.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importances
        """
        if self.model is None:
            raise ValueError("Model not trained.")
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False).head(top_n)
        
        return importance_df
    
    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """
        Make predictions on new data.
        
        Args:
            X: Features to predict
            
        Returns:
            Tuple of (predictions, probabilities)
        """
        if self.model is None:
            raise ValueError("Model not trained.")
        
        X_encoded = self.encode_features(X, fit=False)
        predictions = self.model.predict(X_encoded)
        probabilities = self.model.predict_proba(X_encoded)[:, 1]
        
        return predictions, probabilities
    
    def save(self, filepath: str):
        """Save model and encoders to file."""
        model_data = {
            'model': self.model,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'model_type': self.model_type,
            'categorical_cols': self.categorical_cols
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'WarrantyPredictor':
        """Load model from file."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        predictor = cls(model_type=model_data['model_type'])
        predictor.model = model_data['model']
        predictor.label_encoders = model_data['label_encoders']
        predictor.feature_names = model_data['feature_names']
        predictor.categorical_cols = model_data['categorical_cols']
        
        print(f"Model loaded from {filepath}")
        return predictor


def compare_models(X_train: pd.DataFrame, y_train: pd.Series,
                   X_test: pd.DataFrame, y_test: pd.Series) -> tuple[dict[str, dict], str]:
    """
    Train and compare multiple models.
    
    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        
    Returns:
        Tuple of (results dictionary, best model name)
        
    Note:
        For production deployment, use temporal train/test split:
        - Train on historical data (e.g. first 80% of time period)
        - Test on recent data (e.g. last 20% of time period)
        This prevents data leakage from historical features.
    """
    models = {
        'Random Forest': 'random_forest',
        'Gradient Boosting': 'gradient_boosting'
    }
    
    results = {}
    
    for name, model_type in models.items():
        print(f"\n{'='*60}")
        print(f"Training {name}")
        print('='*60)
        
        predictor = WarrantyPredictor(model_type=model_type)
        train_metrics = predictor.train(X_train, y_train)
        test_metrics = predictor.evaluate(X_test, y_test)
        
        results[name] = {
            'predictor': predictor,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics
        }
        
        print(f"\n{name} Test Results:")
        print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"  ROC-AUC: {test_metrics['roc_auc']:.4f}")
        print(f"  Avg Precision: {test_metrics['avg_precision']:.4f}")
    
    best_model_name = max(results.items(), 
                         key=lambda x: x[1]['test_metrics']['roc_auc'])[0]
    
    print(f"\n{'='*60}")
    print(f"BEST MODEL: {best_model_name}")
    print(f"  ROC-AUC: {results[best_model_name]['test_metrics']['roc_auc']:.4f}")
    print('='*60)
    
    return results, best_model_name


if __name__ == "__main__":
    from data_modeling import build_fact_warranty_return, prepare_for_modeling
    
    print("Testing warranty prediction pipeline...\n")
    
    fact = build_fact_warranty_return()
    df_model, target = prepare_for_modeling(fact)
    
    X = df_model.drop(target, axis=1)
    y = df_model[target]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    predictor = WarrantyPredictor(model_type='random_forest')
    predictor.train(X_train, y_train)
    metrics = predictor.evaluate(X_test, y_test)
    
    print(f"\nTest Metrics:")
    print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
