#!/usr/bin/env python3
"""
Warranty Return Prediction Pipeline Runner

End-to-end pipeline for warranty prediction model training and evaluation.

Usage:
    python run_warranty_prediction.py
"""

import sys
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data_modeling import (
    build_fact_warranty_return,
    prepare_for_modeling
)
from src.warranty_prediction import compare_models


def main():
    """Run the complete warranty prediction pipeline."""
    
    print("="*70)
    print("WARRANTY RETURN PREDICTION PIPELINE")
    print("="*70)
    
    print("\n[1/5] Building fact table with star schema...")
    fact = build_fact_warranty_return()
    
    print("\n[2/5] Preparing data for modeling...")
    df_model, target = prepare_for_modeling(fact)
    
    print("\n[3/5] Temporal train/test split...")
    X = df_model.drop(target, axis=1)
    y = df_model[target]
    
    split_date = fact['rma_date'].quantile(0.8)
    train_idx = fact['rma_date'] < split_date
    test_idx = fact['rma_date'] >= split_date
    
    X_train = X[train_idx]
    X_test = X[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]
    
    print(f"  Split date: {split_date.strftime('%Y-%m-%d')}")
    print(f"  Train: {X_train.shape[0]:,} samples ({y_train.mean():.1%} warranty)")
    print(f"  Test:  {X_test.shape[0]:,} samples ({y_test.mean():.1%} warranty)")
    print(f"  Temporal split ensures no data leakage in historical features")
    
    print("\n[4/5] Training and comparing models...")
    results, best_model_name = compare_models(X_train, y_train, X_test, y_test)
    
    print("\n[5/5] Saving best model...")
    best_predictor = results[best_model_name]['predictor']
    model_path = 'models/warranty_predictor.pkl'
    best_predictor.save(model_path)
    
    print("\n" + "="*70)
    print("TOP 15 MOST IMPORTANT FEATURES")
    print("="*70)
    importance = best_predictor.get_feature_importance(top_n=15)
    for idx, row in importance.iterrows():
        print(f"{idx}.  {row['feature']:35s} {row['importance']:.4f}")
    
    print("\n" + "="*70)
    print("GENERATING PREDICTIONS FOR TEST SET")
    print("="*70)
    
    predictions, probabilities = best_predictor.predict(X_test)
    
    test_predictions = pd.DataFrame({
        'actual_warranty': y_test,
        'predicted_warranty': predictions,
        'warranty_probability': probabilities
    })
    
    output_path = 'outputs/warranty_test_predictions.csv'
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    test_predictions.to_csv(output_path, index=False)
    print(f"  Saved predictions to {output_path}")
    
    print("\n" + "="*70)
    print("PIPELINE COMPLETE")
    print("="*70)
    print(f"  Best Model: {best_model_name}")
    print(f"  ROC-AUC: {results[best_model_name]['test_metrics']['roc_auc']:.4f}")
    print(f"  Accuracy: {results[best_model_name]['test_metrics']['accuracy']:.4f}")
    print(f"  Avg Precision: {results[best_model_name]['test_metrics']['avg_precision']:.4f}")
    print(f"\n  Model saved to: {model_path}")
    print(f"  Predictions saved to: {output_path}")
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
