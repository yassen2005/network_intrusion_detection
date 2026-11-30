"""
SENTINEL-X — Prediction Script
================================
Loads trained models from models/ and predicts on new CSV data.

Usage:
    python predict.py --input data/new_traffic.csv --model rf_full
    python predict.py --input data/new_traffic.csv --model rf_pca
    python predict.py --input data/new_traffic.csv --model lgbm_full
    python predict.py --input data/new_traffic.csv --model lgbm_kbest
"""

import argparse
import pandas as pd
import numpy as np
import joblib
import os
import sys

MODEL_DIR = 'models/'

MODELS = {
    'rf_full':  ('rf_full.pkl',  'full'),
    'rf_pca':   ('rf_pca.pkl',   'pca'),
    'lgbm_full':  ('lgbm_full.pkl',  'full'),
    'lgbm_kbest': ('lgbm_kbest.pkl', 'kbest'),
}

def load_artifacts():
    print('Loading models and preprocessing artifacts...')
    artifacts = {}
    for name in ['scaler', 'pca', 'selector', 'label_encoder', 'feature_cols']:
        path = os.path.join(MODEL_DIR, f'{name}.pkl')
        if not os.path.exists(path):
            print(f'ERROR: {path} not found. Run the notebook first to train models.')
            sys.exit(1)
        artifacts[name] = joblib.load(path)
    return artifacts


def preprocess(df, artifacts):
    feature_cols = artifacts['feature_cols']
    scaler       = artifacts['scaler']
    pca          = artifacts['pca']
    selector     = artifacts['selector']

    # Keep only known feature columns
    available = [c for c in feature_cols if c in df.columns]
    missing   = [c for c in feature_cols if c not in df.columns]
    if missing:
        print(f'Warning: {len(missing)} features missing, filling with 0: {missing[:5]}...')

    X = df.reindex(columns=feature_cols, fill_value=0)
    X = X.apply(pd.to_numeric, errors='coerce')
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(X.median(), inplace=True)

    X_sc    = scaler.transform(X)
    X_pca   = pca.transform(X_sc)
    X_kbest = selector.transform(X_sc)

    return X, X_sc, X_pca, X_kbest


def predict(input_path, model_name):
    if model_name not in MODELS:
        print(f'Unknown model: {model_name}. Choose from: {list(MODELS.keys())}')
        sys.exit(1)

    # Load data
    print(f'Loading data from {input_path}...')
    df = pd.read_csv(input_path, low_memory=False)
    df.columns = df.columns.str.strip()
    print(f'  Shape: {df.shape}')

    # Load artifacts
    artifacts = load_artifacts()
    le = artifacts['label_encoder']

    # Load chosen model
    model_file, input_type = MODELS[model_name]
    model_path = os.path.join(MODEL_DIR, model_file)
    if not os.path.exists(model_path):
        print(f'ERROR: {model_path} not found. Run the notebook first.')
        sys.exit(1)
    model = joblib.load(model_path)
    print(f'Model loaded: {model_name}')

    # Preprocess
    X, X_sc, X_pca, X_kbest = preprocess(df, artifacts)

    # Select right input version
    input_map = {
        'full':        X,
        'full_scaled': X_sc,
        'pca':         X_pca,
        'kbest':       X_kbest,
    }
    X_input = input_map[input_type]

    # Predict
    print('Running prediction...')
    y_pred = model.predict(X_input)
    y_proba = model.predict_proba(X_input) if hasattr(model, 'predict_proba') else None

    labels = le.inverse_transform(y_pred)

    # Build results
    results = df.copy()
    results['PREDICTED_CLASS'] = labels
    if y_proba is not None:
        results['CONFIDENCE'] = y_proba.max(axis=1).round(4)
        for i, cls in enumerate(le.classes_):
            results[f'PROB_{cls}'] = y_proba[:, i].round(4)

    # Save
    out_path = input_path.replace('.csv', f'_predictions_{model_name}.csv')
    results.to_csv(out_path, index=False)
    print(f'\nPredictions saved to: {out_path}')

    # Summary
    print('\n=== Prediction Summary ===')
    print(pd.Series(labels).value_counts().to_string())
    print(f'\nTotal flows: {len(labels)}')
    threats = (labels != 'BENIGN').sum()
    print(f'Threats detected: {threats} ({threats/len(labels)*100:.2f}%)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SENTINEL-X Prediction Script')
    parser.add_argument('--input', required=True, help='Path to input CSV file')
    parser.add_argument('--model', default='rf_full',
                        choices=list(MODELS.keys()),
                        help='Model to use for prediction')
    args = parser.parse_args()
    predict(args.input, args.model)
