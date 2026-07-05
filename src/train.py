import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from data_generator import load_data
from ml_core import get_svm_pipeline, get_svm_grid_search, evaluate_model

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def train_model():
    print("Loading data...")
    df = load_data(os.path.join(BASE_DIR, 'data', 'TUANDROMD.csv'))
    df = df.drop_duplicates().dropna().reset_index(drop=True)
    
    X = df.drop(columns=['Label'])
    y_raw = df['Label']
    
    print("Encoding labels...")
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Configuring SVM Grid Search...")
    pipeline = get_svm_pipeline()
    grid_search = get_svm_grid_search(pipeline)
    
    print("Training and tuning model (this may take a minute)...")
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    
    print(f"Best parameters found: {grid_search.best_params_}")
    
    print("Evaluating model...")
    metrics, report_dict = evaluate_model(best_model, X_test, y_test, target_names=le.classes_)
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
        
    print("Saving model and artifacts...")
    os.makedirs(os.path.join(BASE_DIR, 'models'), exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, 'reports'), exist_ok=True)
    
    joblib.dump(best_model, os.path.join(BASE_DIR, 'models', 'best_malware_detection_model.joblib'))
    joblib.dump(le, os.path.join(BASE_DIR, 'models', 'label_encoder.joblib'))
    
    with open(os.path.join(BASE_DIR, 'reports', 'classification_reports.json'), 'w') as f:
        json.dump(report_dict, f, indent=4)
        
    pd.DataFrame([metrics]).to_csv(os.path.join(BASE_DIR, 'reports', 'svm_metrics.csv'), index=False)
    
    print("Training completed successfully!")

if __name__ == "__main__":
    train_model()
