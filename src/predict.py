import os
import joblib
import pandas as pd
from data_generator import load_data, generate_synthetic_samples

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def predict():
    model_path = os.path.join(BASE_DIR, 'models', 'best_malware_detection_model.joblib')
    encoder_path = os.path.join(BASE_DIR, 'models', 'label_encoder.joblib')
    
    print(f"Loading model from {model_path}...")
    try:
        model = joblib.load(model_path)
        # Try to load encoder, fallback to hardcoded if not found (since notebook didn't save it initially)
        try:
            le = joblib.load(encoder_path)
            classes = le.classes_
        except FileNotFoundError:
            classes = ['goodware', 'malware']
    except FileNotFoundError:
        print("Model not found. Please run train.py first.")
        return

    print("Generating synthetic data for prediction...")
    df = load_data(os.path.join(BASE_DIR, 'data', 'TUANDROMD.csv'))
    X_new = generate_synthetic_samples(df, n_samples=5)
    
    print("Making predictions...")
    predictions = model.predict(X_new)
    
    results = X_new.iloc[:, :5].copy() # show first 5 features for display
    results['PREDICTION'] = [classes[p] for p in predictions]
    
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_new)
        results['PROB_GOODWARE'] = probs[:, 0]
        results['PROB_MALWARE'] = probs[:, 1]
        
    print("\nPrediction Results:")
    print(results.to_string())

if __name__ == "__main__":
    predict()
