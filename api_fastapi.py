from fastapi import FastAPI, HTTPException, UploadFile, File
import pandas as pd
import joblib
import io
import uvicorn

app = FastAPI(
    title="Android Malware Detection API",
    description="API untuk memprediksi apakah sebuah aplikasi Android merupakan Malware atau Goodware berdasarkan ekstraksi fitur statis.",
    version="1.0.0"
)

# Global variables untuk model
model = None
classes = ['goodware', 'malware']

@app.on_event("startup")
def load_model():
    global model, classes
    try:
        model = joblib.load('models/best_malware_detection_model.joblib')
        encoder = joblib.load('models/label_encoder.joblib')
        classes = encoder.classes_
    except Exception as e:
        print(f"Warning: Model atau Encoder belum digenerate. Harap run train.py. Error: {e}")

@app.get("/")
def read_root():
    return {"message": "Welcome to Android Malware Detection API. Gunakan endpoint /predict untuk inferensi."}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Hanya file CSV yang didukung.")
        
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        df = df.dropna().reset_index(drop=True)
        
        # Buang kolom Label jika ada
        if 'Label' in df.columns:
            X = df.drop(columns=['Label'])
        else:
            X = df
            
        predictions = model.predict(X)
        pred_labels = [classes[p] for p in predictions]
        
        results = []
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)
            for i, (label, prob) in enumerate(zip(pred_labels, probs)):
                results.append({
                    "row_index": i,
                    "prediction": label,
                    "prob_goodware": round(float(prob[0]), 4),
                    "prob_malware": round(float(prob[1]), 4)
                })
        else:
            for i, label in enumerate(pred_labels):
                results.append({
                    "row_index": i,
                    "prediction": label
                })
                
        return {
            "status": "success",
            "total_processed": len(results),
            "results": results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("api_fastapi:app", host="0.0.0.0", port=8000, reload=True)
