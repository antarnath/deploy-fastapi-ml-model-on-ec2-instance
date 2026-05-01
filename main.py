from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pickle
import pandas as pd
import os
from typing import Dict

# Initialize FastAPI app
app = FastAPI(
    title="Diabetes Prediction API",
    description="ML model API for predicting diabetes based on diagnostic measurements",
    version="1.0.0"
)

# Load the trained model at startup
MODEL_PATH = "diabetes_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

print(f"Model loaded successfully from {MODEL_PATH}")

# Define input data model with validation
class DiabetesInput(BaseModel):
    Pregnancies: int = Field(..., ge=0, le=20, description="Number of pregnancies")
    Glucose: float = Field(..., ge=0, le=300, description="Plasma glucose concentration")
    BloodPressure: float = Field(..., ge=0, le=200, description="Diastolic blood pressure (mm Hg)")
    SkinThickness: float = Field(..., ge=0, le=100, description="Triceps skin fold thickness (mm)")
    Insulin: float = Field(..., ge=0, le=900, description="2-Hour serum insulin (mu U/ml)")
    BMI: float = Field(..., ge=0, le=70, description="Body mass index (weight in kg/(height in m)^2)")
    DiabetesPedigreeFunction: float = Field(..., ge=0, le=3, description="Diabetes pedigree function")
    Age: int = Field(..., ge=1, le=120, description="Age in years")

    class Config:
        schema_extra = {
            "example": {
                "Pregnancies": 6,
                "Glucose": 148,
                "BloodPressure": 72,
                "SkinThickness": 35,
                "Insulin": 0,
                "BMI": 33.6,
                "DiabetesPedigreeFunction": 0.627,
                "Age": 50
            }
        }

# Define prediction response model
class PredictionResponse(BaseModel):
    prediction: str
    probability: float
    risk_level: str

# Root endpoint - Health check
@app.get("/", tags=["Health"])
def read_root() -> Dict[str, str]:
    """
    Health check endpoint to verify API is running
    """
    return {
        "message": "Diabetes Prediction API is running",
        "status": "healthy",
        "version": "1.0.0"
    }

# Health endpoint
@app.get("/health", tags=["Health"])
def health_check() -> Dict[str, str]:
    """
    Detailed health check including model status
    """
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_path": MODEL_PATH
    }

# Prediction endpoint
@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(diabetes: DiabetesInput) -> PredictionResponse:
    """
    Predict diabetes based on diagnostic measurements
    
    Returns:
    - prediction: 'diabetic' or 'non-diabetic'
    - probability: Confidence score (0-1)
    - risk_level: 'low', 'medium', or 'high'
    """
    try:
        # Define feature names as they were during training
        feature_names = [
            "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
        ]
        
        # Convert input to DataFrame with proper feature names
        data = pd.DataFrame([[
            diabetes.Pregnancies, 
            diabetes.Glucose, 
            diabetes.BloodPressure,
            diabetes.SkinThickness, 
            diabetes.Insulin, 
            diabetes.BMI,
            diabetes.DiabetesPedigreeFunction, 
            diabetes.Age
        ]], columns=feature_names)
        
        # Make prediction
        prediction = model.predict(data)[0]
        probability = model.predict_proba(data)[0]
        
        # Get probability for positive class (diabetic)
        diabetic_probability = float(probability[1])
        
        # Determine result and risk level
        result = "diabetic" if prediction == 1 else "non-diabetic"
        
        if diabetic_probability < 0.3:
            risk_level = "low"
        elif diabetic_probability < 0.7:
            risk_level = "medium"
        else:
            risk_level = "high"
        
        return PredictionResponse(
            prediction=result,
            probability=round(diabetic_probability, 4),
            risk_level=risk_level
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# Batch prediction endpoint
@app.post("/predict/batch", tags=["Prediction"])
def predict_batch(patients: list[DiabetesInput]) -> Dict:
    """
    Predict diabetes for multiple patients at once
    """
    try:
        results = []
        for patient in patients:
            pred_result = predict(patient)
            results.append(pred_result.dict())
        
        return {
            "predictions": results,
            "count": len(results)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")
