from fastapi import FastAPI, HTTPException, Body
from pydantic import BaseModel
from typing import Dict
import pandas as pd
import numpy as np
import joblib
import shap
import logging
import os
import requests  

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(
    title="DNA Mutation Risk Explainer API",
    description="Predicts if variant classifications are conflicting (higher uncertainty/risk) vs consistent.",
    version="1.0.0"
)

try:
    MODEL = joblib.load('models/xgb_model.pkl')
    EXPLAINER = joblib.load('models/shap_explainer.pkl')
    FEATURE_COLUMNS = joblib.load('models/feature_columns.pkl')
    
    logger.info("XGBoost model, SHAP explainer and feature columns loaded successfully!")
except Exception as e:
    logger.error(f"Failed to load ML models: {e}")
    raise RuntimeError("Model loading failed. Check 'models/' folder.")


LLM_PROVIDER = "groq"
API_KEY = "gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"   # ← your Groq API key
MODEL_NAME = "llama-3.1-70b-versatile"   # or "mixtral-8x7b-32768", etc.
API_URL = "https://api.groq.com/openai/v1/chat/completions"

# Option B: OpenAI (if you prefer GPT models)
# LLM_PROVIDER = "openai"
# API_KEY = "sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
# MODEL_NAME = "gpt-4o-mini"
# API_URL = "https://api.openai.com/v1/chat/completions"

# Option C: Together AI (many open models)
# LLM_PROVIDER = "together"
# API_KEY = "tgp_v1_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
# MODEL_NAME = "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"
# API_URL = "https://api.together.xyz/v1/chat/completions"

class MutationInput(BaseModel):
    GeneSymbol: str
    Chromosome: str
    Start: int
    ReferenceAllele: str
    AlternateAllele: str
    VariationType: str

def preprocess_mutation(data: Dict) -> pd.DataFrame:
    df = pd.DataFrame([data])
    
    df['RefLen'] = df['ReferenceAllele'].apply(len)
    df['AltLen'] = df['AlternateAllele'].apply(len)
    df['IsInsertion'] = (df['AltLen'] > df['RefLen']).astype(int)
    df['IsDeletion'] = (df['AltLen'] < df['RefLen']).astype(int)
    
    df_encoded = pd.get_dummies(df, columns=['GeneSymbol', 'Chromosome', 'VariationType'])
    
    missing_cols = set(FEATURE_COLUMNS) - set(df_encoded.columns)
    for col in missing_cols:
        df_encoded[col] = 0
    
    df_encoded = df_encoded[FEATURE_COLUMNS]
    
    return df_encoded.astype(np.float32)

def get_shap_summary(shap_values, feature_df: pd.DataFrame) -> str:
    try:
        abs_shap = np.abs(shap_values[0])
        top_indices = np.argsort(abs_shap)[-5:][::-1]
        top_features = [(feature_df.columns[i], abs_shap[i]) for i in top_indices]
        summary = "; ".join([f"{feat}: {val:.3f}" for feat, val in top_features])
        return summary if summary else "No significant features"
    except Exception as e:
        logger.error(f"SHAP summary error: {e}")
        return "SHAP explanation unavailable"

def call_llm_api(prompt: str, max_tokens: int = 280, temperature: float = 0.7) -> str:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.9
    }
    
    try:
        response = requests.post(API_URL, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        logger.error(f"LLM API call failed: {e}")
        return "Explanation could not be generated due to API error."

def generate_explanation(prediction: str, shap_summary: str, audience: str = 'patient') -> str:
    if audience == 'patient':
        prompt = (
            f"You are a kind and empathetic genetic counselor. "
            f"Explain this DNA variant result in very simple, reassuring words for a patient. "
            f"Use everyday analogies like 'a small typo in a recipe' or 'a missing puzzle piece'. "
            f"Prediction: {prediction}. "
            f"Main contributing factors: {shap_summary}. "
            f"Keep it warm, clear, under 4 sentences, and avoid medical jargon."
        )
    else:
        prompt = (
            f"You are an expert clinical geneticist. "
            f"Provide a concise, professional summary of this variant prediction for a clinician. "
            f"Prediction: {prediction}. "
            f"Top SHAP feature contributions: {shap_summary}. "
            f"Keep it factual and under 120 words."
        )
    
    return call_llm_api(prompt)

@app.post("/predict", response_model=Dict)
async def predict_mutation(input_data: MutationInput = Body(...)):
    try:
        mutation_dict = input_data.dict()
        df_encoded = preprocess_mutation(mutation_dict)
        
        pred_proba = MODEL.predict_proba(df_encoded)[0]
        pred_class = "Conflicting classifications (higher uncertainty / potential risk)" if pred_proba[1] > 0.5 else "Consistent classifications"
        confidence = max(pred_proba) * 100
        
        shap_values = EXPLAINER.shap_values(df_encoded)
        shap_summary = get_shap_summary(shap_values, df_encoded)
        
        clinician_exp = generate_explanation(pred_class, shap_summary, 'clinician')
        patient_exp = generate_explanation(pred_class, shap_summary, 'patient')
        
        return {
            "prediction": pred_class,
            "confidence_percent": round(confidence, 1),
            "technical_explanation": clinician_exp,
            "patient_explanation": patient_exp,
            "top_contributing_factors": shap_summary
        }
        
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during prediction.")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model": "binary-conflicting-classifications", "explanation_engine": LLM_PROVIDER}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=4)