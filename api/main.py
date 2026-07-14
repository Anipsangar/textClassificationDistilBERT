from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import pickle
import torch
import os

app = FastAPI(title="Hierarchical Text Classification API")

MODEL_DIR = "./saved_model"

# Global variables for model
model = None
tokenizer = None
le = None

@app.on_event("startup")
def load_model():
    global model, tokenizer, le
    if not os.path.exists(MODEL_DIR):
        print(f"WARNING: Model directory {MODEL_DIR} not found. Ensure model is extracted here before calling predict.")
        return
        
    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
        
    model.eval()
    print("Model loaded successfully!")

class PredictRequest(BaseModel):
    text: str

@app.post("/predict")
def predict(req: PredictRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded. Ensure saved_model exists.")
        
    # Tokenize input
    inputs = tokenizer(req.text, return_tensors="pt", truncation=True, max_length=128)
    
    # FIX: DistilBERT does not accept token_type_ids. Remove it.
    if "token_type_ids" in inputs:
        del inputs["token_type_ids"]
    
    with torch.no_grad():
        outputs = model(**inputs)
        
    # Get probabilities
    probs = torch.nn.functional.softmax(outputs.logits[0], dim=-1)
    
    # Get top 5 predictions
    top5_probs, top5_indices = torch.topk(probs, 5)
    
    top5_probs = top5_probs.tolist()
    top5_indices = top5_indices.tolist()
    
    # Decode labels
    top5_classes = le.inverse_transform(top5_indices)
    
    # Format response
    results = []
    for cls, prob in zip(top5_classes, top5_probs):
        results.append({"category": str(cls), "probability": round(prob, 4)})
        
    return {
        "top_prediction": results[0]["category"],
        "top_5": results
    }
