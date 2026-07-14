# Extreme Multi-Label Text Classification (XMTC) with DistilBERT

This repository contains an end-to-end Machine Learning pipeline designed to classify highly sparse, granular text into a complex hierarchical taxonomy containing over **40,000 unique classes** (Amazon-40K structure).

## Project Overview

The primary challenge of this project was overcoming "Long Tail Sparsity." The vast majority of the 40,000 target classes contained only 1 to 3 text examples across the entire corpus. 

### Architecture & Optimization
1. **Classical ML Baseline**: Initial attempts utilizing a `TfidfVectorizer` paired with a `LogisticRegression` classifier failed to scale to the semantic complexity of the extreme taxonomy.
2. **Heavy Deep Learning & Quantization**: A standard BERT architecture was attempted but resulted in severe Out-Of-Memory (OOM) crashes. Even with 8-bit quantization, evaluating 1.2 billion floating-point logits in RAM simultaneously severed the runtime.
3. **Final Optimized Approach**: The foundational model was pivoted to `DistilBERT`. To solve hardware constraints, the bottom 4 layers of the Transformer were **frozen**, and a custom `preprocess_logits_for_metrics` interceptor was engineered to dynamically drop unnecessary logits from memory in real-time.

### Evaluation Metrics
Due to the extreme sparsity, a Top-1 Exact Match metric is mathematically unviable. The model was evaluated using a custom **Top-5 Accuracy** metric, which is the industry standard for XMTC. 
The final model achieved **26.78% Top-5 Accuracy** (over 10,000 times better than random chance), proving deep semantic understanding.

## Repository Structure
- `text_classification_colab.ipynb` - Initial classical NLP baseline experiments.
- `text_classification_bert_colab.ipynb` - Final successful Deep Learning pipeline (DistilBERT + Frozen Layers + Top-5 metric).
- `api/` - Production-ready FastAPI application and Dockerfile for Cloud Run deployment.

*(Note: The 260MB fine-tuned model weights are excluded from this repository due to GitHub file size constraints.)*

## How to Run the API Locally

1. Navigate to the `api` directory:
   ```bash
   cd api
   ```
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Extract your `saved_model` folder (containing the weights and label encoder) into the `api` directory.
4. Run the FastAPI server:
   ```bash
   uvicorn main:app --reload
   ```
5. Open your browser and navigate to `http://127.0.0.1:8000/docs` to test the API via Swagger UI.
