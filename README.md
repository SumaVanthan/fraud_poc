# Fraud Detection POC

## Project Overview

A proof-of-concept fraud detection system that uses vector similarity search to identify potentially fraudulent financial transactions. It embeds transactions into 384-dimensional vectors using a local AI model and compares them against known fraud and legitimate patterns stored in ChromaDB.

## Prerequisites

| Requirement | Detail |
|-------------|--------|
| Python | 3.11 exactly |
| OS | Windows 10 or 11 |
| RAM | 4 GB minimum (model loading) |
| Disk space | ~1 GB (model + dependencies) |
| Internet | Required only for initial `pip install` |

## Installation Steps

1. Open a terminal and navigate to the `fraud_poc` folder:
   ```
   cd fraud_poc
   ```

2. Create a virtual environment:
   ```
   python -m venv venv
   ```

3. Activate the virtual environment:
   ```
   venv\Scripts\activate
   ```

4. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Run Order

### First Time Setup

Run these commands in order from the `fraud_poc` directory:

1. **Generate synthetic data** — creates 600 transactions in `data/transactions.csv`:
   ```
   python data/generate_data.py
   ```

2. **Load data into vector database** — embeds and stores all transactions in ChromaDB:
   ```
   python database/vector_store.py
   ```

3. **Test the detector** (optional) — runs two hardcoded test transactions:
   ```
   python detection/fraud_detector.py
   ```

4. **Start the API server**:
   ```
   uvicorn api.main:app --reload --port 8000
   ```

### Every Time After First Setup

Only the API server needs to be started — ChromaDB persists data to disk:

```
uvicorn api.main:app --reload --port 8000
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Health check |
| POST | `/check-transaction` | Score a single transaction |
| POST | `/batch-check` | Score multiple transactions |
| GET | `/db-stats` | Show database record counts |

Interactive API documentation is available at: **http://localhost:8000/docs**

## Example Fraud Transaction

Paste this JSON into the `/check-transaction` endpoint in Swagger UI:

```json
{
    "amount": 4500.00,
    "merchant_category": "electronics",
    "location_country": "NG",
    "hour_of_day": 3,
    "is_new_device": true,
    "transactions_last_hour": 9,
    "amount_vs_avg_ratio": 14.0,
    "is_international": true,
    "merchant_risk_score": "very_high"
}
```

Expected result: **HIGH** or **CRITICAL** risk level.

## Example Legitimate Transaction

Paste this JSON into the `/check-transaction` endpoint:

```json
{
    "amount": 35.00,
    "merchant_category": "grocery",
    "location_country": "US",
    "hour_of_day": 14,
    "is_new_device": false,
    "transactions_last_hour": 0,
    "amount_vs_avg_ratio": 0.8,
    "is_international": false,
    "merchant_risk_score": "low"
}
```

Expected result: **LOW** risk level.

## How It Works

Every transaction is converted into a descriptive English sentence capturing its key features — amount, merchant type, location, time of day, device status, velocity, and risk indicators. This sentence is then passed through a local AI model (all-MiniLM-L6-v2) that converts it into a 384-dimensional numerical vector, effectively encoding the "meaning" and risk patterns of the transaction into a format that can be mathematically compared.

When a new transaction comes in for scoring, it goes through the same text-to-vector conversion. The system then searches ChromaDB for the most similar transactions in both the fraud collection and the legitimate collection using cosine similarity. This tells us how closely the new transaction resembles known fraud patterns versus known legitimate patterns.

The final risk score is calculated using a weighted formula: 60% weight on similarity to fraud patterns and 40% weight on dissimilarity to legitimate patterns. This produces a score from 0 to 100, which is then mapped to a risk level (LOW, MEDIUM, HIGH, CRITICAL) with a corresponding recommended action. The response includes the top 3 most similar fraud cases and a plain English explanation.

## Troubleshooting

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError: No module named 'chromadb'` | Make sure your virtual environment is activated and run `pip install -r requirements.txt` |
| `FileNotFoundError: transactions.csv` | Run `python data/generate_data.py` first to generate the data |
| `chromadb.errors.NoDatapointsException` | Run `python database/vector_store.py` to load data into the database |
| `OSError: Can't load tokenizer for 'all-MiniLM-L6-v2'` | First run requires internet to download the model (~80 MB). Run once with internet, then it works offline |
| `Address already in use` (port 8000) | Another process is using port 8000. Kill it or use a different port: `uvicorn api.main:app --reload --port 8001` |
