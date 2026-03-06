"""
FastAPI application for fraud detection POC.
Exposes transaction scoring as REST endpoints.
All endpoints return JSON and handle errors gracefully.
"""

import sys
import os

# Add project root to path so cross-file imports work
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import uuid
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List

from detection.fraud_detector import calculate_risk_score
from database.vector_store import get_collections

# ── FastAPI app with metadata ──

app = FastAPI(
    title="Fraud Detection POC",
    description="Vector similarity based fraud detection running locally",
    version="1.0.0"
)


# ── Pydantic request model — 9 fields, no transaction_id or label ──

class TransactionRequest(BaseModel):
    """Request model for a transaction to be scored for fraud risk."""
    amount: float
    merchant_category: str
    location_country: str
    hour_of_day: int
    is_new_device: bool
    transactions_last_hour: int
    amount_vs_avg_ratio: float
    is_international: bool
    merchant_risk_score: str


# ── Endpoints ──

@app.get("/")
def health_check():
    """Health check endpoint — confirms the API is running."""
    try:
        return {"status": "running", "message": "Fraud Detection POC is online"}
    except Exception as error:
        print(f"Error in health check: {error}")
        return JSONResponse(status_code=500, content={"error": str(error)})


@app.post("/check-transaction")
def check_transaction(request: TransactionRequest):
    """
    Score a single transaction for fraud risk.
    Accepts a transaction, runs it through the vector similarity engine,
    and returns a complete risk assessment.
    """
    try:
        # Convert Pydantic model to plain dict for processing
        transaction_dict = request.model_dump()

        # Generate a transaction ID for tracking
        transaction_dict["transaction_id"] = str(uuid.uuid4())

        # Run through the fraud detection engine
        result = calculate_risk_score(transaction_dict)

        return result
    except Exception as error:
        print(f"Error checking transaction: {error}")
        return JSONResponse(status_code=500, content={"error": str(error)})


@app.post("/batch-check")
def batch_check(requests: List[TransactionRequest]):
    """
    Score multiple transactions for fraud risk in one call.
    Returns a list of risk assessments, one per transaction.
    """
    try:
        results = []
        for request in requests:
            # Convert each Pydantic model to dict
            transaction_dict = request.model_dump()
            transaction_dict["transaction_id"] = str(uuid.uuid4())

            # Score each transaction
            result = calculate_risk_score(transaction_dict)
            results.append(result)

        return results
    except Exception as error:
        print(f"Error in batch check: {error}")
        return JSONResponse(status_code=500, content={"error": str(error)})


@app.get("/db-stats")
def db_stats():
    """
    Return the number of records in each ChromaDB collection.
    Useful for verifying the database was loaded correctly.
    """
    try:
        fraud_collection, legit_collection = get_collections()

        fraud_count = fraud_collection.count()
        legit_count = legit_collection.count()

        return {
            "fraud_records": fraud_count,
            "legit_records": legit_count,
            "total_records": fraud_count + legit_count,
            "status": "ready"
        }
    except Exception as error:
        print(f"Error getting DB stats: {error}")
        return JSONResponse(status_code=500, content={"error": str(error)})
