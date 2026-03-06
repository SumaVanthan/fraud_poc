"""
Fraud detection engine for the POC.
Takes a new transaction, searches the vector database for similar patterns,
calculates a risk score, and returns a complete risk assessment.
"""

import sys
import os
import json

# Add project root to path so cross-file imports work
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from database.vector_store import search_similar


def calculate_risk_score(transaction):
    """
    Score a transaction for fraud risk using vector similarity.
    Searches both fraud and legit collections, computes a weighted risk score,
    and returns a structured assessment dict.
    """
    # Search for similar transactions in both collections
    fraud_results, legit_results = search_similar(transaction, n_results=5)

    # Extract distance lists from ChromaDB results
    fraud_distances = fraud_results["distances"][0]
    legit_distances = legit_results["distances"][0]

    # Calculate average similarities (1 - distance for cosine)
    avg_fraud_similarity = 1 - (sum(fraud_distances) / len(fraud_distances))
    avg_legit_similarity = 1 - (sum(legit_distances) / len(legit_distances))

    # Apply the weighted risk formula from spec
    raw_risk = (avg_fraud_similarity * 0.6) + ((1 - avg_legit_similarity) * 0.4)

    # Clamp to 0-100 range and round
    final_risk_score = round(max(0, min(100, raw_risk * 100)), 2)

    # Determine risk level and action based on thresholds
    risk_level, action = _get_risk_level(final_risk_score)

    # Calculate similarity percentages for reporting
    fraud_similarity_pct = round(avg_fraud_similarity * 100, 2)
    legit_similarity_pct = round(avg_legit_similarity * 100, 2)

    # Build top 3 similar fraud cases
    top_similar_fraud_cases = _build_top_fraud_cases(fraud_results)

    # Build plain English explanation
    explanation = (
        f"This transaction scored {final_risk_score}/100 risk. "
        f"It is {fraud_similarity_pct}% similar to known fraud patterns "
        f"and {legit_similarity_pct}% similar to legitimate patterns."
    )

    return {
        "risk_score": final_risk_score,
        "risk_level": risk_level,
        "action": action,
        "fraud_similarity_pct": fraud_similarity_pct,
        "legit_similarity_pct": legit_similarity_pct,
        "top_similar_fraud_cases": top_similar_fraud_cases,
        "explanation": explanation
    }


def _get_risk_level(score):
    """Map a risk score to its risk level and recommended action."""
    if score <= 29:
        return "LOW", "Approve transaction"
    elif score <= 59:
        return "MEDIUM", "Approve and monitor"
    elif score <= 79:
        return "HIGH", "Require additional authentication"
    else:
        return "CRITICAL", "Block transaction immediately"


def _build_top_fraud_cases(fraud_results):
    """Extract the top 3 most similar fraud cases from search results."""
    top_cases = []
    metadatas = fraud_results["metadatas"][0]
    distances = fraud_results["distances"][0]

    # Take up to 3 results
    for i in range(min(3, len(metadatas))):
        similarity_pct = round((1 - distances[i]) * 100, 2)
        top_cases.append({
            "rank": i + 1,
            "similarity_pct": similarity_pct,
            "merchant_category": metadatas[i]["merchant_category"],
            "location_country": metadatas[i]["location_country"],
            "amount": metadatas[i]["amount"]
        })

    return top_cases


# ── Standalone test with hardcoded transactions from spec ──

if __name__ == "__main__":
    # High risk transaction — should score HIGH or CRITICAL
    high_risk_transaction = {
        "amount": 4500.00,
        "merchant_category": "electronics",
        "location_country": "NG",
        "hour_of_day": 3,
        "is_new_device": True,
        "transactions_last_hour": 9,
        "amount_vs_avg_ratio": 14.0,
        "is_international": True,
        "merchant_risk_score": "very_high"
    }

    # Low risk transaction — should score LOW
    low_risk_transaction = {
        "amount": 35.00,
        "merchant_category": "grocery",
        "location_country": "US",
        "hour_of_day": 14,
        "is_new_device": False,
        "transactions_last_hour": 0,
        "amount_vs_avg_ratio": 0.8,
        "is_international": False,
        "merchant_risk_score": "low"
    }

    print("=" * 60)
    print("HIGH RISK TRANSACTION TEST")
    print("=" * 60)
    high_result = calculate_risk_score(high_risk_transaction)
    print(json.dumps(high_result, indent=2))

    print("\n" + "=" * 60)
    print("LOW RISK TRANSACTION TEST")
    print("=" * 60)
    low_result = calculate_risk_score(low_risk_transaction)
    print(json.dumps(low_result, indent=2))
