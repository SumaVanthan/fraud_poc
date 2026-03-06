"""
Embedding module for fraud detection POC.
Converts transaction dictionaries into 384-dimensional vectors
using the all-MiniLM-L6-v2 sentence-transformers model.
"""

import sys
import os

# Add project root to path so cross-file imports work
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from sentence_transformers import SentenceTransformer

# Load model once at module level — produces 384-dim vectors
print("Loading embedding model (all-MiniLM-L6-v2)...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model loaded.")


def transaction_to_text(transaction):
    """
    Convert a transaction dict into a descriptive English sentence.
    The exact same template must be used for both storing and querying
    to ensure meaningful similarity comparisons.
    """
    text = (
        f"Transaction of {transaction['amount']} dollars at {transaction['merchant_category']} merchant. "
        f"Country: {transaction['location_country']}. Hour: {transaction['hour_of_day']}. "
        f"New device: {transaction['is_new_device']}. "
        f"Velocity: {transaction['transactions_last_hour']} transactions in last hour. "
        f"Amount ratio vs average: {transaction['amount_vs_avg_ratio']}. "
        f"International: {transaction['is_international']}. "
        f"Merchant risk: {transaction['merchant_risk_score']}."
    )
    return text


def embed_transaction(transaction):
    """
    Convert a single transaction dict into a 384-dimension float vector.
    First converts to text template, then encodes with the model.
    """
    text = transaction_to_text(transaction)
    # Encode returns a numpy array, convert to plain list of floats
    embedding = model.encode(text).tolist()
    return embedding


def embed_batch(transactions):
    """
    Convert a list of transaction dicts into a list of 384-dim vectors.
    Uses batch encoding for efficiency and prints progress.
    """
    print(f"Embedding {len(transactions)} transactions...")

    # Convert all transactions to text first
    texts = [transaction_to_text(t) for t in transactions]

    # Batch encode all at once for efficiency, show progress bar
    embeddings = model.encode(texts, show_progress_bar=True).tolist()

    print(f"Embedded {len(embeddings)} transactions.")
    return embeddings
