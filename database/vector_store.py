"""
Vector store module for fraud detection POC.
Manages all interactions with ChromaDB — storing embedded transactions
and searching for similar ones across fraud and legitimate collections.
"""

import sys
import os

# Add project root to path so cross-file imports work
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import chromadb
from embeddings.embedder import embed_transaction, embed_batch

# ChromaDB persistent client — data survives restarts
chroma_client = chromadb.PersistentClient(path=os.path.join(
    os.path.dirname(__file__), "..", "chroma_db"
))


def get_collections():
    """
    Get or create the two ChromaDB collections.
    Returns a tuple of (fraud_collection, legit_collection).
    Both use cosine similarity metric.
    """
    fraud_collection = chroma_client.get_or_create_collection(
        name="fraud_transactions",
        metadata={"hnsw:space": "cosine"}
    )
    legit_collection = chroma_client.get_or_create_collection(
        name="legit_transactions",
        metadata={"hnsw:space": "cosine"}
    )
    return fraud_collection, legit_collection


def load_transactions_to_db():
    """
    Read transactions from CSV, embed them, and store in ChromaDB.
    Splits data into fraud and legitimate, stores each in its own collection.
    """
    print("Loading transactions into ChromaDB...")

    # Read the generated CSV
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "transactions.csv")
    dataframe = pd.read_csv(csv_path)

    # Split into fraud and legitimate
    fraud_df = dataframe[dataframe["label"] == "fraud"].reset_index(drop=True)
    legit_df = dataframe[dataframe["label"] == "legitimate"].reset_index(drop=True)

    # Convert dataframes to list of dicts for embedding
    fraud_records = fraud_df.to_dict("records")
    legit_records = legit_df.to_dict("records")

    # Embed each group
    fraud_embeddings = embed_batch(fraud_records)
    legit_embeddings = embed_batch(legit_records)

    # Get collections
    fraud_collection, legit_collection = get_collections()

    # Store fraud transactions
    fraud_collection.add(
        ids=[f"fraud_{i}" for i in range(len(fraud_records))],
        embeddings=fraud_embeddings,
        documents=[str(record) for record in fraud_records],
        metadatas=[{
            "amount": str(record["amount"]),
            "merchant_category": str(record["merchant_category"]),
            "location_country": str(record["location_country"]),
            "label": str(record["label"])
        } for record in fraud_records]
    )
    print(f"Fraud transactions embedded and stored: {len(fraud_records)}")

    # Store legitimate transactions
    legit_collection.add(
        ids=[f"legit_{i}" for i in range(len(legit_records))],
        embeddings=legit_embeddings,
        documents=[str(record) for record in legit_records],
        metadatas=[{
            "amount": str(record["amount"]),
            "merchant_category": str(record["merchant_category"]),
            "location_country": str(record["location_country"]),
            "label": str(record["label"])
        } for record in legit_records]
    )
    print(f"Legitimate transactions embedded and stored: {len(legit_records)}")

    print("Vector database ready.")


def search_similar(transaction, n_results=5):
    """
    Search both fraud and legit collections for transactions similar to the input.
    Returns a tuple of (fraud_results, legit_results).
    """
    # Embed the incoming transaction
    query_embedding = embed_transaction(transaction)

    # Get both collections
    fraud_collection, legit_collection = get_collections()

    # Query both collections with the same vector
    fraud_results = fraud_collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )
    legit_results = legit_collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )

    return fraud_results, legit_results


if __name__ == "__main__":
    load_transactions_to_db()
