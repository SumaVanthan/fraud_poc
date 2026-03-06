"""
Generate synthetic transaction data for fraud detection POC.
Creates 500 legitimate and 100 fraud transactions saved to CSV.
"""

import uuid
import random
import pandas as pd
import os

# ── Category and country lists exactly as specified ──

LEGIT_CATEGORIES = [
    "grocery", "restaurant", "gas_station", "pharmacy", "retail",
    "streaming", "gym", "coffee_shop", "bookstore", "clothing"
]

FRAUD_CATEGORIES = [
    "electronics", "jewelry", "crypto", "wire_transfer",
    "pawn_shop", "money_order", "gift_cards"
]

LEGIT_COUNTRIES = ["US", "CA", "GB", "AU", "DE", "FR"]

FRAUD_COUNTRIES = ["NG", "RO", "UA", "CN", "Unknown", "RU"]


def generate_legitimate_transaction():
    """Generate a single legitimate transaction following the exact rules from spec."""
    return {
        "transaction_id": str(uuid.uuid4()),
        "amount": round(random.uniform(5.00, 500.00), 2),
        "merchant_category": random.choice(LEGIT_CATEGORIES),
        "location_country": random.choice(LEGIT_COUNTRIES),
        "hour_of_day": random.randint(8, 21),
        # 90% chance False, 10% chance True
        "is_new_device": random.random() < 0.10,
        "transactions_last_hour": random.randint(0, 2),
        "amount_vs_avg_ratio": round(random.uniform(0.5, 2.0), 2),
        # 85% chance False, 15% chance True
        "is_international": random.random() < 0.15,
        "merchant_risk_score": random.choice(["low", "medium"]),
        "label": "legitimate"
    }


def generate_fraud_transaction():
    """Generate a single fraud transaction following the exact rules from spec."""
    return {
        "transaction_id": str(uuid.uuid4()),
        "amount": round(random.uniform(1000.00, 9999.99), 2),
        "merchant_category": random.choice(FRAUD_CATEGORIES),
        "location_country": random.choice(FRAUD_COUNTRIES),
        # Only late night / early morning hours
        "hour_of_day": random.choice([0, 1, 2, 3, 4, 23]),
        "is_new_device": True,
        "transactions_last_hour": random.randint(5, 20),
        "amount_vs_avg_ratio": round(random.uniform(5.0, 20.0), 2),
        "is_international": True,
        "merchant_risk_score": random.choice(["high", "very_high"]),
        "label": "fraud"
    }


def generate_dataset():
    """Generate the full dataset of 500 legit + 100 fraud transactions and save to CSV."""
    print("Generating synthetic transactions...")

    # Build lists of transactions
    legitimate_transactions = [generate_legitimate_transaction() for _ in range(500)]
    fraud_transactions = [generate_fraud_transaction() for _ in range(100)]

    # Combine into one dataframe
    all_transactions = legitimate_transactions + fraud_transactions
    dataframe = pd.DataFrame(all_transactions)

    # Shuffle so fraud and legit are mixed together
    dataframe = dataframe.sample(frac=1, random_state=42).reset_index(drop=True)

    # Ensure the data directory exists
    output_dir = os.path.join(os.path.dirname(__file__))
    os.makedirs(output_dir, exist_ok=True)

    # Save to CSV
    output_path = os.path.join(output_dir, "transactions.csv")
    dataframe.to_csv(output_path, index=False)

    print(f"Done. 500 legitimate + 100 fraud saved to data/transactions.csv")


if __name__ == "__main__":
    generate_dataset()
