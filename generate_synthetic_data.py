# generate_synthetic_data.py
import pandas as pd
import numpy as np

def generate_data():
    np.random.seed(42)
    num_policyholders = 1000
    num_claims = 500
    
    # 1. Policyholders
    ph_ids = [f"PH_{i:04d}" for i in range(1, num_policyholders + 1)]
    provinces = ["Gauteng", "Western Cape", "KwaZulu-Natal", "Eastern Cape", "Free State"]
    policy_types = ["Bronze", "Silver", "Gold"]
    
    policyholders_df = pd.DataFrame({
        "policyholder_id": ph_ids,
        "age": np.random.randint(18, 76, size=num_policyholders),
        "income": np.random.randint(12000, 120001, size=num_policyholders),
        "province": np.random.choice(provinces, size=num_policyholders, p=[0.35, 0.25, 0.20, 0.12, 0.08]),
        "policy_type": np.random.choice(policy_types, size=num_policyholders, p=[0.50, 0.35, 0.15])
    })
    policyholders_df.to_csv("policyholders.csv", index=False)
    print("Created policyholders.csv")
    
    # 2. Vehicles
    v_ids = [f"V_{i:04d}" for i in range(1, num_policyholders + 1)]
    vehicles_df = pd.DataFrame({
        "vehicle_id": v_ids,
        "policyholder_id": ph_ids,
        "vehicle_value": np.random.randint(50000, 600001, size=num_policyholders),
        "vehicle_age": np.random.randint(0, 16, size=num_policyholders)
    })
    vehicles_df.to_csv("vehicles.csv", index=False)
    print("Created vehicles.csv")
    
    # 3. Claims Data
    claim_ids = [f"CL_{i:04d}" for i in range(1, num_claims + 1)]
    claim_ph_ids = np.random.choice(ph_ids, size=num_claims, replace=False)
    
    # Dates
    incident_dates = pd.to_datetime('2025-01-01') + pd.to_timedelta(np.random.randint(0, 180, size=num_claims), unit='D')
    settlement_dates = incident_dates + pd.to_timedelta(np.random.randint(5, 60, size=num_claims), unit='D')
    
    claims_df = pd.DataFrame({
        "claim_id": claim_ids,
        "policyholder_id": claim_ph_ids,
        "claim_amount": np.random.randint(1000, 250001, size=num_claims).astype(float),
        "incident_date": incident_dates.strftime('%Y-%m-%d'),
        "settlement_date": settlement_dates.strftime('%Y-%m-%d'),
        "payout_amount": np.random.randint(500, 200001, size=num_claims).astype(float),
        "claim_status": np.random.choice(["Settled", "Rejected", "Under Investigation"], size=num_claims, p=[0.75, 0.15, 0.10])
    })
    claims_df.to_csv("claims_data.csv", index=False)
    print("Created claims_data.csv")
    
    # 4. Fraud Labels
    # Let's ensure a small proportion of fraud (imbalance, e.g., ~4%) to test class imbalance diagnostic
    is_fraud = np.random.choice([0, 1], size=num_claims, p=[0.97, 0.03])
    fraud_df = pd.DataFrame({
        "claim_id": claim_ids,
        "is_fraud": is_fraud
    })
    fraud_df.to_csv("fraud_labels.csv", index=False)
    print(f"Created fraud_labels.csv with minority class ratio: {is_fraud.sum() / len(is_fraud):.2%}")
    
    # 5. Geographic Risks
    geo_df = pd.DataFrame({
        "province": provinces,
        "geo_risk_score": [0.25, 0.15, 0.20, 0.10, 0.08]
    })
    geo_df.to_csv("geographic_risks.csv", index=False)
    print("Created geographic_risks.csv")

if __name__ == "__main__":
    generate_data()
