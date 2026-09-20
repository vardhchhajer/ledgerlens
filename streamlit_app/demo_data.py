import pandas as pd

def create_demo_dataset() -> pd.DataFrame:
    """
    Creates a small, deterministic SME financial ledger dataset suitable for demonstrating
    the audit dashboard anomaly detection features.
    
    Returns:
        pd.DataFrame: A pandas DataFrame containing mock transactions.
    """
    
    # Deterministic mock data representing an SME's financial ledger
    data = [
        # Normal Low-risk transactions
        {"transaction_id": "tx_01", "entry_date": "2024-01-02", "amount": 150.00, "counterparty_name": "Office Supplies Co", "risk_tier": "Low", "composite_score": 0.05, "contributing_detectors": [], "top_reason": "Transaction appears consistent with normal activity."},
        {"transaction_id": "tx_02", "entry_date": "2024-01-03", "amount": 2400.00, "counterparty_name": "Acme Corp", "risk_tier": "Low", "composite_score": 0.08, "contributing_detectors": [], "top_reason": "Transaction appears consistent with normal activity."},
        {"transaction_id": "tx_03", "entry_date": "2024-01-05", "amount": 75.50, "counterparty_name": "Coffee Shop", "risk_tier": "Low", "composite_score": 0.02, "contributing_detectors": [], "top_reason": "Transaction appears consistent with normal activity."},
        {"transaction_id": "tx_04", "entry_date": "2024-01-06", "amount": 300.00, "counterparty_name": "Software Subscriptions", "risk_tier": "Low", "composite_score": 0.06, "contributing_detectors": [], "top_reason": "Transaction appears consistent with normal activity."},
        {"transaction_id": "tx_05", "entry_date": "2024-01-08", "amount": 1250.00, "counterparty_name": "Consulting Inc", "risk_tier": "Low", "composite_score": 0.12, "contributing_detectors": [], "top_reason": "Transaction appears consistent with normal activity."},
        {"transaction_id": "tx_06", "entry_date": "2024-01-10", "amount": 45.00, "counterparty_name": "Delivery Service", "risk_tier": "Low", "composite_score": 0.04, "contributing_detectors": [], "top_reason": "Transaction appears consistent with normal activity."},
        {"transaction_id": "tx_07", "entry_date": "2024-01-11", "amount": 890.00, "counterparty_name": "Tech Hardware Ltd", "risk_tier": "Low", "composite_score": 0.09, "contributing_detectors": [], "top_reason": "Transaction appears consistent with normal activity."},
        {"transaction_id": "tx_08", "entry_date": "2024-01-12", "amount": 500.00, "counterparty_name": "Cleaning Service", "risk_tier": "Low", "composite_score": 0.05, "contributing_detectors": [], "top_reason": "Transaction appears consistent with normal activity."},
        
        # Obvious duplicate pair
        {"transaction_id": "tx_09", "entry_date": "2024-01-15", "amount": 4250.00, "counterparty_name": "Legal Services LLC", "risk_tier": "Low", "composite_score": 0.10, "contributing_detectors": [], "top_reason": "Transaction appears consistent with normal activity."},
        {"transaction_id": "tx_10", "entry_date": "2024-01-15", "amount": 4250.00, "counterparty_name": "Legal Services LLC", "risk_tier": "High", "composite_score": 0.85, "contributing_detectors": ["duplicate"], "top_reason": "Transaction matches another ledger entry with the same amount and counterparty."},
        
        # Near-duplicate pair
        {"transaction_id": "tx_11", "entry_date": "2024-01-18", "amount": 1550.00, "counterparty_name": "Marketing Agency", "risk_tier": "Low", "composite_score": 0.11, "contributing_detectors": [], "top_reason": "Transaction appears consistent with normal activity."},
        {"transaction_id": "tx_12", "entry_date": "2024-01-19", "amount": 1550.00, "counterparty_name": "Marketing A.", "risk_tier": "Medium", "composite_score": 0.65, "contributing_detectors": ["duplicate"], "top_reason": "Transaction has similar details to a recent ledger entry."},
        
        # Unusually large transaction (Isolation Forest anomaly)
        {"transaction_id": "tx_13", "entry_date": "2024-01-20", "amount": 85000.00, "counterparty_name": "Unknown Vendor", "risk_tier": "High", "composite_score": 0.92, "contributing_detectors": ["isolation_forest"], "top_reason": "Transaction is unusually large compared with surrounding activity."},
        
        # Transaction with multiple detector signals
        {"transaction_id": "tx_14", "entry_date": "2024-01-22", "amount": 9999.99, "counterparty_name": "Strange Consultants", "risk_tier": "High", "composite_score": 0.95, "contributing_detectors": ["benford", "isolation_forest"], "top_reason": "Multiple anomaly signals require additional review."},
        
        # More normal transactions to round out the dataset
        {"transaction_id": "tx_15", "entry_date": "2024-01-24", "amount": 120.00, "counterparty_name": "Internet Provider", "risk_tier": "Low", "composite_score": 0.03, "contributing_detectors": [], "top_reason": "Transaction appears consistent with normal activity."},
        {"transaction_id": "tx_16", "entry_date": "2024-01-25", "amount": 450.00, "counterparty_name": "Utility Co", "risk_tier": "Low", "composite_score": 0.07, "contributing_detectors": [], "top_reason": "Transaction appears consistent with normal activity."},
        {"transaction_id": "tx_17", "entry_date": "2024-01-26", "amount": 2100.00, "counterparty_name": "Rent Payment", "risk_tier": "Low", "composite_score": 0.08, "contributing_detectors": [], "top_reason": "Transaction appears consistent with normal activity."},
        {"transaction_id": "tx_18", "entry_date": "2024-01-28", "amount": 85.00, "counterparty_name": "Stationery Supplies", "risk_tier": "Low", "composite_score": 0.02, "contributing_detectors": [], "top_reason": "Transaction appears consistent with normal activity."}
    ]
    
    df = pd.DataFrame(data)
    
    # Ensure date is parsed correctly (optional but good practice)
    # df['entry_date'] = pd.to_datetime(df['entry_date']) 
    
    return df

# Simple verification script block
if __name__ == "__main__":
    df1 = create_demo_dataset()
    df2 = create_demo_dataset()
    
    print("--- Demo Dataset Verification ---")
    print(f"Columns exist: {list(df1.columns)}")
    print(f"Row count: {len(df1)}")
    print(f"Risk tiers present: {df1['risk_tier'].unique().tolist()}")
    print(f"Composite scores within [0, 1]: {df1['composite_score'].between(0, 1).all()}")
    print(f"Transaction IDs unique: {df1['transaction_id'].is_unique}")
    print(f"Calling twice produces identical data: {df1.equals(df2)}")
    print("\nDataset Sample:")
    print(df1.head())
    print("\nAnomalies Sample:")
    print(df1[df1['risk_tier'] != 'Low'])
