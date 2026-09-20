# pyrefly: ignore [missing-import]
import streamlit as st
import pandas as pd
from demo_data import create_demo_dataset

def render_summary_cards(stats: dict) -> None:
    """
    Renders five summary metric cards for the audit dashboard.
    
    Args:
        stats (dict): Dictionary containing summary metrics:
                      - total_transactions
                      - flagged_transactions
                      - high_risk
                      - medium_risk
                      - low_risk
    """
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            label="Total Transactions",
            value=f"{stats.get('total_transactions', 0):,}"
        )
        
    with col2:
        st.metric(
            label="Transactions Requiring Review",
            value=f"{stats.get('flagged_transactions', 0):,}"
        )
        
    with col3:
        st.metric(
            label="High Risk",
            value=f"{stats.get('high_risk', 0):,}"
        )
        
    with col4:
        st.metric(
            label="Medium Risk",
            value=f"{stats.get('medium_risk', 0):,}"
        )
        
    with col5:
        st.metric(
            label="Low Risk",
            value=f"{stats.get('low_risk', 0):,}"
        )

def render_risk_tier_filter() -> str:
    """
    Renders a risk-tier filter selectbox for the auditor.
    
    Returns:
        str: Selected risk tier ("All", "High", "Medium", or "Low").
    """
    options = ["All", "High", "Medium", "Low"]
    selected_tier = st.selectbox(
        label="Filter by Risk Tier",
        options=options,
        index=0,
    )
    return selected_tier

def render_worklist_table(ranked_df: pd.DataFrame) -> None:
    """
    Renders the audit worklist table showing transactions and anomaly detection signals.
    
    Args:
        ranked_df (pd.DataFrame): DataFrame containing audit transactions.
    """
    detector_map = {
        "duplicate": "Duplicate",
        "benford": "Benford",
        "isolation_forest": "Isolation Forest",
    }

    display_df = pd.DataFrame({
        "Risk Tier": ranked_df["risk_tier"],
        "Transaction ID": ranked_df["transaction_id"],
        "Date": pd.to_datetime(ranked_df["entry_date"]).dt.strftime("%Y-%m-%d"),
        "Amount": ranked_df["amount"].apply(lambda x: f"${x:,.2f}"),
        "Counterparty": ranked_df["counterparty_name"],
        "Detector Signals": ranked_df["contributing_detectors"].apply(
            lambda detectors: ", ".join([detector_map.get(d, d.replace("_", " ").title()) for d in detectors]) if detectors else "None"
        ),
        "Top Reason": ranked_df["top_reason"],
    })

    st.subheader("Audit Worklist")
    st.dataframe(display_df, use_container_width=True, hide_index=True)

def render_risk_distribution(ranked_df: pd.DataFrame) -> None:
    """
    Renders a bar chart showing the count of transactions across risk tiers.
    
    Args:
        ranked_df (pd.DataFrame): DataFrame containing 'risk_tier' column.
    """
    st.subheader("Risk Tier Distribution")
    
    tier_order = ["High", "Medium", "Low"]
    present_tiers = [tier for tier in tier_order if tier in ranked_df["risk_tier"].values]
    
    if not present_tiers:
        st.write("No transactions to display.")
        return

    counts = ranked_df["risk_tier"].value_counts()
    chart_data = pd.DataFrame({
        "Transaction Count": [counts.get(tier, 0) for tier in present_tiers]
    }, index=present_tiers)
    
    st.bar_chart(chart_data)

def render_detector_summary(results: pd.DataFrame) -> None:
    """
    Renders a summary of how many transactions have been flagged by each detector.
    
    Args:
        results (pd.DataFrame): DataFrame containing 'contributing_detectors' column.
    """
    st.subheader("Detector Signal Summary")

    detector_config = [
        ("duplicate", "Duplicate Signal"),
        ("benford", "Benford Deviation"),
        ("isolation_forest", "Unusual Pattern (ML)"),
    ]

    counts = {key: 0 for key, _ in detector_config}

    for detectors in results.get("contributing_detectors", []):
        if isinstance(detectors, list):
            for d in detectors:
                if d in counts:
                    counts[d] += 1
        elif isinstance(detectors, str) and detectors in counts:
            counts[detectors] += 1

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Duplicate Signal", value=f"{counts['duplicate']:,}")
    with col2:
        st.metric(label="Benford Deviation", value=f"{counts['benford']:,}")
    with col3:
        st.metric(label="Unusual Pattern (ML)", value=f"{counts['isolation_forest']:,}")

def render_amount_anomaly_chart(results: pd.DataFrame) -> None:
    """
    Renders a scatter plot overview of transaction amounts colored by risk tier.
    
    Args:
        results (pd.DataFrame): DataFrame containing 'transaction_id', 'amount', and 'risk_tier'.
    """
    st.subheader("Transaction Amount Overview")

    if results is None or results.empty:
        st.write("No transactions available for this view.")
        return

    st.scatter_chart(
        data=results,
        x="transaction_id",
        y="amount",
        color="risk_tier",
        x_label="Transaction",
        y_label="Amount",
    )

def render_benford_chart(distribution_data) -> None:
    """
    Renders a comparison chart of observed vs expected Benford's Law distribution.
    
    Args:
        distribution_data: Dictionary or DataFrame containing digits 1-9, observed, and expected frequencies.
    """
    st.subheader("Benford's Law Analysis")
    st.caption("Comparison of observed first-digit frequencies with the expected Benford distribution.")

    if distribution_data is None:
        st.write("No Benford analysis data available.")
        return

    if isinstance(distribution_data, pd.DataFrame):
        if distribution_data.empty:
            st.write("No Benford analysis data available.")
            return
        chart_df = distribution_data
    elif isinstance(distribution_data, dict):
        if not distribution_data:
            st.write("No Benford analysis data available.")
            return
        digits = distribution_data.get("digits", list(range(1, 10)))
        expected = distribution_data.get("expected", [])
        observed = distribution_data.get("observed", [])

        if not expected or not observed:
            st.write("No Benford analysis data available.")
            return

        chart_df = pd.DataFrame({
            "Expected Frequency": expected,
            "Observed Frequency": observed,
        }, index=[str(d) for d in digits])
    else:
        st.write("No Benford analysis data available.")
        return

    st.bar_chart(chart_df, x_label="First Digit", y_label="Frequency")

def render_upload_page() -> None:
    """
    Renders the frontend file upload interface for SME financial ledgers.
    """
    st.header("Upload SME Ledger")
    st.write("Upload your transaction ledger to identify transactions that may require audit review.")
    st.caption("Accepted format: CSV")

    uploaded_file = st.file_uploader("Upload CSV ledger", type=["csv"], key="ledger_csv_uploader")

    if uploaded_file is not None:
        st.write(f"**Uploaded File:** {uploaded_file.name}")
        try:
            preview_df = pd.read_csv(uploaded_file)
            st.info(f"File loaded: {len(preview_df):,} rows recorded.")
        except Exception:
            st.warning("Unable to parse CSV file. Please verify the file format.")

    analyze_clicked = st.button("Analyze Ledger", key="analyze_ledger_btn")
    if analyze_clicked:
        if uploaded_file is not None:
            st.success("Demo mode: ledger uploaded successfully. Backend analysis will be connected later.")
        else:
            st.info("Please upload a CSV file before running analysis.")

def validate_dashboard_data(results) -> bool:
    """
    Validates that the results DataFrame contains all required columns for dashboard rendering.
    
    Args:
        results: Object to validate, expected to be a pandas DataFrame.
        
    Returns:
        bool: True if results is a DataFrame and contains all required columns, False otherwise.
    """
    if not isinstance(results, pd.DataFrame):
        return False

    required_columns = [
        "transaction_id",
        "entry_date",
        "amount",
        "counterparty_name",
        "risk_tier",
        "composite_score",
        "contributing_detectors",
        "top_reason",
    ]

    return all(col in results.columns for col in required_columns)

def handle_empty_results() -> None:
    """
    Renders a professional empty-state message when no audit results are available.
    """
    st.info("No transactions available for review.")
    st.caption("There are currently no audit results to display. Upload a ledger or adjust your filters to continue.")
    return None

def render_detector_badges(detectors) -> None:
    """
    Renders visual badge labels for contributing anomaly detectors.
    
    Args:
        detectors (list): List of detector identifier strings.
    """
    label_map = {
        "duplicate": "Duplicate Signal",
        "benford": "Benford Deviation",
        "isolation_forest": "Unusual Pattern (ML)",
    }
    
    if not detectors:
        st.write("No detector signals recorded.")
        return

    if isinstance(detectors, str):
        detectors = [detectors]

    badge_elements = []
    for d in detectors:
        label = label_map.get(d, str(d).replace("_", " ").title())
        badge_elements.append(
            f'<span style="background-color: rgba(128, 128, 128, 0.15); padding: 4px 10px; border-radius: 8px; font-size: 0.85rem; font-weight: 500; border: 1px solid rgba(128, 128, 128, 0.3); margin-right: 6px; display: inline-block;">&#91; {label} &#93;</span>'
        )

    st.markdown("".join(badge_elements), unsafe_allow_html=True)


def render_explanation_panel(explanation) -> None:
    """
    Renders an auditor-friendly explanation panel for the selected transaction.
    
    Args:
        explanation: Plain-English explanation string.
    """
    st.write("**Why this transaction requires review:**")
    if explanation and str(explanation).strip():
        st.info(str(explanation).strip())
    else:
        st.info("No additional explanation is available for this transaction.")

def render_transaction_detail(transaction, explanations=None) -> None:
    """
    Renders detailed audit information for a single transaction.
    
    Args:
        transaction: A dict or pandas Series containing transaction details.
        explanations: Optional additional explanation text.
    """
    st.subheader("Transaction Detail")

    amount_val = transaction.get("amount", 0) if hasattr(transaction, "get") else transaction["amount"]
    formatted_amount = f"${amount_val:,.2f}" if isinstance(amount_val, (int, float)) else str(amount_val)

    score_val = transaction.get("composite_score", 0) if hasattr(transaction, "get") else transaction["composite_score"]
    formatted_score = f"{score_val:.2f}" if isinstance(score_val, (int, float)) else str(score_val)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.write("**Transaction ID:**", str(transaction.get("transaction_id", "") if hasattr(transaction, "get") else transaction["transaction_id"]))
        st.write("**Entry Date:**", str(transaction.get("entry_date", "") if hasattr(transaction, "get") else transaction["entry_date"]))
    with col2:
        st.write("**Amount:**", formatted_amount)
        st.write("**Counterparty Name:**", str(transaction.get("counterparty_name", "") if hasattr(transaction, "get") else transaction["counterparty_name"]))
    with col3:
        st.write("**Risk Tier:**", str(transaction.get("risk_tier", "") if hasattr(transaction, "get") else transaction["risk_tier"]))
        st.write("**Composite Score:**", formatted_score)

    st.write("**Detector Findings:**")
    detectors = transaction.get("contributing_detectors", []) if hasattr(transaction, "get") else transaction["contributing_detectors"]
    render_detector_badges(detectors)

    top_reason = transaction.get("top_reason", "") if hasattr(transaction, "get") else transaction["top_reason"]
    render_explanation_panel(top_reason)

    if explanations:
        st.write("**Supporting Explanation:**", str(explanations))


st.set_page_config(
    page_title="Financial Audit Anomaly Detection",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Financial Audit Anomaly Detection Platform")
st.caption("Audit Ledger Overview & Risk Distribution")

# Upload SME Ledger section
render_upload_page()
st.divider()

# 1. Create the dataframe
df = create_demo_dataset()

# Validate results before rendering dashboard
if not validate_dashboard_data(df):
    st.error("Audit results are missing required information and cannot be displayed.")
elif df.empty:
    handle_empty_results()
else:
    # 2. Calculate the five summary values directly in top-level app code
    total_transactions = len(df)
    high_risk = int((df["risk_tier"] == "High").sum())
    medium_risk = int((df["risk_tier"] == "Medium").sum())
    low_risk = int((df["risk_tier"] == "Low").sum())
    flagged_transactions = high_risk + medium_risk

    # 3. Create a stats dictionary
    stats = {
        "total_transactions": total_transactions,
        "flagged_transactions": flagged_transactions,
        "high_risk": high_risk,
        "medium_risk": medium_risk,
        "low_risk": low_risk,
    }

    # 4. Display the summary cards
    render_summary_cards(stats)

    # 5. Risk tier filter
    selected_tier = render_risk_tier_filter()

    # 6. Apply filter to worklist
    if selected_tier == "All":
        filtered_df = df
    else:
        filtered_df = df[df["risk_tier"] == selected_tier]

    if filtered_df.empty:
        handle_empty_results()
    else:
        # 7. Risk distribution chart
        render_risk_distribution(filtered_df)

        # 8. Detector signal summary
        render_detector_summary(filtered_df)

        # 9. Amount anomaly chart
        render_amount_anomaly_chart(filtered_df)

        # 10. Benford's Law analysis chart (demonstration mock distribution)
        demo_benford_data = {
            "digits": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "expected": [0.301, 0.176, 0.125, 0.097, 0.079, 0.067, 0.058, 0.051, 0.046],
            "observed": [0.280, 0.180, 0.110, 0.100, 0.070, 0.060, 0.060, 0.050, 0.090],
        }
        render_benford_chart(demo_benford_data)

        # 11. Audit worklist table
        render_worklist_table(filtered_df)

        # 12. Select and display transaction details from current filtered worklist
        selected_tx_id = st.selectbox(
            "Select a transaction",
            options=filtered_df["transaction_id"].tolist(),
        )
        selected_transaction = filtered_df[filtered_df["transaction_id"] == selected_tx_id].iloc[0]
        render_transaction_detail(selected_transaction, None)







