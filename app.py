import os
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn & Purchase Prediction",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# PROJECT PATHS
# app.py should be in the main project folder.
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "cleaned_retail_data.csv"
PURCHASE_MODEL_PATH = BASE_DIR / "models" / "purchase_prediction_model.pkl"
CHURN_MODEL_PATH = BASE_DIR / "models" / "churn_prediction_model.pkl"

FEATURES = [
    "TotalOrders",
    "TotalProducts",
    "TotalSpending",
    "AverageOrderValue",
    "AverageQuantity",
    "Recency",
    "Country",
]

# ---------------------------------------------------------
# CUSTOM STYLE - COLOURFUL STREAMLIT UI
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    /* Overall page */
    .stApp {
        background: linear-gradient(135deg, #f5f7ff 0%, #eef5ff 48%, #fdf2f8 100%);
        color: #172554;
    }

    [data-testid="stHeader"] {
        background: rgba(255, 255, 255, 0.72);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    /* Main heading */
    .main-title {
        font-size: clamp(1.8rem, 3vw, 2.65rem);
        font-weight: 850;
        letter-spacing: -1px;
        line-height: 1.2;
        color: #172554;
        margin: 0.25rem 0 0.45rem 0;
    }

    .sub-title {
        color: #64748b;
        font-size: 1.02rem;
        margin-bottom: 1.8rem;
    }

    h1, h2, h3 {
        color: #1e3a8a !important;
        font-weight: 750 !important;
    }

    h2, h3 {
        letter-spacing: -0.35px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #172554 0%, #312e81 55%, #4c1d95 100%);
    }

    section[data-testid="stSidebar"] * {
        color: #f8fafc;
    }

    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #dbeafe;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 11px;
        padding: 0.55rem 0.75rem;
        margin-bottom: 0.35rem;
        transition: all 0.2s ease;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255, 255, 255, 0.19);
        border-color: rgba(255, 255, 255, 0.35);
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #ffffff 0%, #eef2ff 100%);
        border: 1px solid #dbeafe;
        border-left: 5px solid #6366f1;
        padding: 1.1rem 1.15rem;
        border-radius: 16px;
        box-shadow: 0 7px 22px rgba(30, 64, 175, 0.08);
        min-height: 118px;
    }

    div[data-testid="stMetricLabel"] {
        color: #64748b;
        font-weight: 650;
    }

    div[data-testid="stMetricValue"] {
        color: #1e3a8a;
        font-weight: 850;
    }

    /* Containers, forms and tables */
    div[data-testid="stForm"] {
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid #dbeafe;
        border-radius: 18px;
        padding: 1.35rem;
        box-shadow: 0 8px 25px rgba(30, 64, 175, 0.07);
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #dbeafe;
        border-radius: 13px;
        overflow: hidden;
    }

    /* Inputs */
    .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] {
        border-radius: 10px;
    }

    /* Buttons */
    .stButton button, .stFormSubmitButton button {
        background: linear-gradient(90deg, #4f46e5, #7c3aed);
        color: white;
        border: 0;
        border-radius: 11px;
        padding: 0.55rem 1.35rem;
        font-weight: 700;
        box-shadow: 0 5px 14px rgba(79, 70, 229, 0.22);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    .stButton button:hover, .stFormSubmitButton button:hover {
        color: white;
        transform: translateY(-2px);
        box-shadow: 0 8px 18px rgba(79, 70, 229, 0.30);
        border: 0;
    }

    /* Alerts */
    div[data-testid="stAlert"] {
        border-radius: 13px;
    }

    hr {
        border-color: #dbeafe;
    }

    /* Captions */
    .stCaption, [data-testid="stCaptionContainer"] {
        color: #64748b;
    }

    /* -----------------------------------------------------
       ACCESSIBILITY: HIGH-CONTRAST TEXT THROUGHOUT THE APP
       ----------------------------------------------------- */

    /* Default text in the main content area */
    .stApp,
    .stApp p,
    .stApp span,
    .stApp label,
    .stApp li,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stMarkdownContainer"] li {
        color: #172554;
    }

    /* Captions and helper text: darker than the previous grey */
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stCaptionContainer"] *,
    .stApp .stCaption,
    .stApp small,
    .stApp .stHelp {
        color: #475569 !important;
        opacity: 1 !important;
    }

    /* Headings */
    .stApp h1, .stApp h2, .stApp h3,
    .stApp h4, .stApp h5, .stApp h6 {
        color: #172554 !important;
        opacity: 1 !important;
    }

    /* Metric labels and values */
    div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] *,
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"] *,
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: #172554 !important;
        opacity: 1 !important;
    }

    /* Form labels, input text, dropdown text and selected values */
    .stApp [data-testid="stWidgetLabel"],
    .stApp [data-testid="stWidgetLabel"] *,
    .stApp .stTextInput label,
    .stApp .stNumberInput label,
    .stApp .stSelectbox label,
    .stApp input,
    .stApp textarea,
    .stApp [data-baseweb="select"] *,
    .stApp [data-baseweb="input"] *,
    .stApp [data-baseweb="textarea"] * {
        color: #172554 !important;
        opacity: 1 !important;
    }

    .stApp input::placeholder,
    .stApp textarea::placeholder {
        color: #64748b !important;
        opacity: 1 !important;
    }

    /* Sidebar keeps a strong light-on-dark contrast */
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
    section[data-testid="stSidebar"] [data-testid="stRadio"] * {
        color: #ffffff !important;
        opacity: 1 !important;
    }

    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
        color: #e0e7ff !important;
    }

    /* Tabs and expander labels */
    .stApp [data-testid="stTabs"] button,
    .stApp [data-testid="stExpander"] summary,
    .stApp [data-testid="stExpander"] summary * {
        color: #1e3a8a !important;
        opacity: 1 !important;
    }

    /* Dataframe/table text */
    .stApp [data-testid="stDataFrame"],
    .stApp [data-testid="stDataFrame"] *,
    .stApp [data-testid="stTable"],
    .stApp [data-testid="stTable"] * {
        color: #172554 !important;
    }

    /* Info, warning, success and error messages */
    .stApp [data-testid="stAlert"] p,
    .stApp [data-testid="stAlert"] span,
    .stApp [data-testid="stAlert"] div {
        opacity: 1 !important;
    }

    /* Disabled controls remain readable */
    .stApp button:disabled,
    .stApp input:disabled {
        color: #475569 !important;
        opacity: 1 !important;
    }


    /* Contrast rule: dark text on light surfaces, light text on dark surfaces */
    .stApp, .stApp [data-testid="stMain"], .stApp [data-testid="stMain"] * {
        --app-text-dark: #172554;
        --app-text-muted: #334155;
    }

    /* Light main background and light cards always use dark text */
    .stApp [data-testid="stMain"] p,
    .stApp [data-testid="stMain"] li,
    .stApp [data-testid="stMain"] label,
    .stApp [data-testid="stMain"] [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stMain"] [data-testid="stMarkdownContainer"] *,
    .stApp [data-testid="stMain"] [data-testid="stWidgetLabel"],
    .stApp [data-testid="stMain"] [data-testid="stWidgetLabel"] *,
    .stApp [data-testid="stMain"] [data-testid="stCaptionContainer"],
    .stApp [data-testid="stMain"] [data-testid="stCaptionContainer"] * {
        color: #172554 !important;
        opacity: 1 !important;
    }

    /* Dark sidebar uses light text */
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
        color: #FFFFFF !important;
        opacity: 1 !important;
    }

    /* Graph labels rendered by Streamlit/Plotly should remain dark on white */
    .stApp [data-testid="stPlotlyChart"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 0.35rem;
    }

    /* White text inside number input fields */
    .stApp [data-testid="stNumberInput"] input {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        opacity: 1 !important;
    }

    /* White text inside selected country dropdown */
    .stApp [data-testid="stSelectbox"] [data-baseweb="select"] * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        opacity: 1 !important;
    }

    /* White number input controls */
    .stApp [data-testid="stNumberInput"] button,
    .stApp [data-testid="stNumberInput"] button svg {
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# Consistent colours and styling for all Plotly charts
CHART_COLOURS = ["#6366F1", "#06B6D4", "#F59E0B", "#EC4899", "#10B981", "#8B5CF6"]
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = CHART_COLOURS

def style_chart(fig):
    # Keep every chart label dark and readable against the light chart background.
    fig.update_layout(
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Arial, sans-serif", color="#172554", size=13),
        title=dict(font=dict(size=18, color="#0F172A")),
        legend=dict(
            title=dict(font=dict(color="#172554")),
            font=dict(color="#172554", size=12),
        ),
        margin=dict(l=18, r=18, t=65, b=25),
        hoverlabel=dict(
            bgcolor="#172554",
            bordercolor="#172554",
            font=dict(color="#FFFFFF", size=12),
        ),
    )
    fig.update_xaxes(
        title_font=dict(color="#172554", size=13),
        tickfont=dict(color="#172554", size=12),
        showgrid=True,
        gridcolor="#E2E8F0",
        zerolinecolor="#94A3B8",
        linecolor="#64748B",
    )
    fig.update_yaxes(
        title_font=dict(color="#172554", size=13),
        tickfont=dict(color="#172554", size=12),
        showgrid=True,
        gridcolor="#E2E8F0",
        zerolinecolor="#94A3B8",
        linecolor="#64748B",
    )
    fig.update_annotations(font=dict(color="#172554"))
    return fig

# ---------------------------------------------------------
# LOAD DATA AND MODELS
# ---------------------------------------------------------
@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    if "InvoiceDate" in df.columns:
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    return df

@st.cache_resource
def load_model(path):
    return joblib.load(path)

st.sidebar.title("🛍️ Retail Insights")
st.sidebar.caption("CUSTOMER INTELLIGENCE PLATFORM")
page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Customer Analysis",
        "Churn Prediction",
        "Purchase Prediction",
        "Model Performance",
        "Dataset Analysis",
    ],
)

if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.info(
        "Place cleaned_retail_data.csv inside the data folder: "
        "data/cleaned_retail_data.csv"
    )
    st.stop()

try:
    data = load_data(DATA_PATH)
except Exception as exc:
    st.error(f"Could not load the cleaned dataset: {exc}")
    st.stop()

required_columns = [
    "Invoice", "StockCode", "Quantity", "Price", "Customer ID", "Country"
]
missing_columns = [c for c in required_columns if c not in data.columns]
if missing_columns:
    st.error(f"Your CSV is missing these required columns: {missing_columns}")
    st.stop()

# Keep rows with customer IDs for customer-level analysis
customer_rows = data.dropna(subset=["Customer ID"]).copy()
customer_rows["Customer ID"] = customer_rows["Customer ID"].astype(str)

if "TotalAmount" not in customer_rows.columns:
    customer_rows["TotalAmount"] = customer_rows["Quantity"] * customer_rows["Price"]

# Actual full-dataset statistics
total_customers = customer_rows["Customer ID"].nunique()
total_orders = customer_rows["Invoice"].nunique()
total_revenue = customer_rows["TotalAmount"].sum()

# The earlier ML cohort had 5,249 customers and these target counts.
# These are cohort-level rates, not rates calculated over all 5,878 customers.
modeling_customers = 5249
churned_in_cohort = 3008
purchased_in_30_days = 1077
cohort_churn_rate = churned_in_cohort / modeling_customers * 100
cohort_purchase_rate = purchased_in_30_days / modeling_customers * 100

# ---------------------------------------------------------
# CUSTOMER-LEVEL SUMMARY FOR CHARTS
# ---------------------------------------------------------
customer_summary = customer_rows.groupby("Customer ID").agg(
    TotalOrders=("Invoice", "nunique"),
    TotalProducts=("StockCode", "count"),
    TotalSpending=("TotalAmount", "sum"),
    AverageQuantity=("Quantity", "mean"),
    FirstPurchase=("InvoiceDate", "min") if "InvoiceDate" in customer_rows.columns else ("Invoice", "first"),
    LastPurchase=("InvoiceDate", "max") if "InvoiceDate" in customer_rows.columns else ("Invoice", "last"),
    Country=("Country", "last"),
).reset_index()

if "InvoiceDate" in customer_rows.columns and customer_rows["InvoiceDate"].notna().any():
    reference_date = customer_rows["InvoiceDate"].max()
    customer_summary["Recency"] = (
        reference_date - customer_summary["LastPurchase"]
    ).dt.days.clip(lower=0)
else:
    customer_summary["Recency"] = 0

invoice_amounts = customer_rows.groupby(
    ["Customer ID", "Invoice"], as_index=False
)["TotalAmount"].sum()
average_order_values = invoice_amounts.groupby("Customer ID")["TotalAmount"].mean()
customer_summary["AverageOrderValue"] = (
    customer_summary["Customer ID"].map(average_order_values)
)

# ---------------------------------------------------------
# DASHBOARD HEADER
# ---------------------------------------------------------
st.markdown('<div class="main-title">Customer Churn and Purchase Prediction System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Understand customer behaviour, monitor business activity, '
    'and predict future customer actions using Machine Learning.</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# PAGE 1: DASHBOARD
# ---------------------------------------------------------
if page == "Dashboard":
    st.header("📊 Customer Analytics Dashboard")
    st.caption(
        "Customer and order totals use the complete cleaned dataset. "
        "Churn and purchase rates below use the 5,249-customer modelling cohort."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Churn Rate", f"{cohort_churn_rate:.1f}%")
    c3.metric("Total Purchases", f"{total_orders:,}")
    c4.metric("Purchase Rate", f"{cohort_purchase_rate:.1f}%")

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("Customer Purchase Distribution")
        purchase_chart = pd.DataFrame({
            "Customer Group": ["Purchased in 30 days", "No purchase in 30 days"],
            "Customers": [purchased_in_30_days, modeling_customers - purchased_in_30_days],
        })
        fig = px.pie(
            purchase_chart, names="Customer Group", values="Customers",
            hole=0.48, title="Purchase label distribution (ML cohort)"
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)

    with right:
        st.subheader("Customer Churn Distribution")
        churn_chart = pd.DataFrame({
            "Customer Group": ["Churned (90-day inactivity)", "Not churned"],
            "Customers": [churned_in_cohort, modeling_customers - churned_in_cohort],
        })
        fig = px.pie(
            churn_chart, names="Customer Group", values="Customers",
            hole=0.48, title="Churn label distribution (ML cohort)"
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)

    st.subheader("Monthly Order Trend")
    if "InvoiceDate" in customer_rows.columns:
        monthly = customer_rows.dropna(subset=["InvoiceDate"]).copy()
        monthly["Month"] = monthly["InvoiceDate"].dt.to_period("M").astype(str)
        monthly_orders = monthly.groupby("Month")["Invoice"].nunique().reset_index(name="Orders")
        fig = px.line(monthly_orders, x="Month", y="Orders", markers=True)
        st.plotly_chart(style_chart(fig), use_container_width=True)
    else:
        st.info("InvoiceDate is not available, so the monthly order trend cannot be displayed.")

# ---------------------------------------------------------
# PAGE 2: CUSTOMER ANALYSIS
# ---------------------------------------------------------
elif page == "Customer Analysis":
    st.header("👥 Customer Analysis")
    st.write("Explore customer purchase frequency, spending, and location.")

    a, b, c = st.columns(3)
    a.metric("Customers", f"{total_customers:,}")
    b.metric("Average Customer Spending", f"{customer_summary['TotalSpending'].mean():,.2f}")
    c.metric("Average Orders per Customer", f"{customer_summary['TotalOrders'].mean():.2f}")

    left, right = st.columns(2)
    with left:
        country_counts = customer_rows.groupby("Country")["Customer ID"].nunique().nlargest(10).reset_index(name="Customers")
        fig = px.bar(country_counts, x="Customers", y="Country", orientation="h",
                     title="Top 10 Countries by Customer Count")
        st.plotly_chart(style_chart(fig), use_container_width=True)
    with right:
        fig = px.histogram(customer_summary, x="TotalSpending", nbins=40,
                           title="Customer Spending Distribution")
        st.plotly_chart(style_chart(fig), use_container_width=True)

    st.subheader("Customer Summary")
    st.dataframe(
        customer_summary.sort_values("TotalSpending", ascending=False).head(100),
        use_container_width=True,
    )

# ---------------------------------------------------------
# SHARED PREDICTION FORM
# ---------------------------------------------------------
def prediction_form(task):
    model_path = PURCHASE_MODEL_PATH if task == "purchase" else CHURN_MODEL_PATH
    model_label = "Random Forest" if task == "purchase" else "Decision Tree"

    if not model_path.exists():
        st.error(f"Model file not found: {model_path}")
        st.info("Check that the .pkl file is inside the models folder.")
        return

    try:
        model = load_model(model_path)
    except Exception as exc:
        st.error(f"Could not load the saved model: {exc}")
        return

    st.caption(f"Prediction model: {model_label}")
    st.write("Enter the customer's historical shopping information.")

    countries = sorted(customer_rows["Country"].dropna().astype(str).unique().tolist())
    if not countries:
        countries = ["United Kingdom"]

    with st.form(f"{task}_prediction_form"):
        x1, x2 = st.columns(2)
        with x1:
            total_orders_input = st.number_input("Total Orders", min_value=1, value=5, step=1)
            total_products_input = st.number_input("Total Products / Transaction Lines", min_value=1, value=20, step=1)
            total_spending_input = st.number_input("Total Spending", min_value=0.0, value=500.0, step=10.0)
        with x2:
            average_order_input = st.number_input("Average Order Value", min_value=0.0, value=100.0, step=5.0)
            average_quantity_input = st.number_input("Average Quantity", min_value=0.01, value=5.0, step=0.5)
            recency_input = st.number_input("Recency (days)", min_value=0, value=30, step=1)
        country_input = st.selectbox("Country", countries)
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        input_df = pd.DataFrame([{
            "TotalOrders": total_orders_input,
            "TotalProducts": total_products_input,
            "TotalSpending": total_spending_input,
            "AverageOrderValue": average_order_input,
            "AverageQuantity": average_quantity_input,
            "Recency": recency_input,
            "Country": country_input,
        }], columns=FEATURES)

        try:
            prediction = int(model.predict(input_df)[0])
            probabilities = model.predict_proba(input_df)[0]
            positive_probability = float(probabilities[1]) * 100

            if task == "purchase":
                if prediction == 1:
                    st.success("Prediction: Customer is likely to make a purchase.")
                else:
                    st.warning("Prediction: Customer is unlikely to make a purchase.")
                st.metric("Predicted purchase probability", f"{positive_probability:.2f}%")
            else:
                if prediction == 1:
                    st.warning("Prediction: Customer is at risk of churn (90-day inactivity).")
                else:
                    st.success("Prediction: Customer is not predicted to churn.")
                st.metric("Predicted churn probability", f"{positive_probability:.2f}%")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

# ---------------------------------------------------------
# PAGE 3: CHURN PREDICTION
# ---------------------------------------------------------
if page == "Churn Prediction":
    st.header("📉 Customer Churn Prediction")
    st.write(
        "Estimate whether a customer may become inactive. "
        "In this project, churn means no purchase during the 90-day label window."
    )
    prediction_form("churn")

# ---------------------------------------------------------
# PAGE 4: PURCHASE PREDICTION
# ---------------------------------------------------------
if page == "Purchase Prediction":
    st.header("🛍️ Customer Purchase Prediction")
    st.write("Estimate whether a customer is likely to purchase within the next 30 days.")
    prediction_form("purchase")

# ---------------------------------------------------------
# PAGE 5: MODEL PERFORMANCE
# ---------------------------------------------------------
if page == "Model Performance":
    st.header("🏆 Model Performance")
    st.write("Selected models from the model comparison stage.")

    m1, m2 = st.columns(2)
    with m1:
        st.subheader("Purchase Prediction")
        st.success("Selected model: Random Forest")
    with m2:
        st.subheader("Churn Prediction")
        st.success("Selected model: Decision Tree")

    st.info(
        "The evaluation scores (Accuracy, Precision, Recall, F1-score and AUC) "
        "are not stored in the files currently available to this app. "
        "To display the exact scores, export the comparison tables from your notebook "
        "as CSV files and place them in the project folder. Do not enter estimated scores."
    )

    purchase_metrics_path = BASE_DIR / "purchase_model_comparison.csv"
    churn_metrics_path = BASE_DIR / "churn_model_comparison.csv"

    if purchase_metrics_path.exists():
        st.subheader("Purchase Model Comparison")
        st.dataframe(pd.read_csv(purchase_metrics_path), use_container_width=True)
    if churn_metrics_path.exists():
        st.subheader("Churn Model Comparison")
        st.dataframe(pd.read_csv(churn_metrics_path), use_container_width=True)

# ---------------------------------------------------------
# PAGE 6: DATASET ANALYSIS
# ---------------------------------------------------------
if page == "Dataset Analysis":
    st.header("🗂️ Dataset Analysis")
    st.write("Explore the cleaned Online Retail II transaction dataset.")

    d1, d2, d3 = st.columns(3)
    d1.metric("Transaction Rows", f"{len(data):,}")
    d2.metric("Unique Customers", f"{total_customers:,}")
    d3.metric("Unique Invoices", f"{total_orders:,}")

    st.subheader("Dataset Preview")
    st.dataframe(data.head(100), use_container_width=True)

    st.subheader("Missing Values")
    missing = data.isna().sum().reset_index()
    missing.columns = ["Column", "Missing Values"]
    fig = px.bar(missing, x="Column", y="Missing Values", title="Missing Values by Column")
    st.plotly_chart(style_chart(fig), use_container_width=True)

    st.subheader("Transactions by Country")
    country_orders = customer_rows.groupby("Country")["Invoice"].nunique().nlargest(15).reset_index(name="Orders")
    fig = px.bar(country_orders, x="Country", y="Orders", title="Top 15 Countries by Number of Orders")
    st.plotly_chart(style_chart(fig), use_container_width=True)

    if "InvoiceDate" in data.columns:
        dated = data.dropna(subset=["InvoiceDate"]).copy()
        dated["Year"] = dated["InvoiceDate"].dt.year
        year_counts = dated.groupby("Year")["Invoice"].nunique().reset_index(name="Orders")
        fig = px.bar(year_counts, x="Year", y="Orders", title="Orders by Year")
        st.plotly_chart(style_chart(fig), use_container_width=True)

st.sidebar.divider()
st.sidebar.caption("Built with Python • Scikit-learn • Streamlit")
