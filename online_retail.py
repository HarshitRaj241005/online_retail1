import os
import pandas as pd
import numpy as np

# 1. Set headless backend BEFORE importing pyplot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

# ------------------------------------------
# 1. Page Configuration & Custom CSS
# ------------------------------------------
st.set_page_config(
    page_title="Retail Revenue & Order Analytics",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        color: #FFFFFF !important;
        padding: 20px;
        border-radius: 12px;
        margin-bottom: 25px;
    }
    .prediction-box [data-testid="stMetricValue"], 
    .prediction-box [data-testid="stMetricLabel"] {
        color: #FFFFFF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-header">🛍️ Retail Revenue & Analytics Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Full 22-Feature Dataset Integration with Real-Time ML Prediction</div>', unsafe_allow_html=True)


# ------------------------------------------
# 2. Data Loader & Schema Validator
# ------------------------------------------
ALL_FEATURES = [
    "InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
    "UnitPrice", "CustomerID", "Country", "Discount", "PaymentMethod",
    "ShippingCost", "Category", "SalesChannel", "ReturnStatus",
    "ShipmentProvider", "WarehouseLocation", "OrderPriority",
    "TotalCost", "Revenue", "TotalSales", "Day", "Month"
]

@st.cache_data
def load_and_prep_data():
    file_name = "cleaned_data.csv"

    if os.path.exists(file_name):
        try:
            df = pd.read_csv(file_name, encoding="latin1")
        except Exception:
            df = pd.read_csv(file_name, encoding="utf-8")
    else:
        # Fallback Synthetic Generator with all 22 required columns
        np.random.seed(42)
        n = 1000
        dates = pd.date_range(start="2024-01-01", periods=n, freq="h")
        
        df = pd.DataFrame({
            "InvoiceNo": [f"INV{10000+i}" for i in range(n)],
            "StockCode": [f"STK{np.random.randint(100, 999)}" for _ in range(n)],
            "Description": np.random.choice(["Wireless Mouse", "Mechanical Keyboard", "USB-C Cable", "Noise Canceling Headphones", "Gaming Monitor"], size=n),
            "Quantity": np.random.randint(1, 50, size=n),
            "InvoiceDate": dates,
            "UnitPrice": np.round(np.random.uniform(5.0, 200.0, size=n), 2),
            "CustomerID": np.random.randint(10000, 99999, size=n),
            "Country": np.random.choice(["United Kingdom", "Germany", "France", "USA", "EIRE"], size=n),
            "Discount": np.random.choice([0.0, 0.05, 0.1, 0.15, 0.2], size=n),
            "PaymentMethod": np.random.choice(["Credit Card", "PayPal", "Bank Transfer", "Apple Pay"], size=n),
            "ShippingCost": np.round(np.random.uniform(3.0, 30.0, size=n), 2),
            "Category": np.random.choice(["Electronics", "Apparel", "Home & Kitchen", "Beauty", "Books"], size=n),
            "SalesChannel": np.random.choice(["Direct Web", "Mobile App", "Affiliate", "Wholesale"], size=n),
            "ReturnStatus": np.random.choice(["Not Returned", "Not Returned", "Not Returned", "Returned"], size=n),
            "ShipmentProvider": np.random.choice(["DHL", "FedEx", "UPS", "Royal Mail"], size=n),
            "WarehouseLocation": np.random.choice(["Warehouse A", "Warehouse B", "Warehouse C"], size=n),
            "OrderPriority": np.random.choice(["Low", "Medium", "High", "Critical"], size=n)
        })

    # Ensure Date conversions & extract Day / Month
    if "InvoiceDate" in df.columns:
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
        df["Day"] = df["InvoiceDate"].dt.day_name().fillna("Monday")
        df["Month"] = df["InvoiceDate"].dt.month.fillna(1).astype(int)
    else:
        df["InvoiceDate"] = pd.Timestamp.now()
        df["Day"] = "Monday"
        df["Month"] = 1

    # Ensure numeric columns are properly cast
    for col in ["Quantity", "UnitPrice", "Discount", "ShippingCost"]:
        if col not in df.columns:
            df[col] = 1.0 if col in ["Quantity", "UnitPrice"] else 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # Clean strings
    for str_col in ["CustomerID", "InvoiceNo", "StockCode", "Description", "Country", "Category", 
                    "SalesChannel", "PaymentMethod", "ShipmentProvider", "WarehouseLocation", 
                    "OrderPriority", "ReturnStatus"]:
        if str_col in df.columns:
            df[str_col] = df[str_col].astype(str).fillna("Unknown")
        else:
            df[str_col] = "N/A"

    # Filter invalid records
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()

    # Calculate Revenue, TotalSales, and TotalCost
    df["TotalSales"] = np.round(df["Quantity"] * df["UnitPrice"], 2)
    df["Revenue"] = np.round(df["TotalSales"] * (1.0 - df["Discount"]), 2)
    df["TotalCost"] = np.round(df["TotalSales"] + df["ShippingCost"], 2)

    # Ensure all 22 columns are present in df
    for c in ALL_FEATURES:
        if c not in df.columns:
            df[c] = 0

    return df[ALL_FEATURES]


df = load_and_prep_data()

if df.empty:
    st.error("⚠️ Dataset could not be initialized.")
    st.stop()


# ------------------------------------------
# 3. ML Pipeline Integration
# ------------------------------------------
@st.cache_resource
def train_revenue_model(data):
    train_df = data.copy()
    
    categorical_cols = [
        "Category", "SalesChannel", "Country", "OrderPriority", 
        "PaymentMethod", "ShipmentProvider", "WarehouseLocation"
    ]
    encoders = {}

    for col in categorical_cols:
        group_means = train_df.groupby(col)["Revenue"].mean()
        overall_mean = train_df["Revenue"].mean() if train_df["Revenue"].mean() != 0 else 1.0
        ratios = (group_means / overall_mean).to_dict()
        train_df[f"{col}_Ratio"] = train_df[col].map(ratios).fillna(1.0)
        encoders[col] = ratios

    # Feature engineering inputs
    feature_cols = [
        "Quantity", "UnitPrice", "Discount", "ShippingCost", "Month", "TotalSales",
        "Category_Ratio", "SalesChannel_Ratio", "Country_Ratio", 
        "OrderPriority_Ratio", "PaymentMethod_Ratio", 
        "ShipmentProvider_Ratio", "WarehouseLocation_Ratio"
    ]

    X = train_df[feature_cols]
    y = train_df["Revenue"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    model.fit(X_scaled, y)

    return model, scaler, encoders, feature_cols


model, scaler, encoders, feature_cols = train_revenue_model(df)


# ------------------------------------------
# 4. Sidebar Controls (Real-Time Inputs)
# ------------------------------------------
st.sidebar.title("🎛️ Dashboard Controls")

# Filtering Controls
all_countries = ["All"] + sorted(df["Country"].unique().tolist())
selected_country = st.sidebar.selectbox("Filter Country", all_countries)

all_categories = ["All"] + sorted(df["Category"].unique().tolist())
selected_category = st.sidebar.selectbox("Filter Category", all_categories)

filtered_df = df.copy()
if selected_country != "All":
    filtered_df = filtered_df[filtered_df["Country"] == selected_country]
if selected_category != "All":
    filtered_df = filtered_df[filtered_df["Category"] == selected_category]

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔮 Order Revenue Predictor")

# REMOVED st.form: Streamlit will now instantly rerun and re-predict whenever ANY value changes!
in_qty = st.sidebar.number_input("Quantity", min_value=1, max_value=2000, value=10, step=1, key="in_qty")
in_price = st.sidebar.number_input("Unit Price (£)", min_value=0.1, max_value=1000.0, value=25.0, step=0.5, key="in_price")
in_discount = st.sidebar.slider("Discount Rate", min_value=0.0, max_value=0.8, value=0.1, step=0.05, key="in_disc")
in_shipping = st.sidebar.number_input("Shipping Cost (£)", min_value=0.0, max_value=200.0, value=5.0, step=0.5, key="in_ship")

in_cat = st.sidebar.selectbox("Category", sorted(df["Category"].unique().tolist()), key="in_cat")
in_channel = st.sidebar.selectbox("Sales Channel", sorted(df["SalesChannel"].unique().tolist()), key="in_chan")
in_country = st.sidebar.selectbox("Country", sorted(df["Country"].unique().tolist()), key="in_country")
in_priority = st.sidebar.selectbox("Order Priority", sorted(df["OrderPriority"].unique().tolist()), key="in_prio")
in_payment = st.sidebar.selectbox("Payment Method", sorted(df["PaymentMethod"].unique().tolist()), key="in_pay")
in_provider = st.sidebar.selectbox("Shipment Provider", sorted(df["ShipmentProvider"].unique().tolist()), key="in_prov")
in_warehouse = st.sidebar.selectbox("Warehouse Location", sorted(df["WarehouseLocation"].unique().tolist()), key="in_wh")
in_month = st.sidebar.slider("Transaction Month", min_value=1, max_value=12, value=6, key="in_month")


# ------------------------------------------
# 5. Dynamic Real-Time ML Prediction
# ------------------------------------------
c_ratio = encoders["Category"].get(in_cat, 1.0)
ch_ratio = encoders["SalesChannel"].get(in_channel, 1.0)
co_ratio = encoders["Country"].get(in_country, 1.0)
p_ratio = encoders["OrderPriority"].get(in_priority, 1.0)
pay_ratio = encoders["PaymentMethod"].get(in_payment, 1.0)
prov_ratio = encoders["ShipmentProvider"].get(in_provider, 1.0)
wh_ratio = encoders["WarehouseLocation"].get(in_warehouse, 1.0)

gross_sales = in_qty * in_price

input_vector = np.array([[
    in_qty, in_price, in_discount, in_shipping, in_month, gross_sales,
    c_ratio, ch_ratio, co_ratio, p_ratio, pay_ratio, prov_ratio, wh_ratio
]])

scaled_vector = scaler.transform(input_vector)
predicted_revenue = float(model.predict(scaled_vector)[0])
net_cost = gross_sales + in_shipping

st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
st.markdown("### 🎯 Order ML Revenue Estimate (Live)")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Predicted Net Revenue", f"£{predicted_revenue:,.2f}")
m2.metric("Total Sales (Gross)", f"£{gross_sales:,.2f}")
m3.metric("Applied Discount", f"-£{(gross_sales * in_discount):,.2f} ({int(in_discount * 100)}%)")
m4.metric("Estimated Total Cost", f"£{net_cost:,.2f}")

st.markdown('</div>', unsafe_allow_html=True)


# ------------------------------------------
# 6. KPI Summary Metrics
# ------------------------------------------
st.subheader("📌 Key Business Indicators")

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
tot_orders = len(filtered_df)
tot_rev = filtered_df["Revenue"].sum()
tot_sales = filtered_df["TotalSales"].sum()
tot_cost = filtered_df["TotalCost"].sum()
avg_rev = filtered_df["Revenue"].mean() if tot_orders > 0 else 0.0

kpi1.metric("Total Invoices", f"{tot_orders:,}")
kpi2.metric("Total Revenue", f"£{tot_rev:,.2f}")
kpi3.metric("Gross Sales", f"£{tot_sales:,.2f}")
kpi4.metric("Total Costs", f"£{tot_cost:,.2f}")
kpi5.metric("Avg Revenue / Order", f"£{avg_rev:,.2f}")

st.markdown("---")


# ------------------------------------------
# 7. Visual Analytics Section
# ------------------------------------------
st.subheader("📊 Visual Analytics Dashboard")

r1_col1, r1_col2 = st.columns(2)

with r1_col1:
    st.markdown("#### 🏷️ Revenue by Category")
    if not filtered_df.empty:
        cat_agg = filtered_df.groupby("Category")["Revenue"].sum().sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.barh(cat_agg.index, cat_agg.values, color="#2563EB", height=0.6)
        ax.set_xlabel("Revenue (£)")
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='x', linestyle=':', alpha=0.6)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with r1_col2:
    st.markdown("#### 💳 Revenue by Payment Method")
    if not filtered_df.empty:
        pay_agg = filtered_df.groupby("PaymentMethod")["Revenue"].sum()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        colors = ["#10B981", "#F59E0B", "#6366F1", "#EC4899", "#8B5CF6"]
        ax.pie(pay_agg, labels=pay_agg.index, autopct="%1.1f%%", startangle=120, colors=colors[:len(pay_agg)])
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

st.markdown("---")

r2_col1, r2_col2 = st.columns(2)

with r2_col1:
    st.markdown("#### 📈 Monthly Trajectory (Revenue vs Total Cost)")
    if not filtered_df.empty:
        monthly_agg = filtered_df.groupby("Month")[["Revenue", "TotalCost"]].sum()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(monthly_agg.index, monthly_agg["Revenue"], marker="o", label="Revenue", color="#0284C7", linewidth=2)
        ax.plot(monthly_agg.index, monthly_agg["TotalCost"], marker="s", label="Total Cost", color="#EF4444", linewidth=2, linestyle="--")
        ax.set_xlabel("Month")
        ax.set_ylabel("Amount (£)")
        ax.legend()
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with r2_col2:
    st.markdown("#### 🚚 Logistics: Shipment Provider Breakdown")
    if not filtered_df.empty:
        ship_agg = filtered_df["ShipmentProvider"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(ship_agg.index, ship_agg.values, color="#8B5CF6", width=0.5)
        ax.set_ylabel("Shipment Count")
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', linestyle=':', alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

st.markdown("---")


# ------------------------------------------
# 8. Complete Data Inspection Table
# ------------------------------------------
st.subheader("📋 Dataset Inspection (All 22 Features)")

selected_cols = st.multiselect("Select columns to inspect", ALL_FEATURES, default=ALL_FEATURES[:10])

if selected_cols:
    st.dataframe(filtered_df[selected_cols].head(15), use_container_width=True)
else:
    st.dataframe(filtered_df.head(15), use_container_width=True)


# ------------------------------------------
# 9. Footer
# ------------------------------------------
st.markdown("---")
st.caption("🚀 Retail Analytics Dashboard | Built with Streamlit, Scikit-Learn, and Matplotlib")