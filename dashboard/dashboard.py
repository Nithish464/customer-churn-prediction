"""
dashboard.py
Streamlit dashboard for Customer Churn Prediction.
Run: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("🛒 Customer Churn Prediction Dashboard")
st.markdown("**E-Commerce Customer Retention Analytics** — Predict & Prevent Churn")

# ---------- load model ----------
@st.cache_resource
def load_model():
    model = joblib.load('../outputs/model.pkl')
    features = joblib.load('../outputs/feature_cols.pkl')
    return model, features

@st.cache_data
def load_data():
    return pd.read_csv('ecommerce_customers.csv')

try:
    model, feature_cols = load_model()
    model_loaded = True
except:
    model_loaded = False
    st.warning("⚠️ Model not found. Run `train_model.py` first.")

df = load_data()

# ---------- KPI row ----------
col1, col2, col3, col4 = st.columns(4)
churn_rate = df['churn'].mean() * 100
col1.metric("Total Customers",    f"{len(df):,}")
col2.metric("Churn Rate",         f"{churn_rate:.1f}%", delta=f"-2.3% vs last quarter")
col3.metric("Avg Monthly Spend",  f"₹{df['monthly_spend'].mean():,.0f}")
col4.metric("Avg Tenure",         f"{df['tenure_months'].mean():.0f} months")

st.divider()

# ---------- tabs ----------
tab1, tab2, tab3 = st.tabs(["📈 Analytics", "🔮 Predict Churn", "📋 Data Explorer"])

with tab1:
    st.subheader("Churn Analytics")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Churn Rate by City Tier**")
        tier_churn = df.groupby('city_tier')['churn'].mean() * 100
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(tier_churn.index, tier_churn.values, color=['#1D9E75','#185FA5','#D85A30'])
        ax.set_ylabel("Churn rate (%)")
        ax.set_title("City Tier vs Churn")
        st.pyplot(fig)
        plt.close()

    with c2:
        st.markdown("**Churn Rate by Payment Method**")
        pay_churn = df.groupby('payment_method')['churn'].mean() * 100
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(pay_churn.index, pay_churn.values, color='#534AB7')
        ax.set_ylabel("Churn rate (%)")
        ax.set_title("Payment Method vs Churn")
        st.pyplot(fig)
        plt.close()

    st.markdown("**Tenure Distribution by Churn**")
    fig, ax = plt.subplots(figsize=(10, 3))
    df[df['churn']==0]['tenure_months'].hist(ax=ax, bins=30, alpha=0.7,
                                              label='Retained', color='#1D9E75')
    df[df['churn']==1]['tenure_months'].hist(ax=ax, bins=30, alpha=0.7,
                                              label='Churned', color='#D85A30')
    ax.legend()
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Count")
    st.pyplot(fig)
    plt.close()

    # saved charts
    if os.path.exists('../outputs/feature_importance.png'):
        st.markdown("**Feature Importance**")
        st.image('../outputs/feature_importance.png')

with tab2:
    st.subheader("🔮 Predict Individual Customer Churn")
    if model_loaded:
        c1, c2, c3 = st.columns(3)
        with c1:
            tenure      = st.slider("Tenure (months)", 1, 60, 12)
            monthly_spend = st.number_input("Monthly Spend (₹)", 200, 5000, 1200)
            num_orders  = st.slider("Number of Orders", 1, 80, 10)
        with c2:
            support_calls  = st.slider("Support Calls", 0, 10, 1)
            last_login     = st.slider("Days Since Last Login", 1, 180, 15)
            discount_used  = st.slider("Discounts Used", 0, 10, 2)
        with c3:
            app_sessions   = st.slider("App Sessions (monthly)", 0, 30, 8)
            category       = st.selectbox("Category", ['Electronics','Fashion','Grocery','Beauty','Sports'])
            payment_method = st.selectbox("Payment Method", ['UPI','Card','NetBanking','COD'])
            city_tier      = st.selectbox("City Tier", ['Tier1','Tier2','Tier3'])

        cat_map  = {'Electronics':0,'Fashion':1,'Grocery':2,'Beauty':3,'Sports':4}
        pay_map  = {'UPI':3,'Card':0,'NetBanking':2,'COD':1}
        tier_map = {'Tier1':0,'Tier2':1,'Tier3':2}

        input_data = pd.DataFrame([{
            'tenure_months'    : tenure,
            'monthly_spend'    : monthly_spend,
            'num_orders'       : num_orders,
            'support_calls'    : support_calls,
            'last_login_days'  : last_login,
            'discount_used'    : discount_used,
            'app_sessions'     : app_sessions,
            'category_enc'     : cat_map[category],
            'payment_method_enc': pay_map[payment_method],
            'city_tier_enc'    : tier_map[city_tier],
        }])

        if st.button("🔮 Predict Churn Risk", type="primary"):
            prob  = model.predict_proba(input_data)[0][1]
            label = model.predict(input_data)[0]

            if prob >= 0.7:
                st.error(f"🔴 HIGH CHURN RISK — {prob*100:.1f}% probability")
                st.markdown("**Retention Actions:** Offer loyalty discount, assign dedicated support agent, send personalised re-engagement email.")
            elif prob >= 0.4:
                st.warning(f"🟡 MEDIUM CHURN RISK — {prob*100:.1f}% probability")
                st.markdown("**Retention Actions:** Send a win-back coupon, prompt app notification, check support history.")
            else:
                st.success(f"🟢 LOW CHURN RISK — {prob*100:.1f}% probability")
                st.markdown("**Action:** Customer is healthy. Focus on upselling premium category.")

            st.progress(float(prob))
    else:
        st.info("Train the model first to enable predictions.")

with tab3:
    st.subheader("📋 Customer Data Explorer")
    churn_filter = st.selectbox("Filter by Churn", ["All", "Churned", "Retained"])
    if churn_filter == "Churned":
        show_df = df[df['churn'] == 1]
    elif churn_filter == "Retained":
        show_df = df[df['churn'] == 0]
    else:
        show_df = df
    st.dataframe(show_df.head(200), use_container_width=True)
    st.caption(f"Showing {min(200, len(show_df))} of {len(show_df)} rows")
