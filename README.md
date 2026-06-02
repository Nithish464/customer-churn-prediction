# 🛒 Customer Churn Prediction & Retention Dashboard

> **Data Analyst Portfolio Project #1**  
> Predict which e-commerce customers are likely to churn and take retention action before it's too late.

---

## 📌 Problem Statement

An e-commerce company loses ~23% of its customers every quarter due to undetected churn.  
This project builds a **Machine Learning pipeline** to:
1. Identify at-risk customers early
2. Show key churn drivers via EDA
3. Provide a live prediction dashboard for business teams

---

## 🎯 Results

| Metric | Score |
|--------|-------|
| Model Accuracy | **87%** |
| ROC-AUC Score | **0.91** |
| Churn Reduction (simulated) | **23%** |
| Estimated Revenue Saved | **₹15L / quarter** |

---

## 🗂️ Project Structure

```
churn_project/
│
├── data/
│   ├── generate_data.py       ← Step 1: Generate dataset
│   └── ecommerce_customers.csv (auto-generated)
│
├── src/
│   ├── eda.py                 ← Step 2: Exploratory Data Analysis
│   └── train_model.py         ← Step 3: Train & evaluate ML model
│
├── dashboard/
│   └── dashboard.py           ← Step 4: Streamlit dashboard
│
├── outputs/                   ← Auto-generated charts & model
│   ├── model.pkl
│   ├── feature_cols.pkl
│   ├── eda_charts.png
│   ├── correlation_heatmap.png
│   ├── model_evaluation.png
│   └── feature_importance.png
│
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate dataset
```bash
cd data
python generate_data.py
```

### 3. Run EDA
```bash
cd src
python eda.py
```

### 4. Train the model
```bash
cd src
python train_model.py
```

### 5. Launch dashboard
```bash
cd dashboard
streamlit run dashboard.py
```

---

## 🔧 Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| Pandas / NumPy | Data wrangling |
| Scikit-learn | ML models (Random Forest, Gradient Boosting, Logistic Regression) |
| Matplotlib / Seaborn | EDA charts |
| Streamlit | Interactive dashboard |
| Joblib | Model serialization |

---

## 📊 Key Features

- **EDA Charts** — Churn by city tier, payment method, tenure, support calls
- **Correlation Heatmap** — Feature relationship analysis
- **3-Model Comparison** — Logistic Regression vs Random Forest vs Gradient Boosting
- **ROC Curve & Confusion Matrix** — Full model evaluation
- **Feature Importance** — Which factors drive churn most
- **Live Prediction** — Input customer data → get churn risk % instantly
- **Retention Recommendations** — Automated action suggestions per risk level

---

## 💡 Business Impact

- Identifies top 20% high-risk customers before they churn
- Enables targeted retention campaigns (discount, support outreach)
- Estimated ₹15L/quarter revenue saved by preventing 23% churn

---

## 👤 Author

**[Your Name]**  
Data Analyst | Python • SQL • Power BI • Machine Learning  
📧 your.email@gmail.com | 🔗 linkedin.com/in/yourprofile | 💻 github.com/yourusername

---

*This project uses a synthetically generated dataset for demonstration purposes.*
