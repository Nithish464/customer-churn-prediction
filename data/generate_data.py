"""
generate_data.py
Creates a synthetic e-commerce customer dataset for churn analysis.
Run this first before training the model.
"""

import pandas as pd
import numpy as np

np.random.seed(42)
N = 5000

tenure         = np.random.randint(1, 60, N)
monthly_spend  = np.round(np.random.normal(1200, 400, N).clip(200, 5000), 2)
num_orders     = np.random.poisson(lam=tenure * 0.6, size=N).clip(1, None)
support_calls  = np.random.poisson(lam=1.5, size=N)
last_login_days= np.random.randint(1, 180, N)
discount_used  = np.random.randint(0, 10, N)
category       = np.random.choice(['Electronics','Fashion','Grocery','Beauty','Sports'], N)
payment_method = np.random.choice(['UPI','Card','NetBanking','COD'], N)
city_tier      = np.random.choice(['Tier1','Tier2','Tier3'], N, p=[0.4,0.35,0.25])
app_sessions   = np.random.poisson(lam=8, size=N).clip(0, None)

# Churn probability based on real-world signals
churn_prob = (
    0.02 * (last_login_days / 30)
  + 0.015 * support_calls
  - 0.005 * (tenure / 6)
  - 0.003 * (app_sessions)
  + 0.01  * (payment_method == 'COD').astype(int)
  + 0.008 * (city_tier == 'Tier3').astype(int)
)
churn_prob = np.clip(churn_prob, 0.02, 0.95)
churn      = (np.random.rand(N) < churn_prob).astype(int)

df = pd.DataFrame({
    'customer_id'    : [f'CUST{str(i).zfill(5)}' for i in range(N)],
    'tenure_months'  : tenure,
    'monthly_spend'  : monthly_spend,
    'num_orders'     : num_orders,
    'support_calls'  : support_calls,
    'last_login_days': last_login_days,
    'discount_used'  : discount_used,
    'app_sessions'   : app_sessions,
    'category'       : category,
    'payment_method' : payment_method,
    'city_tier'      : city_tier,
    'churn'          : churn,
})

df.to_csv('ecommerce_customers.csv', index=False)
print(f"Dataset saved: {len(df)} rows | Churn rate: {churn.mean()*100:.1f}%")
