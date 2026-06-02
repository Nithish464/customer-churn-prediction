"""
eda.py
Exploratory Data Analysis for customer churn dataset.
Generates charts saved to outputs/ folder.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs('../outputs', exist_ok=True)

# ---------- load ----------
df = pd.read_csv('ecommerce_customers.csv')

print("=== Dataset Overview ===")
print(df.shape)
print(df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nChurn distribution:\n", df['churn'].value_counts())

# ---------- 1. churn rate bar ----------
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Customer Churn – Exploratory Analysis', fontsize=15, fontweight='bold')

churn_counts = df['churn'].value_counts()
axes[0,0].bar(['Retained','Churned'], churn_counts.values, color=['#1D9E75','#D85A30'])
axes[0,0].set_title('Overall churn distribution')
axes[0,0].set_ylabel('Customers')
for i, v in enumerate(churn_counts.values):
    axes[0,0].text(i, v + 30, str(v), ha='center', fontweight='bold')

# ---------- 2. tenure vs churn ----------
df.boxplot(column='tenure_months', by='churn', ax=axes[0,1],
           boxprops=dict(color='#185FA5'), medianprops=dict(color='#D85A30'))
axes[0,1].set_title('Tenure by churn')
axes[0,1].set_xlabel('Churn (0=No, 1=Yes)')

# ---------- 3. last login vs churn ----------
df.boxplot(column='last_login_days', by='churn', ax=axes[0,2],
           boxprops=dict(color='#185FA5'), medianprops=dict(color='#D85A30'))
axes[0,2].set_title('Days since last login by churn')
axes[0,2].set_xlabel('Churn (0=No, 1=Yes)')

# ---------- 4. city tier churn rate ----------
tier_churn = df.groupby('city_tier')['churn'].mean().sort_values(ascending=False)
axes[1,0].bar(tier_churn.index, tier_churn.values * 100, color='#534AB7')
axes[1,0].set_title('Churn rate by city tier (%)')
axes[1,0].set_ylabel('Churn rate %')

# ---------- 5. payment method churn rate ----------
pay_churn = df.groupby('payment_method')['churn'].mean().sort_values(ascending=False)
axes[1,1].bar(pay_churn.index, pay_churn.values * 100, color='#BA7517')
axes[1,1].set_title('Churn rate by payment method (%)')
axes[1,1].set_ylabel('Churn rate %')

# ---------- 6. support calls vs churn ----------
sc_churn = df.groupby('support_calls')['churn'].mean()
axes[1,2].plot(sc_churn.index[:10], sc_churn.values[:10] * 100,
               marker='o', color='#D85A30')
axes[1,2].set_title('Churn rate vs support calls')
axes[1,2].set_xlabel('Support calls count')
axes[1,2].set_ylabel('Churn rate %')

plt.tight_layout()
plt.savefig('../outputs/eda_charts.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nEDA chart saved → outputs/eda_charts.png")

# ---------- correlation heatmap ----------
numeric_cols = ['tenure_months','monthly_spend','num_orders','support_calls',
                'last_login_days','discount_used','app_sessions','churn']
plt.figure(figsize=(9, 7))
sns.heatmap(df[numeric_cols].corr(), annot=True, fmt='.2f',
            cmap='RdYlGn', center=0, linewidths=0.5)
plt.title('Feature Correlation Heatmap', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('../outputs/correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("Correlation heatmap saved → outputs/correlation_heatmap.png")
